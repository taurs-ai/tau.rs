// Causal grouped-query context for BF16 dense prefill. The prepared program
// supplies the rotated query and live cache prefix, then gates the context.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math_constants.h>
#include <cstdint>
#include <type_traits>

namespace {
using Bf16 = __nv_bfloat16;
namespace wmma = nvcuda::wmma;

constexpr int kWidth = 256;
constexpr int kKvHeads = 4;
constexpr int kKeys = 32;
constexpr int kPitch = kWidth + 8;
constexpr int kOutputRows = 32;

// Keeps the single-head kernel's score and probability buffers at their
// original shared-memory offsets. A block consumes these in separate passes.
template<int Rows>
struct ScoreBuffers {
    float score[Rows][kKeys];
    Bf16 probability[Rows][kKeys];
};

// Four-head blocks reuse the score tile after all logits have been saved
// to the worker's score slab. This fits the wider query tile in static memory.
template<int Rows>
union SharedScoreBuffers {
    float score[Rows][kKeys];
    Bf16 probability[Rows][kKeys];
};

// A block uses one staging tile for the K/V head shared by its query heads.
// Its packed rows keep separate scores, softmax statistics and output. Once
// all value tiles have been consumed, the input buffer receives the FP32
// output in batches of up to 32 rows for conversion to BF16 and writeback.
template<int Heads, int QueryTokens, int Threads>
struct alignas(32) ContextTile {
    static constexpr int query_rows = Heads * QueryTokens;
    static constexpr int query_tokens = QueryTokens;
    static constexpr int threads = Threads;
    union {
        struct {
            Bf16 query[query_rows][kPitch];
            Bf16 kv[kKeys][kPitch];
        } input;
        float context[kOutputRows][kWidth];
    };
    std::conditional_t<Heads == 1, ScoreBuffers<query_rows>,
        SharedScoreBuffers<query_rows>> scores;
    float maximum[query_rows];
    float total[query_rows];
};

using SingleHead = ContextTile<1, 32, 128>;
using FourHeads = ContextTile<4, 12, 192>;
static_assert(sizeof(SingleHead) <= 48 * 1024);
static_assert(sizeof(FourHeads) <= 48 * 1024);

// Stages packed BF16 vectors in head-major order. A K/V tile has one
// head, and the query tile can span all four heads sharing that K/V head.
template<int TokensPerHead, int Threads, int Rows>
__device__ void stage_rows(Bf16 (&shared)[Rows][kPitch], const Bf16* input,
    int first, int end, int head_stride) {
    constexpr int elements = sizeof(uint4) / sizeof(Bf16);
    constexpr int vectors = kWidth / elements;
    for (int index = threadIdx.x; index < Rows * vectors; index += Threads) {
        const int row = index / vectors;
        const int column = (index % vectors) * elements;
        const int token = first + row % TokensPerHead;
        auto* destination = reinterpret_cast<uint4*>(&shared[row][column]);
        if (token < end) {
            const auto* source = reinterpret_cast<const uint4*>(input
                + static_cast<size_t>(row / TokensPerHead) * head_stride
                + static_cast<size_t>(token) * kWidth + column);
            *destination = *source;
        } else {
            *destination = make_uint4(0, 0, 0, 0);
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Each warp computes the scores for 16 consecutive keys with FP32 tensor-core
// accumulation. Apply the existing BF16 score and scale rounds before softmax.
template<class Tile>
__device__ void compute_scores(Tile& tile) {
    const int warp = threadIdx.x / 32;
    const int query = (warp / (kKeys / 16)) * 16;
    const int key = (warp % (kKeys / 16)) * 16;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> scores;
    wmma::fill_fragment(scores, 0.f);
    for (int feature = 0; feature < kWidth; feature += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, Bf16, wmma::row_major> q;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, Bf16, wmma::col_major> k;
        wmma::load_matrix_sync(q, &tile.input.query[query][feature], kPitch);
        wmma::load_matrix_sync(k, &tile.input.kv[key][feature], kPitch);
        wmma::mma_sync(scores, q, k, scores);
    }
    for (int item = 0; item < scores.num_elements; ++item) {
        const auto stored = __float2bfloat16_rn(scores.x[item]);
        scores.x[item] = __bfloat162float(__hmul_rn(stored, __float2bfloat16_rn(0.0625f)));
    }
    wmma::store_matrix_sync(&tile.scores.score[query][key], scores, kKeys, wmma::mem_row_major);
}

// Fold each packed query row in the original warp-lane order. Rows at
// the same token position in different heads have the same causal limit.
template<class Tile>
__device__ void compute_statistics(Tile& tile, const Bf16* scores,
    int live, int first_visible) {
    const int lane = threadIdx.x % 32;
    for (int row = threadIdx.x / 32; row < Tile::query_rows; row += Tile::threads / 32) {
        const auto* row_scores = scores + row * live;
        const int visible = min(live, first_visible + row % Tile::query_tokens + 1);
        float maximum = -CUDART_INF_F;
        for (int key = lane; key < visible; key += 32)
            maximum = fmaxf(maximum, __bfloat162float(row_scores[key]));
        for (int delta = 16; delta; delta >>= 1)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta));
        float sum = 0.f;
        for (int key = lane; key < visible; key += 32)
            sum += expf(__bfloat162float(row_scores[key]) - maximum);
        for (int delta = 16; delta; delta >>= 1)
            sum += __shfl_xor_sync(0xffffffff, sum, delta);
        if (lane == 0) {
            tile.maximum[row] = maximum;
            tile.total[row] = 1. / sum;
        }
    }
}
#endif

// A worker is assigned a token tile and adjacent query heads in one group.
// It reuses its bounded global score slab across tasks and keeps one K/V
// tile in shared memory for all the query rows participating in the task.
template<class Tile, int HeadsPerTask>
__global__ __launch_bounds__(Tile::threads) void bounded_score_attention_bf16(
    const Bf16* queries, const Bf16* keys, const Bf16* values, Bf16* contexts,
    Bf16* scratch, int rows, int live, int heads, int query_stride,
    int key_stride, int value_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int query_rows = Tile::query_rows;
    constexpr int query_tokens = Tile::query_tokens;
    constexpr int threads = Tile::threads;
    static_assert(query_rows == query_tokens * HeadsPerTask);
    static_assert(threads / 32 == query_rows / 16 * (kKeys / 16));
    __shared__ Tile tile;
    Bf16* saved = scratch + static_cast<size_t>(blockIdx.x) * query_rows * live;
    const int tiles = (rows + query_tokens - 1) / query_tokens;
    const int tasks = tiles * (heads / HeadsPerTask);
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
        const int first_query = task % tiles * query_tokens;
        const int first_head = (task / tiles) * HeadsPerTask;
        const int kv_head = first_head / (heads / kKvHeads);
        const int last_visible = live - rows + first_query;
        const int end = min(live, last_visible + query_tokens);
        const auto* query = queries + static_cast<size_t>(first_head) * query_stride;
        const auto* key = keys + static_cast<size_t>(kv_head) * key_stride;
        const auto* value = values + static_cast<size_t>(kv_head) * value_stride;
        auto* output = contexts + static_cast<size_t>(first_head) * rows * kWidth;

        stage_rows<query_tokens, threads>(tile.input.query, query, first_query, rows, query_stride);
        for (int first = 0; first < end; first += kKeys) {
            stage_rows<kKeys, threads>(tile.input.kv, key, first, live, 0);
            __syncthreads();
            compute_scores(tile);
            __syncthreads();
            for (int index = threadIdx.x; index < query_rows * kKeys; index += threads) {
                const int row = index / kKeys;
                const int column = index % kKeys;
                if (first + column < min(live, last_visible + row % query_tokens + 1))
                    saved[static_cast<size_t>(row) * live + first + column] =
                        __float2bfloat16_rn(tile.scores.score[row][column]);
            }
            __syncthreads();
        }
        compute_statistics(tile, saved, live, last_visible);
        __syncthreads();

        constexpr int query_tiles = query_rows / 16;
        constexpr int feature_warps = (threads / 32) / query_tiles;
        constexpr int output_tiles = kWidth / feature_warps / 16;
        const int warp = threadIdx.x / 32;
        const int query_row = warp / feature_warps * 16;
        const int feature = warp % feature_warps * output_tiles * 16;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> context[output_tiles];
        for (auto& piece : context)
            wmma::fill_fragment(piece, 0.f);

        for (int first = 0; first < end; first += kKeys) {
            for (int index = threadIdx.x; index < query_rows * kKeys; index += threads) {
                const int row = index / kKeys;
                const int column = index % kKeys;
                const int position = first + column;
                tile.scores.probability[row][column] =
                    __float2bfloat16_rn(position < live && position <= last_visible + row % query_tokens
                        ? expf(__bfloat162float(saved[static_cast<size_t>(row) * live + position])
                            - tile.maximum[row]) * tile.total[row]
                        : 0.f);
            }
            stage_rows<kKeys, threads>(tile.input.kv, value, first, live, 0);
            __syncthreads();
            for (int k = 0; k < kKeys; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, Bf16, wmma::row_major> p;
                wmma::load_matrix_sync(p, &tile.scores.probability[query_row][k], kKeys);
                #pragma unroll
                for (int part = 0; part < output_tiles; ++part) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, Bf16, wmma::row_major> v;
                    wmma::load_matrix_sync(v, &tile.input.kv[k][feature + part * 16], kPitch);
                    wmma::mma_sync(context[part], p, v, context[part]);
                }
            }
            __syncthreads();
        }

        for (int first = 0; first < query_rows; first += kOutputRows) {
            if (query_row >= first && query_row < first + kOutputRows) {
                #pragma unroll
                for (int part = 0; part < output_tiles; ++part)
                    wmma::store_matrix_sync(&tile.context[query_row - first][feature + part * 16],
                        context[part], kWidth, wmma::mem_row_major);
            }
            __syncthreads();
            const int count = min(kOutputRows, query_rows - first);
            for (int index = threadIdx.x; index < count * kWidth; index += threads) {
                const int row = first + index / kWidth;
                const int token = first_query + row % query_tokens;
                const int column = index % kWidth;
                if (token < rows) {
                    output[(static_cast<size_t>(row / query_tokens) * rows + token) * kWidth
                        + column] = __float2bfloat16_rn(tile.context[index / kWidth][column]);
                }
            }
            __syncthreads();
        }
    }
#endif
}
}  // namespace

extern "C" int tau_launch_fused_prefill_attention_bf16(const void* query, const void* key,
    const void* value, void* output, void* scratch, int rows, int live, int heads,
    int query_stride, int key_stride, int value_stride, int workers,
    int shared_prefill_tile, void* stream) {
    const bool share = shared_prefill_tile != 0 && heads == 16;
    const int tokens = share ? FourHeads::query_tokens : SingleHead::query_tokens;
    const int head_tiles = share ? kKvHeads : heads;
    if (!query || !key || !value || !output || !scratch
        || rows <= 0 || rows > 2048 || live < rows || live > 4096
        || (heads != 16 && heads != 24)
        || workers <= 0 || workers > (rows + tokens - 1) / tokens * head_tiles
        || query_stride < rows * kWidth || key_stride < live * kWidth
        || value_stride < live * kWidth || (query_stride | key_stride | value_stride) % 8 != 0
        || (reinterpret_cast<uintptr_t>(query) | reinterpret_cast<uintptr_t>(key)
            | reinterpret_cast<uintptr_t>(value)) % alignof(uint4) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (share) {
        bounded_score_attention_bf16<FourHeads, 4>
            <<<workers, FourHeads::threads, 0, static_cast<cudaStream_t>(stream)>>>(
                static_cast<const Bf16*>(query), static_cast<const Bf16*>(key),
                static_cast<const Bf16*>(value), static_cast<Bf16*>(output),
                static_cast<Bf16*>(scratch), rows, live, heads, query_stride, key_stride,
                value_stride);
    } else {
        bounded_score_attention_bf16<SingleHead, 1>
            <<<workers, SingleHead::threads, 0, static_cast<cudaStream_t>(stream)>>>(
                static_cast<const Bf16*>(query), static_cast<const Bf16*>(key),
                static_cast<const Bf16*>(value), static_cast<Bf16*>(output),
                static_cast<Bf16*>(scratch), rows, live, heads, query_stride, key_stride,
                value_stride);
    }
    return cudaGetLastError();
}
