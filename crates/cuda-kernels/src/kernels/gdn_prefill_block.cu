// Dense FP8 prefill. Four causal 64-token blocks share a compact head-major
// input and a stream-local coefficient workspace. Authoritative state and
// output use FP32; only tensor-core operands use compensated 16-bit storage.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>
#include <cstdint>
#include "gdn_prefill_decay.cuh"

#if CUDART_VERSION >= 12050
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cstring>
#include <limits>
#include "gdn_prefill_convolution.cuh"
#endif

namespace {
constexpr int Tokens = 256, Rows = 64, Width = 128, Heads = 32, InputHeads = 16;
constexpr int Blocks = Tokens / Rows * Heads, Pairs = Blocks * Rows * Rows;
constexpr float QueryScale = 0.08838834764831844f;
constexpr size_t ResultWords = (Tokens + Width) * Heads * Width;
constexpr int DirectUnavailable = -1;

// Caller-owned, aligned GPU storage reused on one stream by eager and graph
// prefill. Packing writes grouped projections and gates, coefficients writes
// the local transforms, and carry consumes them before the bank can be reused.
struct alignas(32) BlockWorkspace {
    __nv_bfloat16 query[InputHeads * Tokens * Width], key[InputHeads * Tokens * Width];
    __nv_bfloat16 value[Heads * Tokens * Width];
    float beta[Heads * Tokens], logs[Heads * Tokens];
    float prefix[Blocks * Rows], suffix[Blocks * Rows];
    __half factor_hi[Pairs], factor_lo[Pairs];
    __nv_bfloat16 interaction_hi[Pairs], interaction_lo[Pairs];
};

__device__ constexpr int head_offset(int token, int head) {
    return (head * Tokens + token) * Width;
}

// Eager retains original logs; prepared execution retains the strided B/A
// projection instead. Capture records the specialization once for either caller.
template <bool Projected>
__global__ void pack_block_inputs(const float *packed, const __nv_bfloat16 *ba,
                                  const void *bias, const float *gain, int stride,
                                  int bf16_bias, BlockWorkspace *w) {
    const int t = blockIdx.x, h = blockIdx.y, f = threadIdx.x;
    const float *row = packed + (t * Heads + h) * 386;
    if (h % 2 == 0) {
        const int slot = head_offset(t, h / 2) + f;
        w->query[slot] = __float2bfloat16_rn(row[f] / QueryScale);
        w->key[slot] = __float2bfloat16_rn(row[128 + f]);
    }
    w->value[head_offset(t, h) + f] = __float2bfloat16_rn(row[256 + f]);
    if (f == 0) {
        w->beta[h * Tokens + t] = row[385];
        if constexpr (Projected) {
            const float a = float(ba[size_t(t) * stride + Heads + h]);
            const float dt = bf16_bias ? float(static_cast<const __nv_bfloat16 *>(bias)[h])
                                       : static_cast<const float *>(bias)[h];
            w->logs[t * Heads + h] = tau_gdn_prefill::log_decay(a, dt, gain[h]);
        }
    }
}

#if CUDART_VERSION >= 12050
#include "gdn_prefill_direct.cuh"

// Prevent signed address calculations for retained projected rows from
// overflowing even if a caller supplies an invalid logical stride.
bool valid_bf16_stride(long long stride, int width) {
    constexpr auto max_elements = std::numeric_limits<ptrdiff_t>::max() / sizeof(__nv_bfloat16);
    return stride >= width && stride <= static_cast<long long>((max_elements - width) / (Tokens - 1));
}
#endif

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
// Build the unit-lower triangular inverse from independent 16-row panels.
// Carry reuses the two FP16 terms of this factor for each value stripe.
__device__ void finish_factor(BlockWorkspace *w, int bh, float lower[][Rows],
                              float inverse[][Rows], float *product) {
    const int tid = threadIdx.x;
    for (int i = tid; i < Rows * Rows; i += blockDim.x) {
        inverse[i / Rows][i % Rows] = 0.f;
    }
    __syncthreads();

    // A thread owns one identity column in one diagonal panel. Solve the
    // unit-lower system forward before using the panels as shared factors.
    if (tid < Rows) {
        const int panel = tid / 16 * 16, column = tid % 16;
        for (int row = column; row < 16; ++row) {
            float v = row == column ? 1.f : 0.f;
            for (int k = column; k < row; ++k)
                v = fmaf(-lower[panel + row][panel + k], inverse[panel + k][tid], v);
            inverse[panel + row][tid] = v;
        }
    }
    __syncthreads();
    // For [[A,0],[B,D]], the missing block is -D^-1 (B A^-1).
    // Each stage merges independent panel pairs, first 16 and then 32 rows.
    for (int half = 16; half < Rows; half *= 2) {
        const int count = Rows * half / 2;
        for (int i = tid; i < count; i += blockDim.x) {
            const int panel = i / (half * half) * (2 * half);
            const int row = i / half % half, col = i % half;
            float v = 0.f;
            for (int k = col; k < half; ++k)
                v = fmaf(lower[panel + half + row][panel + k],
                         inverse[panel + k][panel + col], v);
            product[i] = v;
        }
        __syncthreads();
        for (int i = tid; i < count; i += blockDim.x) {
            const int group = i / (half * half), panel = group * 2 * half;
            const int row = i / half % half, col = i % half;
            float v = 0.f;
            for (int k = 0; k <= row; ++k)
                v = fmaf(-inverse[panel + half + row][panel + half + k],
                         product[(group * half + k) * half + col], v);
            inverse[panel + half + row][panel + col] = v;
        }
        __syncthreads();
    }
    for (int i = tid; i < Rows * Rows; i += blockDim.x) {
        const int slot = bh * Rows * Rows + i;
        const float value = inverse[i / Rows][i % Rows];
        const auto high = __float2half_rn(value);
        w->factor_hi[slot] = high;
        w->factor_lo[slot] = __float2half_rn(value - float(high));
    }
}

#include "gdn_block_carry.cuh"

// Form causal Gram and QK tiles, then reuse their shared storage for the factor.
__global__ void block_coefficients(const float *logs, BlockWorkspace *w) {
    const int chunk = blockIdx.x, head = blockIdx.y;
    const int bh = chunk * Heads + head;
    const int thread = threadIdx.x;
    __shared__ __align__(32) float tiles[2 * Rows * Rows];
    __shared__ float log_prefix[Rows];
    __shared__ float product[32 * 32];
    // Once the Gram products finish, the key/query storage is free. Reuse
    // the same bytes for the masked system and its FP32 inverse.
    auto *local_lower = reinterpret_cast<float (*)[Rows]>(tiles);
    auto *local_inverse = local_lower + Rows;
    static_assert(sizeof(tiles) >= 2 * Rows * Rows * sizeof(float));
    auto *key_half = reinterpret_cast<__nv_bfloat16 *>(tiles);
    auto *query_half = key_half + Rows * Width;
    const size_t start = head_offset(chunk * Rows, head / 2);
    const uint4 *qv = reinterpret_cast<const uint4 *>(w->query + start);
    const uint4 *kv = reinterpret_cast<const uint4 *>(w->key + start);
    for (int i = thread; i < Rows * Width / 8; i += blockDim.x) {
        reinterpret_cast<uint4 *>(key_half)[i] = kv[i];
        reinterpret_cast<uint4 *>(query_half)[i] = qv[i];
    }
    if (thread < Rows) {
        float value = 0.f;
        for (int row = 0; row <= thread; ++row)
            value += logs[(chunk * Rows + row) * Heads + head];
        log_prefix[thread] = value;
        w->prefix[bh * Rows + thread] = expf(value);
    }
    __syncthreads();
    if (thread < Rows)
        w->suffix[bh * Rows + thread] = expf(log_prefix[Rows - 1] - log_prefix[thread]);
    __syncthreads();
    {
        // Each warp owns independent 16-row interaction tiles. Only actual
        // BF16 model operands enter tensor cores; accumulation stays FP32.
        using namespace nvcuda;
        const int tile_row = thread / 32;
        using Acc = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
        Acc grams[4], reads[4];
#pragma unroll
        for (int tc = 0; tc < 4; ++tc) {
            if (tc > tile_row)
                continue;
            wmma::fill_fragment(grams[tc], 0.f);
            wmma::fill_fragment(reads[tc], 0.f);
#pragma unroll
            for (int inner = 0; inner < Width; inner += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major>
                    k, q;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major>
                    kt;
                wmma::load_matrix_sync(k, key_half + tile_row * 16 * Width + inner, Width);
                wmma::load_matrix_sync(q, query_half + tile_row * 16 * Width + inner,
                                       Width);
                wmma::load_matrix_sync(kt, key_half + tc * 16 * Width + inner, Width);
                wmma::mma_sync(grams[tc], k, kt, grams[tc]);
                wmma::mma_sync(reads[tc], q, kt, reads[tc]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int tc = 0; tc < 4; ++tc) {
            if (tc > tile_row)
                continue;
            wmma::store_matrix_sync(&local_lower[tile_row * 16][tc * 16], grams[tc], Rows,
                                    wmma::mem_row_major);
            wmma::store_matrix_sync(&local_inverse[tile_row * 16][tc * 16], reads[tc], Rows,
                                    wmma::mem_row_major);
        }
        __syncthreads();
    }
    for (int index = thread; index < Rows * Rows; index += blockDim.x) {
        const int row = index / Rows, column = index % Rows;
        float lower = 0.f, read = 0.f;
        if (column <= row) {
            const float kk = local_lower[row][column];
            const float qk = local_inverse[row][column] * QueryScale;
            const float decay = expf(log_prefix[row] - log_prefix[column]);
            lower = column < row ? kk * decay * w->beta[head * Tokens + chunk * Rows + row]
                                 : 0.f;
            read = qk * decay;
        }
        local_lower[row][column] = lower;
        const int slot = bh * Rows * Rows + index;
        const float interaction = read / QueryScale;
        const auto high = __float2bfloat16_rn(interaction);
        w->interaction_hi[slot] = high;
        w->interaction_lo[slot] = __float2bfloat16_rn(interaction - float(high));
    }
    __syncthreads();
    finish_factor(w, bh, local_lower, local_inverse, product);
}

#else
// Keep the library buildable for older CUDA targets. Construction only selects
// the tensor-core specialization on qualified hardware. Fail explicitly if a
// foreign caller nevertheless instantiates its device path on a pre-Ampere GPU.
__global__ void block_coefficients(const float*, BlockWorkspace*) { __trap(); }
__global__ void block_carry(const float*, float*, BlockWorkspace*, int) { __trap(); }
#if CUDART_VERSION >= 12050
__global__ void block_carry_direct(const float*, float*, BlockWorkspace*,
                                   __grid_constant__ const CUtensorMap) { __trap(); }
#endif
#endif
} // namespace

extern "C" size_t tau_gdn_block_workspace_words() {
    static_assert(sizeof(BlockWorkspace) % sizeof(float) == 0);
    return sizeof(BlockWorkspace) / sizeof(float);
}

// All input tensors and the combined result/scratch destination live on the
// caller's stream. The destination contains readout, final state, then scratch.
extern "C" int tau_launch_gdn_block(const float *packed, const float *initial,
                                    const float *logs, const void *ba, const void *bias,
                                    const float *gain, int stride, int bf16_bias,
                                    float *output, size_t words, void *stream) {
    if (!packed || !initial || !output || !stream ||
        words < ResultWords + tau_gdn_block_workspace_words() ||
        reinterpret_cast<uintptr_t>(output) % alignof(BlockWorkspace) != 0)
        return -1;
    const bool projected = ba != nullptr;
    if (projected == (logs != nullptr) || projected != (bias != nullptr) ||
        projected != (gain != nullptr) || (projected && stride < 2 * Heads) ||
        (bf16_bias != 0 && bf16_bias != 1))
        return -1;
    auto *w = reinterpret_cast<BlockWorkspace *>(output + ResultWords);
    auto s = static_cast<cudaStream_t>(stream);
    if (projected) {
        pack_block_inputs<true><<<dim3(Tokens, Heads), Width, 0, s>>>(
            packed, static_cast<const __nv_bfloat16 *>(ba), bias, gain, stride, bf16_bias,
            w);
        logs = w->logs;
    } else {
        pack_block_inputs<false><<<dim3(Tokens, Heads), Width, 0, s>>>(
            packed, nullptr, nullptr, nullptr, 0, 0, w);
    }
    if (auto e = cudaPeekAtLastError(); e != cudaSuccess)
        return e;
    block_coefficients<<<dim3(Tokens / Rows, Heads), 128, 0, s>>>(logs, w);
    if (auto e = cudaPeekAtLastError(); e != cudaSuccess)
        return e;
    block_carry<<<dim3(8, Heads), 128, 0, s>>>(initial, output, w, Heads);
    return cudaPeekAtLastError();
}

// Bind the stable FP32 output state on the current context before recording
// direct prefill. Older CUDA images and drivers leave the ordinary path usable.
extern "C" int tau_prepare_gdn_direct_state_map(float *state, void *descriptor) {
    if (!state || !descriptor || reinterpret_cast<uintptr_t>(state) % 16 != 0)
        return int(cudaErrorInvalidValue);
#if CUDART_VERSION >= 12050
    cudaFuncAttributes image{};
    const auto loaded = cudaFuncGetAttributes(&image, block_carry_direct);
    if (loaded == cudaErrorInvalidDeviceFunction || loaded == cudaErrorNoKernelImageForDevice ||
        loaded == cudaErrorNotSupported || (loaded == cudaSuccess && image.ptxVersion < 90))
        return DirectUnavailable;
    if (loaded != cudaSuccess)
        return int(loaded);

    void *entry = nullptr;
    cudaDriverEntryPointQueryResult resolved;
    const auto status = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &entry, 12000, cudaEnableDefault, &resolved);
    if (status == cudaErrorNotSupported)
        return DirectUnavailable;
    if (status != cudaSuccess)
        return int(status);
    if (resolved != cudaDriverEntryPointSuccess || !entry)
        return DirectUnavailable;
    const auto encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(entry);

    // Fold head and key into the outer axis. Carry owns all key rows of
    // sixteen consecutive value columns in each head's FP32 state.
    CUtensorMap map{};
    const cuuint64_t shape[] = {Width, Heads * Width};
    const cuuint64_t strides[] = {Width * sizeof(float)};
    const cuuint32_t box[] = {16, Width};
    const cuuint32_t steps[] = {1, 1};
    const auto code = encode(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, state,
        shape, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (code == CUDA_ERROR_NOT_SUPPORTED)
        return DirectUnavailable;
    if (code != CUDA_SUCCESS)
        return int(code);
    static_assert(sizeof(map) == 128);
    std::memcpy(descriptor, &map, sizeof(map));
    return int(cudaSuccess);
#else
    return DirectUnavailable;
#endif
}

// Record the grouped input producer and shared block recurrence in stream
// order. Bank placement remains compatible with the caller's ordinary graph
// reservations, including the final-state region now written via the map.
extern "C" int tau_launch_gdn_direct(
    const void *raw, const void *history, const void *weights, const void *ba,
    const void *bias, const float *gain, long long raw_stride, long long ba_stride,
    int bf16_bias, const float *initial, float *final_state, const void *state_map,
    float *output, size_t output_words, void *stream) {
#if CUDART_VERSION >= 12050
    constexpr size_t StateBytes = Heads * Width * Width * sizeof(float);
    constexpr size_t UsedWords = ResultWords + sizeof(BlockWorkspace) / sizeof(float);
    const auto start = reinterpret_cast<uintptr_t>(output);
    const auto last = reinterpret_cast<uintptr_t>(final_state);
    const auto first = reinterpret_cast<uintptr_t>(initial);
    const auto overlapping = [](uintptr_t a, size_t a_bytes, uintptr_t b, size_t b_bytes) {
        return a < b ? b - a < a_bytes : a - b < b_bytes;
    };
    if (!raw || !history || !weights || !ba || !bias || !gain ||
        !initial || !final_state || !output || !stream || !state_map ||
        !valid_bf16_stride(raw_stride, DirectChannels) || !valid_bf16_stride(ba_stride, 2 * Heads) ||
        (bf16_bias != 0 && bf16_bias != 1) || output_words < UsedWords ||
        start % alignof(BlockWorkspace) != 0 || last % 16 != 0 ||
        first % alignof(float) != 0 ||
        overlapping(first, StateBytes, last, StateBytes) ||
        overlapping(first, StateBytes, start, UsedWords * sizeof(float)) ||
        overlapping(last, StateBytes, start, UsedWords * sizeof(float)))
        return int(cudaErrorInvalidValue);

    auto *w = reinterpret_cast<BlockWorkspace *>(output + ResultWords);
    const auto queue = static_cast<cudaStream_t>(stream);
    direct_grouped_tile<<<dim3(Tokens / DirectTokens, InputHeads), Width, 0, queue>>>(
        static_cast<const __nv_bfloat16 *>(raw),
        static_cast<const __nv_bfloat16 *>(history),
        static_cast<const __nv_bfloat16 *>(weights),
        static_cast<const __nv_bfloat16 *>(ba), bias, gain, w, raw_stride,
        ba_stride, bf16_bias);
    if (const auto code = cudaPeekAtLastError(); code != cudaSuccess)
        return int(code);
    block_coefficients<<<dim3(Tokens / Rows, Heads), Width, 0, queue>>>(w->logs, w);
    if (const auto code = cudaPeekAtLastError(); code != cudaSuccess)
        return int(code);

    CUtensorMap map{};
    std::memcpy(&map, state_map, sizeof(map));
    block_carry_direct<<<dim3(Width / 16, Heads), Width, 0, queue>>>(initial, output, w, map);
    return int(cudaPeekAtLastError());
#else
    return int(cudaErrorNotSupported);
#endif
}

// Record direct publication of the raw convolution history into the prepared
// output slot. The caller serializes this with the other work for the chunk.
extern "C" int tau_launch_gdn_direct_history(
    const void *raw, void *history, long long raw_stride, void *stream) {
#if CUDART_VERSION >= 12050
    if (!raw || !history || !stream || !valid_bf16_stride(raw_stride, DirectChannels) ||
        reinterpret_cast<uintptr_t>(history) % 16 != 0)
        return int(cudaErrorInvalidValue);

    static_assert(DirectChannels % HistoryChannels == 0);
    publish_raw_history<<<DirectChannels / HistoryChannels, HistoryChannels, 0,
                          static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t *>(raw), static_cast<uint2 *>(history), raw_stride);
    return int(cudaPeekAtLastError());
#else
    return int(cudaErrorNotSupported);
#endif
}
