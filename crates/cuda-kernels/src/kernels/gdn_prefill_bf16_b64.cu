// Register-resident BF16 GDN prefill. Factorization runs across the 64-token
// blocks and grouped heads. Each carry warp owns one FP32 V16×K128 state
// stripe and converts its accumulator tiles to matrix operands in registers.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>
#include <cstdint>

namespace {
constexpr int Tokens = 256;
constexpr int Rows = 64;
constexpr int Width = 128;
constexpr int Heads = 32;
constexpr int InputHeads = 16;
constexpr int PackedWidth = 386;
constexpr int Tile = 16;
constexpr int FactorWarps = Rows / Tile;
constexpr int FactorThreads = FactorWarps * 32;
constexpr int CarryWarps = 2;
constexpr int CarryThreads = CarryWarps * 32;
constexpr int StageKeys = 64;
static_assert(Tokens % Rows == 0 && Width % StageKeys == 0);
static_assert(StageKeys == Rows && StageKeys % Tile == 0);
constexpr int Blocks = Tokens / Rows * Heads;
constexpr int CausalTiles = FactorWarps * (FactorWarps + 1) / 2;
constexpr int PlaneElements = CausalTiles * Tile * Tile;

using namespace nvcuda;
using Acc = wmma::fragment<wmma::accumulator, Tile, Tile, Tile, float>;
using Bf = __nv_bfloat16;
using Half = __half;
using Left = wmma::fragment<wmma::matrix_a, Tile, Tile, Tile, Bf, wmma::row_major>;
using LeftTransposed =
    wmma::fragment<wmma::matrix_a, Tile, Tile, Tile, Bf, wmma::col_major>;
using Right = wmma::fragment<wmma::matrix_b, Tile, Tile, Tile, Bf, wmma::row_major>;
using RightTransposed =
    wmma::fragment<wmma::matrix_b, Tile, Tile, Tile, Bf, wmma::col_major>;

// Owned by the prefill program on one CUDA stream. Each invocation rewrites
// grouped Q/K, decays and the live causal tiles before carry reads them.
// State and token corrections die inside carry and need no workspace slots.
struct alignas(32) ResidentWorkspace {
    Bf query_hi[InputHeads * Tokens * Width];
    Bf query_lo[InputHeads * Tokens * Width];
    Bf key_hi[InputHeads * Tokens * Width];
    Bf key_lo[InputHeads * Tokens * Width];
    float prefix[Blocks * Rows];
    float suffix[Blocks * Rows];
    Half factor_hi[Blocks * PlaneElements];
    Half factor_lo[Blocks * PlaneElements];
    Bf interaction_hi[Blocks * PlaneElements];
    Bf interaction_lo[Blocks * PlaneElements];
};

__device__ constexpr int grouped_offset(int token, int head) {
    return (head * Tokens + token) * Width;
}

__device__ constexpr int coefficient_tile(int block, int tile_row, int tile_col) {
    return (block * CausalTiles + tile_row * (tile_row + 1) / 2 + tile_col)
        * Tile * Tile;
}

__device__ constexpr int coefficient_element(int block, int row, int col) {
    return coefficient_tile(block, row / Tile, col / Tile)
        + (row % Tile) * Tile + col % Tile;
}

__device__ __forceinline__ void split(float value, Bf& hi, Bf& lo) {
    hi = __float2bfloat16_rn(value);
    lo = __float2bfloat16_rn(__fsub_rn(value, __bfloat162float(hi)));
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

template <class A, class B>
__device__ __forceinline__ void accumulate_full(
    Acc& sum, const A& ah, const A& al, const B& bh, const B& bl) {
    wmma::mma_sync(sum, ah, bh, sum);
    wmma::mma_sync(sum, ah, bl, sum);
    wmma::mma_sync(sum, al, bh, sum);
    wmma::mma_sync(sum, al, bl, sum);
}

// Input Q has already been scaled by the qualified BF16 preparation. Its two
// terms preserve the retained FP32 values without rescinding that scale.
__global__ void pack_resident_queries(const float* packed, ResidentWorkspace* w) {
    const int token = blockIdx.x, head = blockIdx.y, feature = threadIdx.x;
    const auto* row = packed + (token * Heads + 2 * head) * PackedWidth;
    const int i = grouped_offset(token, head) + feature;
    split(row[feature], w->query_hi[i], w->query_lo[i]);
    split(row[Width + feature], w->key_hi[i], w->key_lo[i]);
}

#include "gdn_prefill_bf16_b64_inverse.cuh"

// Compute the local unit-lower inverse with 8-token diagonal solves and
// compensated tensor-core merges. Publish the same compact causal tiles
// consumed by the register-resident carry.
__device__ void store_resident_factor(
    ResidentWorkspace* w, int block, float lower[][Rows], float inverse[][Rows],
    float* product) {
    const int thread = threadIdx.x;
    invert_hierarchical_b64(lower, inverse, product);
    for (int index = thread; index < Rows * Rows; index += FactorThreads) {
        const int row = index / Rows, col = index % Rows;
        if (col / Tile <= row / Tile) {
            const int i = coefficient_element(block, row, col);
            const float value = inverse[row][col];
            const Half hi = __float2half_rn(value);
            w->factor_hi[i] = hi;
            w->factor_lo[i] = __float2half_rn(__fsub_rn(value, float(hi)));
        }
    }
}

// Produce the per-value-head triangular solve and its readout transform. Each
// warp calculates one tile row and reuses the operand storage for FP32
// coefficient and solve work after all Q/K matrix fragments finish reading.
__global__ void resident_coefficients(
    const float* packed, const float* log_decay, ResidentWorkspace* w) {
    const int chunk = blockIdx.x, head = blockIdx.y, thread = threadIdx.x;
    const int block = chunk * Heads + head;
    const int tile_row = thread / 32;
    const int group = grouped_offset(chunk * Rows, head / 2);
    // Stage half the K dimension at a time so the whole block fits in
    // ordinary per-CTA shared memory. The Gram accumulators keep the
    // same ascending K order across both stages. Once they finish,
    // the same bytes hold the FP32 system and inverse.
    __shared__ __align__(32) float shared[2 * Rows * Rows];
    __shared__ float cumulative_log[Rows];
    __shared__ float product[Rows * Rows / 4];
    auto* key_hi = reinterpret_cast<Bf*>(shared);
    auto* key_lo = key_hi + Rows * StageKeys;
    auto* query_hi = key_lo + Rows * StageKeys;
    auto* query_lo = query_hi + Rows * StageKeys;
    auto* lower = reinterpret_cast<float (*)[Rows]>(shared);
    auto* inverse = lower + Rows;

    if (thread < Rows) {
        float accumulated = 0.f;
        for (int i = 0; i <= thread; ++i) {
            accumulated += log_decay[(chunk * Rows + i) * Heads + head];
        }
        cumulative_log[thread] = accumulated;
        w->prefix[block * Rows + thread] = expf(accumulated);
    }
    Acc grams[FactorWarps], reads[FactorWarps];
    #pragma unroll
    for (int col = 0; col < FactorWarps; ++col) {
        wmma::fill_fragment(grams[col], 0.f);
        wmma::fill_fragment(reads[col], 0.f);
    }
    #pragma unroll 1
    for (int stage = 0; stage < Width; stage += StageKeys) {
        for (int i = thread; i < Rows * StageKeys / 8; i += FactorThreads) {
            const int global = group + (i / (StageKeys / 8)) * Width
                + (i % (StageKeys / 8)) * 8 + stage;
            reinterpret_cast<uint4*>(key_hi)[i] =
                *reinterpret_cast<const uint4*>(w->key_hi + global);
            reinterpret_cast<uint4*>(key_lo)[i] =
                *reinterpret_cast<const uint4*>(w->key_lo + global);
            reinterpret_cast<uint4*>(query_hi)[i] =
                *reinterpret_cast<const uint4*>(w->query_hi + global);
            reinterpret_cast<uint4*>(query_lo)[i] =
                *reinterpret_cast<const uint4*>(w->query_lo + global);
        }
        __syncthreads();
        #pragma unroll
        for (int tile_col = 0; tile_col < FactorWarps; ++tile_col) {
            if (tile_col <= tile_row) {
                for (int i = 0; i < StageKeys; i += Tile) {
                    const int row = tile_row * Tile * StageKeys + i;
                    const int col = tile_col * Tile * StageKeys + i;
                    Left kh, kl, qh, ql;
                    RightTransposed kth, ktl;
                    wmma::load_matrix_sync(kh, key_hi + row, StageKeys);
                    wmma::load_matrix_sync(kl, key_lo + row, StageKeys);
                    wmma::load_matrix_sync(qh, query_hi + row, StageKeys);
                    wmma::load_matrix_sync(ql, query_lo + row, StageKeys);
                    wmma::load_matrix_sync(kth, key_hi + col, StageKeys);
                    wmma::load_matrix_sync(ktl, key_lo + col, StageKeys);
                    accumulate_full(grams[tile_col], kh, kl, kth, ktl);
                    accumulate_full(reads[tile_col], qh, ql, kth, ktl);
                }
            }
        }
        __syncthreads();
    }
    if (thread < Rows) {
        w->suffix[block * Rows + thread] =
            expf(cumulative_log[Rows - 1] - cumulative_log[thread]);
    }
    for (int col = 0; col <= tile_row; ++col) {
        wmma::store_matrix_sync(&lower[tile_row * Tile][col * Tile], grams[col], Rows,
                                wmma::mem_row_major);
        wmma::store_matrix_sync(&inverse[tile_row * Tile][col * Tile], reads[col], Rows,
                                wmma::mem_row_major);
    }
    __syncthreads();
    for (int index = thread; index < Rows * Rows; index += FactorThreads) {
        const int row = index / Rows, col = index % Rows;
        float system = 0.f;
        float interaction = 0.f;
        if (col <= row) {
            const float decay = expf(cumulative_log[row] - cumulative_log[col]);
            const float beta = packed[((chunk * Rows + row) * Heads + head)
                * PackedWidth + 385];
            system = col < row ? lower[row][col] * decay * beta : 0.f;
            interaction = inverse[row][col] * decay;
        }
        lower[row][col] = system;
        if (col / Tile <= row / Tile) {
            const int i = coefficient_element(block, row, col);
            split(interaction, w->interaction_hi[i], w->interaction_lo[i]);
        }
    }
    __syncthreads();
    store_resident_factor(w, block, lower, inverse, product);
}

// Two FP32 16×8 accumulator fragments describe a V16×N16 tile in one
// warp. For a state panel, N is a slice of K. For a readout panel, N
// is a slice of time. Each lane also owns the same eight coordinates
// in the next 16×16 left operand, so both halves can be converted locally.
struct RegisterTile {
    // Four V-leading FP32 accumulator values in one lane's 16×8 MMA fragment.
    // Consumers read neighboring fragments together to form the next operand.
    struct Accumulator {
        float data[4];
    };
    Accumulator columns[2];
};

// A lane supplies four packed pairs for a 16×16 left operand, and two
// for a 16×8 right operand. Compensation holds the high and residual
// representations separately until their products are accumulated.
/// Packed lane fragment consumed as the left operand of a carry MMA.
struct RegisterLeft {
    uint32_t pairs[4];
};

/// Packed lane fragment consumed as the right operand of a carry MMA.
struct RegisterRight {
    uint32_t pairs[2];
};

// Retains the high and residual representations of the same operand. Carry
// combines their products in the qualified order with FP32 accumulation.
template <class Operand>
struct CompensatedOperand {
    Operand high;
    Operand low;
};

template <bool HalfPrecision>
__device__ __forceinline__ void register_mma(
    RegisterTile::Accumulator& accum, const RegisterLeft& a, const RegisterRight& b) {
    if constexpr (HalfPrecision) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(accum.data[0]), "+f"(accum.data[1]),
              "+f"(accum.data[2]), "+f"(accum.data[3])
            : "r"(a.pairs[0]), "r"(a.pairs[1]), "r"(a.pairs[2]),
              "r"(a.pairs[3]), "r"(b.pairs[0]), "r"(b.pairs[1]));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(accum.data[0]), "+f"(accum.data[1]),
              "+f"(accum.data[2]), "+f"(accum.data[3])
            : "r"(a.pairs[0]), "r"(a.pairs[1]), "r"(a.pairs[2]),
              "r"(a.pairs[3]), "r"(b.pairs[0]), "r"(b.pairs[1]));
    }
}

template <bool HalfPrecision, bool FourTerms>
__device__ __forceinline__ void accumulate_transposed(
    RegisterTile::Accumulator& accum, const CompensatedOperand<RegisterLeft>& a,
    const CompensatedOperand<RegisterRight>& b) {
    // The incumbent multiplies in the opposite orientation. Swap the
    // order of the middle two terms to preserve its addition order.
    register_mma<HalfPrecision>(accum, a.high, b.high);
    register_mma<HalfPrecision>(accum, a.low, b.high);
    register_mma<HalfPrecision>(accum, a.high, b.low);
    if constexpr (FourTerms) {
        register_mma<HalfPrecision>(accum, a.low, b.low);
    }
}

__device__ __forceinline__ uint32_t pack_16(uint16_t first, uint16_t second) {
    return uint32_t(first) | (uint32_t(second) << 16);
}

template <bool HalfPrecision>
__device__ __forceinline__ CompensatedOperand<RegisterLeft> split_register_tile(
    const RegisterTile& tile) {
    CompensatedOperand<RegisterLeft> out;
    #pragma unroll
    for (int col = 0; col < 2; ++col) {
        #pragma unroll
        for (int row = 0; row < 2; ++row) {
            const float first = tile.columns[col].data[2 * row];
            const float second = tile.columns[col].data[2 * row + 1];
            const int pair = 2 * col + row;
            if constexpr (HalfPrecision) {
                const Half a = __float2half_rn(first), b = __float2half_rn(second);
                const Half a_lo = __float2half_rn(__fsub_rn(first, __half2float(a)));
                const Half b_lo = __float2half_rn(__fsub_rn(second, __half2float(b)));
                out.high.pairs[pair] = pack_16(__half_as_ushort(a), __half_as_ushort(b));
                out.low.pairs[pair] =
                    pack_16(__half_as_ushort(a_lo), __half_as_ushort(b_lo));
            } else {
                Bf a, b, a_lo, b_lo;
                split(first, a, a_lo);
                split(second, b, b_lo);
                out.high.pairs[pair] =
                    pack_16(__bfloat16_as_ushort(a), __bfloat16_as_ushort(b));
                out.low.pairs[pair] =
                    pack_16(__bfloat16_as_ushort(a_lo), __bfloat16_as_ushort(b_lo));
            }
        }
    }
    return out;
}

// The right operand is column-major in the transposed calculation. For
// original row-major Q, K, and factors, each lane can read aligned pairs
// directly from the immutable global workspace.
__device__ __forceinline__ uint32_t load_workspace_pair(const void* ptr) {
    uint32_t pair;
    asm("ld.global.b32 %0, [%1];" : "=r"(pair) : "l"(ptr));
    return pair;
}

template <class Element>
__device__ __forceinline__ CompensatedOperand<RegisterRight> load_right_transposed(
    const Element* hi, const Element* lo, int stride, int group, int pair) {
    const int offset = group * stride + pair;
    return {
        {{load_workspace_pair(hi + offset), load_workspace_pair(hi + offset + 8)}},
        {{load_workspace_pair(lo + offset), load_workspace_pair(lo + offset + 8)}},
    };
}

// For the final state update, K is the non-transposed right operand.
// The two elements in a pair are separated by the physical key stride.
__device__ __forceinline__ RegisterRight load_right_key(
    const Bf* keys, int group, int pair) {
    const auto* row = keys + pair * Width + group;
    return {{
        pack_16(__bfloat16_as_ushort(row[0]), __bfloat16_as_ushort(row[Width])),
        pack_16(__bfloat16_as_ushort(row[8 * Width]),
                __bfloat16_as_ushort(row[9 * Width])),
    }};
}

// A warp owns all 128 keys of one V16 stripe. State is V,K inside the
// warp and K,V at the layer boundary. The transpose also makes
// residual prediction, factor application, and correction readout
// consume their V-leading accumulator tiles directly in registers.
__global__ void register_carry(
    const float* packed, const float* initial, float* output, float* final_state,
    const ResidentWorkspace* w) {
    const int lane = threadIdx.x % 32;
    const int group = lane / 4, pair = 2 * (lane % 4);
    const int head = blockIdx.y;
    const int first = (blockIdx.x * CarryWarps + threadIdx.x / 32) * Tile;
    constexpr int KeyPanels = Width / Tile;
    constexpr int TimePanels = Rows / Tile;
    RegisterTile state[KeyPanels];

    #pragma unroll
    for (int panel = 0; panel < KeyPanels; ++panel) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int reg = 0; reg < 4; ++reg) {
                const int key = panel * Tile + half * 8 + pair + (reg & 1);
                const int value = first + group + (reg / 2) * 8;
                state[panel].columns[half].data[reg] =
                    initial[(head * Width + key) * Width + value];
            }
        }
    }

    #pragma unroll 1
    for (int chunk = 0; chunk < Tokens / Rows; ++chunk) {
        const int block = chunk * Heads + head;
        const int grouped = grouped_offset(chunk * Rows, head / 2);
        const auto* key_hi = w->key_hi + grouped;
        const auto* key_lo = w->key_lo + grouped;
        const auto* query_hi = w->query_hi + grouped;
        const auto* query_lo = w->query_lo + grouped;
        RegisterTile prediction[TimePanels]{};
        RegisterTile readout[TimePanels]{};

        #pragma unroll
        for (int panel = 0; panel < KeyPanels; ++panel) {
            const auto memory = split_register_tile<false>(state[panel]);
            #pragma unroll
            for (int time = 0; time < TimePanels; ++time) {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int start = (time * Tile + half * 8) * Width + panel * Tile;
                    const auto k = load_right_transposed(
                        key_hi + start, key_lo + start, Width, group, pair);
                    accumulate_transposed<false, true>(
                        prediction[time].columns[half], memory, k);
                    const auto q = load_right_transposed(
                        query_hi + start, query_lo + start, Width, group, pair);
                    accumulate_transposed<false, true>(
                        readout[time].columns[half], memory, q);
                }
            }
        }

        CompensatedOperand<RegisterLeft> residual[TimePanels];
        #pragma unroll
        for (int time = 0; time < TimePanels; ++time) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                #pragma unroll
                for (int reg = 0; reg < 4; ++reg) {
                    const int row = time * Tile + half * 8 + pair + (reg & 1);
                    const auto* input = packed + ((chunk * Rows + row) * Heads + head)
                        * PackedWidth;
                    const float prefix = w->prefix[block * Rows + row];
                    const int value = first + group + (reg / 2) * 8;
                    const float v = input[2 * Width + value];
                    const float previous = prediction[time].columns[half].data[reg];
                    prediction[time].columns[half].data[reg] =
                        input[385] * fmaf(-prefix, previous, v);
                    readout[time].columns[half].data[reg] *= prefix;
                }
            }
            residual[time] = split_register_tile<true>(prediction[time]);
        }

        RegisterTile delta[TimePanels]{};
        #pragma unroll
        for (int time = 0; time < TimePanels; ++time) {
            #pragma unroll
            for (int prior = 0; prior <= time; ++prior) {
                const int offset = coefficient_tile(block, time, prior);
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int row = offset + half * 8 * Tile;
                    const auto factor = load_right_transposed(
                        w->factor_hi + row, w->factor_lo + row, Tile, group, pair);
                    accumulate_transposed<true, false>(
                        delta[time].columns[half], residual[prior], factor);
                }
            }
        }

        // Apply each prior correction to all eligible readout tiles before
        // repacking the next one. Each tile still adds prior blocks in the
        // original order, while only one pair of correction fragments is live.
        #pragma unroll
        for (int prior = 0; prior < TimePanels; ++prior) {
            const auto correction = split_register_tile<false>(delta[prior]);
            #pragma unroll
            for (int time = prior; time < TimePanels; ++time) {
                const int offset = coefficient_tile(block, time, prior);
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int row = offset + half * 8 * Tile;
                    const auto interaction = load_right_transposed(
                        w->interaction_hi + row, w->interaction_lo + row, Tile, group, pair);
                    accumulate_transposed<false, false>(
                        readout[time].columns[half], correction, interaction);
                }
            }
        }
        #pragma unroll
        for (int time = 0; time < TimePanels; ++time) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                #pragma unroll
                for (int reg = 0; reg < 4; ++reg) {
                    const int token = chunk * Rows + time * Tile + half * 8 + pair + (reg & 1);
                    const int value = first + group + (reg / 2) * 8;
                    output[(token * Heads + head) * Width + value] =
                        readout[time].columns[half].data[reg];
                }
            }
        }

        CompensatedOperand<RegisterLeft> update[TimePanels];
        #pragma unroll
        for (int time = 0; time < TimePanels; ++time) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                #pragma unroll
                for (int reg = 0; reg < 4; ++reg) {
                    const int row = time * Tile + half * 8 + pair + (reg & 1);
                    delta[time].columns[half].data[reg] *= w->suffix[block * Rows + row];
                }
            }
            update[time] = split_register_tile<false>(delta[time]);
        }
        const float decay = w->prefix[(block + 1) * Rows - 1];
        #pragma unroll
        for (int panel = 0; panel < KeyPanels; ++panel) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                #pragma unroll
                for (int reg = 0; reg < 4; ++reg) {
                    state[panel].columns[half].data[reg] *= decay;
                }
                #pragma unroll
                for (int time = 0; time < TimePanels; ++time) {
                    const int start = time * Tile * Width + panel * Tile + half * 8;
                    const CompensatedOperand<RegisterRight> k{
                        load_right_key(key_hi + start, group, pair),
                        load_right_key(key_lo + start, group, pair),
                    };
                    accumulate_transposed<false, true>(
                        state[panel].columns[half], update[time], k);
                }
            }
        }
    }

    #pragma unroll
    for (int panel = 0; panel < KeyPanels; ++panel) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int reg = 0; reg < 4; ++reg) {
                const int key = panel * Tile + half * 8 + pair + (reg & 1);
                const int value = first + group + (reg / 2) * 8;
                final_state[(head * Width + key) * Width + value] =
                    state[panel].columns[half].data[reg];
            }
        }
    }
}
#else
__global__ void pack_resident_queries(const float*, ResidentWorkspace*) { __trap(); }
__global__ void resident_coefficients(const float*, const float*, ResidentWorkspace*) {
    __trap();
}
__global__ void register_carry(const float*, const float*, float*, float*,
                               const ResidentWorkspace*) {
    __trap();
}
#endif
} // namespace

#ifdef TAU_TEST_HIERARCHICAL_INVERSE
extern "C" int tau_test_bf16_gdn_hier_inverse(
    const float* systems, float* results, int count, cudaStream_t stream) {
    if (!systems || !results || !stream || count <= 0)
        return int(cudaErrorInvalidValue);
    test_hierarchical_inverse<<<count, FactorThreads, 0, stream>>>(systems, results);
    return int(cudaPeekAtLastError());
}
#endif

extern "C" size_t tau_bf16_gdn_block_workspace_bytes(int tokens, int heads) {
    return (tokens == Tokens && heads == Heads) ? sizeof(ResidentWorkspace) : 0;
}

// Both the model bridge and the focused diagnostic submit these same three
// kernels. Packed operands and raw logs are immutable. Output owns consecutive
// FP32 readout and final-state regions. The scratch lifetime spans the stream.
// Each warp reads and writes only its own (head, value-column) state slice.
// Passing the same pointer for the initial and final state is safe.
static int launch_block(
    const float* packed, const float* log_decay, const float* initial, float* output,
    float* final_state, void* scratch, int tokens, int heads, cudaStream_t stream) {
    if (!packed || !log_decay || !initial || !output || !final_state || !scratch || tokens != Tokens
        || heads != Heads || !stream
        || reinterpret_cast<uintptr_t>(scratch) % alignof(ResidentWorkspace) != 0
        || reinterpret_cast<uintptr_t>(initial) % 32 != 0
        || reinterpret_cast<uintptr_t>(output) % 32 != 0
        || reinterpret_cast<uintptr_t>(final_state) % 32 != 0) {
        return cudaErrorInvalidValue;
    }
    auto* w = static_cast<ResidentWorkspace*>(scratch);
    pack_resident_queries<<<dim3(Tokens, InputHeads), Width, 0, stream>>>(packed, w);
    if (auto error = cudaPeekAtLastError(); error != cudaSuccess) {
        return error;
    }
    resident_coefficients<<<dim3(Tokens / Rows, Heads), FactorThreads, 0, stream>>>(
        packed, log_decay, w);
    if (auto error = cudaPeekAtLastError(); error != cudaSuccess) {
        return error;
    }
    register_carry<<<dim3(Width / (Tile * CarryWarps), Heads), CarryThreads, 0, stream>>>(
        packed, initial, output, final_state, w);
    return cudaPeekAtLastError();
}

extern "C" int tau_launch_bf16_gdn_block(
    const float* packed, const float* log_decay, const float* initial, float* output,
    void* scratch, int tokens, int heads, cudaStream_t stream) {
    return launch_block(packed, log_decay, initial, output,
        output ? output + Tokens * Heads * Width : nullptr, scratch, tokens, heads, stream);
}

extern "C" int tau_launch_bf16_gdn_block_inplace(
    const float* packed, const float* log_decay, float* state, float* readout,
    void* scratch, cudaStream_t stream) {
    return launch_block(packed, log_decay, state, readout, state,
        scratch, Tokens, Heads, stream);
}
