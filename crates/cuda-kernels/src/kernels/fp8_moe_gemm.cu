// Native grouped FP8 projections, kept separate from tuned BF16 expert kernels.
// Grouping batches independent expert GEMMs into a grid: each CTA reads its
// expert ID and token/rank assignments from device metadata. Consecutive gate/up,
// activation and down stages need not be fused to remove per-expert launches.
//
// Encoded weights and explicit FP32 block scaling follow the routed Triton FP8
// arithmetic contract used by SGLang. Owning the small-M grid and vector staging
// avoids depending on vendor coverage for this block-scaling/layout combination.
// BF16 output stores preserve each stage's boundary; down applies the FP32
// routing weight first. Integer dispatch order never dictates reduction order.
#include "fp8_moe.cuh"
#include "moe_dispatch.cuh"
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
constexpr int Pitch = 36;

// One valid row is identified by its original token/rank slot. Prefill uses
// expert-sorted padded rows; decode uses eight routes with only MMA row zero live.
template <bool Decode>
__device__ __forceinline__ int slot_for(const tau_fp8_moe::Launch &p, int local_row) {
    if constexpr (Decode)
        return local_row == 0 ? int(blockIdx.y) : p.tokens * 8;
    return p.slots[blockIdx.y * 16 + local_row];
}

// A full 16-row MMA fragment keeps the same four K=32 dots per K=128 scale group
// as the original FP8 projection. Only independent expert scheduling is changed.
__device__ __forceinline__ void mma(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                    uint32_t b0, uint32_t b1, float *sum) {
#if __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// Gate/up stores expert-sorted BF16 rows for activation. Down stores into unique
// canonical token/rank slots, eliminating read/modify/copy of the whole output
// buffer. No floating-point atomics or expert-order-dependent sum is required.
template <bool Down, bool Decode, int TileN>
__global__ void grouped_projection(tau_fp8_moe::Launch p) {
#if __CUDA_ARCH__ >= 890
    constexpr int Fragments = TileN / 32;
    __shared__ __align__(16) uint32_t a[16 * Pitch];
    __shared__ __align__(16) uint32_t b[TileN * Pitch];
    const int n = Down ? p.hidden : 2 * p.intermediate;
    const int k = Down ? p.intermediate : p.hidden;
    const int lane = threadIdx.x & 31, group = lane / 4, thread = lane & 3;
    const int tile_base = blockIdx.x * TileN;
    const int column_base = tile_base + (threadIdx.x / 32) * (TileN / 4);
    int expert = -1;
    if (!p.meta[tau_moe::Status])
        expert = Decode ? int(p.routes[blockIdx.y]) : p.tiles[blockIdx.y];
    const auto *x = (const uint8_t *)(Down ? p.quantized_down : p.quantized_input);
    const auto *weights = (const uint8_t *)(Down ? p.down : p.gate_up);
    const float *sx = Down ? p.activated_scale : p.input_scale;
    const float *sw = Down ? p.down_scale : p.gate_scale;
    auto *output = (__nv_bfloat16 *)(Down ? p.contributions : p.projected);
    float total[Fragments][4] = {};
    const int groups = k / 128;
    if (p.receipts && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        uint32_t *r = p.receipts + (Down ? 6 : 0);
        r[0] = 0x46503847;
        r[1] = p.tokens;
        r[2] = Down;
        r[3] = TileN;
        r[4] = Decode;
        r[5] = p.capacity;
    }
    if (expert >= 0) {
        // Test-only coverage counts actual CTAs, not host-planned work. Every
        // used expert must execute both projections with the expected grids.
        if (p.receipts && threadIdx.x == 0)
            atomicAdd(p.receipts + 12 + (Down ? 256 : 0) + expert, 1);
        for (int block = 0; block < groups; ++block) {
            // Aligned 16-byte global vectors fill padded shared rows. Gate/up
            // gathers the original token once-quantized input through its slot;
            // down reads this expert's distinct activated padded row.
            const int row = threadIdx.x / 8, vector = threadIdx.x % 8;
            const int slot = slot_for<Decode>(p, row);
            const bool valid = slot >= 0 && slot < p.tokens * 8;
            const int source_row =
                Down ? (Decode ? int(blockIdx.y) : int(blockIdx.y) * 16 + row)
                     : slot / 8;
            auto *dst = reinterpret_cast<uint4 *>(a + row * Pitch + vector * 4);
            *dst = valid ? *reinterpret_cast<const uint4 *>(x + size_t(source_row) * k +
                                                            block * 128 + vector * 16)
                         : make_uint4(0, 0, 0, 0);
            for (int index = threadIdx.x; index < TileN * 8; index += 128) {
                const int r = index / 8, v = index % 8;
                auto *target = reinterpret_cast<uint4 *>(b + r * Pitch + v * 4);
                *target = tile_base + r < n
                              ? *reinterpret_cast<const uint4 *>(
                                    weights + (size_t(expert) * n + tile_base + r) * k +
                                    block * 128 + v * 16)
                              : make_uint4(0, 0, 0, 0);
            }
            __syncthreads();
            float sum[Fragments][4] = {};
#pragma unroll
            for (int tile = 0; tile < 4; ++tile) {
                int offset = group * Pitch + tile * 8 + thread;
                uint32_t a0 = a[offset], a1 = a[offset + 8 * Pitch];
                uint32_t a2 = a[offset + 4], a3 = a[offset + 8 * Pitch + 4];
#pragma unroll
                for (int f = 0; f < Fragments; ++f) {
                    int r = (threadIdx.x / 32) * (TileN / 4) + f * 8 + group;
                    int bi = r * Pitch + tile * 8 + thread;
                    mma(a0, a1, a2, a3, b[bi], b[bi + 4], sum[f]);
                }
            }
            const int slot0 = slot_for<Decode>(p, group);
            const int slot1 = slot_for<Decode>(p, group + 8);
            const int row0 =
                Down ? (Decode ? int(blockIdx.y) : int(blockIdx.y) * 16 + group)
                     : slot0 / 8;
            const int row1 =
                Down ? (Decode ? int(blockIdx.y) : int(blockIdx.y) * 16 + group + 8)
                     : slot1 / 8;
            const float a0 =
                slot0 >= 0 && slot0 < p.tokens * 8 ? sx[row0 * groups + block] : 0.f;
            const float a1 =
                slot1 >= 0 && slot1 < p.tokens * 8 ? sx[row1 * groups + block] : 0.f;
            const float w =
                sw[(size_t(expert) * (n / 128) + column_base / 128) * groups + block];
            const float scale0 = __fmul_rn(a0, w), scale1 = __fmul_rn(a1, w);
#pragma unroll
            for (int f = 0; f < Fragments; ++f) {
                total[f][0] = fmaf(sum[f][0], scale0, total[f][0]);
                total[f][1] = fmaf(sum[f][1], scale0, total[f][1]);
                total[f][2] = fmaf(sum[f][2], scale1, total[f][2]);
                total[f][3] = fmaf(sum[f][3], scale1, total[f][3]);
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int local = group + half * 8, slot = slot_for<Decode>(p, local);
        const bool valid = slot >= 0 && slot < p.tokens * 8;
        const int row =
            Down ? slot : (Decode ? int(blockIdx.y) : int(blockIdx.y) * 16 + local);
        const bool store = Down ? valid : (!Decode || local == 0);
        const float weight =
            Down && valid ? p.routes[(slot / 8) * 16 + 8 + slot % 8] : 1.f;
        if (store) {
#pragma unroll
            for (int f = 0; f < Fragments; ++f) {
                const int c = column_base + f * 8 + thread * 2;
                if constexpr (Down) {
                    if (p.diagnostic_down) {
                        if (c < n)
                            p.diagnostic_down[size_t(row) * n + c] = total[f][half * 2];
                        if (c + 1 < n)
                            p.diagnostic_down[size_t(row) * n + c + 1] =
                                total[f][half * 2 + 1];
                    }
                }
                if (c < n)
                    output[size_t(row) * n + c] =
                        __float2bfloat16_rn(__fmul_rn(total[f][half * 2], weight));
                if (c + 1 < n)
                    output[size_t(row) * n + c + 1] =
                        __float2bfloat16_rn(__fmul_rn(total[f][half * 2 + 1], weight));
            }
        }
    }
#endif
}

// Tile dimensions are compiled profiles. Both phases use the same numerical
// primitive; decode's row mask avoids prefill padding and expert sorting.
template <bool Down, bool Decode>
int launch(const tau_fp8_moe::Launch &p, cudaStream_t stream) {
    const int n = Down ? p.hidden : 2 * p.intermediate;
    dim3 grid((n + p.tile_n - 1) / p.tile_n, Decode ? 8 : p.capacity / 16);
#define TILE(N)                                                                        \
    case N:                                                                            \
        grouped_projection<Down, Decode, N><<<grid, 128, 0, stream>>>(p);              \
        break
    switch (p.tile_n) {
        TILE(32);
        TILE(64);
        TILE(128);
    default:
        return (int)cudaErrorInvalidValue;
    }
#undef TILE
    return (int)cudaGetLastError();
}
} // namespace

// Called by the FP8 composer after buffer/shape validation. Separate projection
// calls also let stage checkers observe real intermediate values before reuse.
extern "C" int tau_launch_fp8_moe_projection(const tau_fp8_moe::Launch *p, int down,
                                             void *stream) {
    if (!p || (down != 0 && down != 1))
        return (int)cudaErrorInvalidValue;
    if (down)
        return p->decode ? launch<true, true>(*p, (cudaStream_t)stream)
                         : launch<true, false>(*p, (cudaStream_t)stream);
    return p->decode ? launch<false, true>(*p, (cudaStream_t)stream)
                     : launch<false, false>(*p, (cudaStream_t)stream);
}
