// Single-row native FP8 projections used by the common linear-layer launcher.
// Dense, attention, GDN and expert layers reach this through the checked FP8
// bridge during eager decode and single-row prefill tails. Multiple token rows
// keep the separate prefill path. Specializing M=1 lets coalesced weight loads
// and bounded shared-memory prefetching serve independent output columns without
// the token-row reuse assumed by a larger prefill tile.
//
// Native E4M3 tensor-core MMA retains encoded weights and avoids a permanent
// expanded BF16 copy. cuBLASLt supports FP8 and heuristic kernel selection, but
// support for this activation-group/weight-block FP32 scaling contract depends
// on the GPU and library. Owning scale application and M=1 scheduling preserves
// that contract while allowing local tuning independently of vendor coverage.
//
// The arithmetic/storage contract matches SGLang's custom Triton block-FP8 path:
// quantized activations and weights, FP32 scaling/accumulation, and BF16 storage
// at the corresponding layer boundaries. That path selects tuned GPU/N/K/M
// configurations, including warp counts and pipeline stages, with fallbacks.
// Tau's explicit two-buffer pipeline and 64/128-column profiles are its own
// implementation of this approach; they do not reproduce Triton's scheduling.
// Direct BF16 stores keep that boundary for common projections. FP32 output
// remains available for diagnostics and expert routing before the BF16 round.
// Output storage is independent of the load recipe and scale/FMA order.
//
// Automatic dispatch uses measured local GPU/shape presets and retains baseline
// for untuned combinations. Production GPUs need their own correctness gates and
// timings before adding presets; see benchmark/2026-11-14-fp8-m1/README.md.
//
// Each 128-channel scale group contains the same four K=32 MMA operations as
// the reference kernel. Only operand loading and independent-column scheduling
// change, so both dense/shared and routed scale orders remain comparable.
#pragma once
#include "fp8_output.cuh"

namespace tau_fp8_decode {

// Only row zero is live, but native E4M3 MMA retains its hardware M=16 shape.
// The other activation fragments are zero; all weight lanes still participate.
__device__ __forceinline__ void mma(uint32_t a0, uint32_t a2,
                                  uint32_t b0, uint32_t b1, float* sum) {
#if __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
        : "r"(a0), "r"(0), "r"(a2), "r"(0), "r"(b0), "r"(b1));
#endif
}

// The two scale orders are precision contracts, independent of the load recipe.
// Never combine K groups or apply expert-routing probabilities at this boundary.
__device__ __forceinline__ void accumulate(
    const float* sum, float a, float b, int combined, float* total) {
    if (combined) {
        const float scale = __fmul_rn(a, b);
        total[0] = fmaf(sum[0], scale, total[0]);
        total[1] = fmaf(sum[1], scale, total[1]);
    } else {
        total[0] = fmaf(sum[0] * a, b, total[0]);
        total[1] = fmaf(sum[1] * a, b, total[1]);
    }
}

// Load whole aligned 16-byte vectors so adjacent lanes stream complete weight
// rows. A padded shared pitch makes the subsequent MMA fragment reads conflict
// free. Invalid N rows explicitly become zero, including asynchronous tails.
template<int TileN, bool Async>
__device__ __forceinline__ void load_group(
    const uint8_t* weights, uint32_t* stage, int row_base, int block, int n, int k) {
    constexpr int Pitch = 36;
    for (int index = threadIdx.x; index < TileN * 8; index += 128) {
        const int row = index / 8;
        const int vector = index % 8;
        const bool valid = row_base + row < n;
        const auto* source = weights + (valid
            ? size_t(row_base + row) * k + block * 128 + vector * 16 : 0);
        auto* destination = reinterpret_cast<uint4*>(stage + row * Pitch
                                                    + vector * 4);
        if constexpr (Async) {
#if __CUDA_ARCH__ >= 800
            const uint32_t shared = uint32_t(__cvta_generic_to_shared(destination));
            const int bytes = valid ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                :: "r"(shared), "l"(source), "r"(bytes));
#endif
        } else {
            *destination = valid ? *reinterpret_cast<const uint4*>(source)
                                 : make_uint4(0, 0, 0, 0);
        }
    }
}

// The staged control isolates coalesced vector loading from the pipelined path.
// Pipeline mode keeps two bounded K=128 buffers, prefetches the next group while
// the current group computes and still accumulates strictly in original order.
template<int TileN, bool Pipeline, int Profile, typename Output>
__global__ void projection_staged(
    const uint8_t* input, const uint8_t* weights, const float* input_scale,
    const float* weight_scale, Output* output, int n, int k, int combined,
    uint32_t* receipt) {
#if __CUDA_ARCH__ >= 890
    constexpr int WarpN = TileN / 4;
    constexpr int Fragments = WarpN / 8;
    constexpr int Pitch = 36;
    constexpr int Buffers = Pipeline ? 2 : 1;
    __shared__ __align__(16) uint32_t storage[Buffers][TileN * Pitch];
    const int lane = threadIdx.x & 31;
    const int group = lane / 4;
    const int thread = lane & 3;
    const int tile_base = blockIdx.x * TileN;
    const int column_base = tile_base + (threadIdx.x / 32) * WarpN;
    const int groups = k / 128;
    const auto* words = reinterpret_cast<const uint32_t*>(input);
    float total[Fragments][2] = {};
    if constexpr (Pipeline) {
        load_group<TileN, true>(weights, storage[0], tile_base, 0, n, k);
        asm volatile("cp.async.commit_group;");
    }
    for (int block = 0; block < groups; ++block) {
        const int slot = Pipeline ? block & 1 : 0;
        if constexpr (Pipeline) {
            asm volatile("cp.async.wait_group 0;");
        } else {
            load_group<TileN, false>(weights, storage[slot], tile_base, block, n, k);
        }
        __syncthreads();
        if constexpr (Pipeline) {
            if (block + 1 < groups) {
                load_group<TileN, true>(weights, storage[slot ^ 1], tile_base,
                                       block + 1, n, k);
                asm volatile("cp.async.commit_group;");
            }
        }
        float sum[Fragments][4] = {};
#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const int offset = block * 32 + tile * 8 + thread;
            const uint32_t a0 = group == 0 ? words[offset] : 0;
            const uint32_t a2 = group == 0 ? words[offset + 4] : 0;
#pragma unroll
            for (int fragment = 0; fragment < Fragments; ++fragment) {
                const int row = (threadIdx.x / 32) * WarpN + fragment * 8 + group;
                const int shared = row * Pitch + tile * 8 + thread;
                const uint32_t b0 = storage[slot][shared];
                const uint32_t b1 = storage[slot][shared + 4];
                mma(a0, a2, b0, b1, sum[fragment]);
            }
        }
        const float a = input_scale[block];
        const float b = column_base < n
            ? weight_scale[(column_base / 128) * groups + block] : 0.f;
#pragma unroll
        for (int fragment = 0; fragment < Fragments; ++fragment)
            accumulate(sum[fragment], a, b, combined, total[fragment]);
        // All readers finish before a later prefetch reuses this buffer. Masked
        // output warps must participate too; they cannot return before barriers.
        __syncthreads();
    }
    if (group == 0) {
#pragma unroll
        for (int fragment = 0; fragment < Fragments; ++fragment) {
            const int column = column_base + fragment * 8 + thread * 2;
            if (column < n)
                output[column] =
                    tau_fp8::OutputStore<Output>::round(total[fragment][0]);
            if (column + 1 < n)
                output[column + 1] =
                    tau_fp8::OutputStore<Output>::round(total[fragment][1]);
        }
    }
    if (receipt && blockIdx.x == 0 && threadIdx.x == 0) {
        receipt[0] = 0x4650384d;
        receipt[1] = 1;
        receipt[2] = n;
        receipt[3] = k;
        receipt[4] = combined;
        receipt[5] = Profile | tau_fp8::OutputStore<Output>::Receipt;
    }
#endif
}
}  // namespace tau_fp8_decode
