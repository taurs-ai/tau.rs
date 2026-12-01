// Common FP8 prefill GEMM. Legacy word loads and new vector/pipeline profiles
// share the exact K=128 dot/scale/FMA sequence and final output-store policy.
// Load scheduling, row reuse and independent output tiling are the only changes.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>
#include "fp8_output.cuh"

namespace tau_fp8_prefill {
// Private calibration slots are disjoint from explicit tile IDs and the BF16
// receipt bit. Feature choices are compile-time constants for each kernel.
__host__ __device__ constexpr int gate_up_id(int slot) { return 0x8000 | slot; }
enum GateUpFeature { MatrixLoads = 1, ReuseBarrier = 2, PairStores = 4 };
__device__ constexpr int gate_up_features(int profile) {
    switch (profile) {
#define FP8_GATE_UP(SLOT,MAJ,MIN,SMS,ROWS,COLS,K,M,N,W,S,G,L,B,P) \
        case gate_up_id(SLOT): return L * MatrixLoads + B * ReuseBarrier + P * PairStores;
#include "fp8_gate_up_presets.def"
#undef FP8_GATE_UP
        default: return 0;
    }
}
constexpr int log_two(int value) {
    int result = 0;
    while (value > 1) { value /= 2; ++result; }
    return result;
}
// Explicit profiles occupy low receipt bits disjoint from legacy IDs and the
// BF16 store bit. The Rust descriptor uses the same checked field encoding.
constexpr int profile_id(int m, int n, int warps, int stages, int group_m) {
    return 0x4000 | log_two(m / 32) | ((n / 64 - 1) << 2)
        | (log_two(warps / 2) << 3) | ((stages - 2) << 5)
        | (log_two(group_m) << 7);
}
// The padded control rotates banks by four words per row. Compact profiles XOR
// the same low bank bits instead, preserving aligned 16-byte vectors without
// padding. All consumers use this mapping, so the logical MMA layout is unchanged.
template<bool Compact>
__device__ __forceinline__ int word_address(int row, int word) {
    if constexpr (Compact) return row * 32 + (word ^ ((row & 7) * 4));
    return row * 36 + word;
}

// A warp reads the packed FP8 activation tile using four 8x8 b16 carriers.
// The two 16-lane groups address the two K halves of the same 16 input rows.
__device__ __forceinline__ void activation_fragment(
    const uint32_t* base, int row, int word, uint32_t (&a)[4]) {
    const int lane = threadIdx.x & 31;
    const auto* source = base + word_address<true>(row + (lane & 15),
                                                    word + (lane / 16) * 4);
    const auto address = uint32_t(__cvta_generic_to_shared(source));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(address));
}

// Two carriers feed the weight operand for eight output columns. The low
// sixteen lanes supply the addresses of the two K halves to ldmatrix.x2.
__device__ __forceinline__ void weight_fragment(
    const uint32_t* base, int column, int word, uint32_t (&b)[2]) {
    const int lane = threadIdx.x & 31;
    const auto* source = base + word_address<true>(column + (lane & 7),
                                                    word + ((lane / 8) & 1) * 4);
    const auto address = uint32_t(__cvta_generic_to_shared(source));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(b[0]), "=r"(b[1]) : "r"(address));
}

// One warp consumes a K32 fragment. Both prefill transports accumulate four
// such fragments in the same order before applying the K128 scales.
__device__ __forceinline__ void multiply_fragment(
    float (&sum)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Applies the caller's FP32 scale order at the original K128 boundary.
__device__ __forceinline__ void accumulate_scaled_fragment(
    float (&total)[4], const float (&sum)[4],
    float a0, float a1, float b, int combined) {
    if (combined) {
        const float scale0 = __fmul_rn(a0, b), scale1 = __fmul_rn(a1, b);
        total[0] = fmaf(sum[0], scale0, total[0]);
        total[1] = fmaf(sum[1], scale0, total[1]);
        total[2] = fmaf(sum[2], scale1, total[2]);
        total[3] = fmaf(sum[3], scale1, total[3]);
    } else {
        total[0] = fmaf(sum[0] * a0, b, total[0]);
        total[1] = fmaf(sum[1] * a0, b, total[1]);
        total[2] = fmaf(sum[2] * a1, b, total[2]);
        total[3] = fmaf(sum[3] * a1, b, total[3]);
    }
}

// Preserve the original word-load/zero-mask control for legacy tile profiles.
__device__ __forceinline__ uint32_t load_word(
    const uint8_t* data, int row, int offset, int rows, int inner) {
    return row < rows
        ? *reinterpret_cast<const uint32_t*>(data + size_t(row) * inner + offset)
        : 0u;
}

// Copies whole K=128 rows with masked zero fill. Synchronous vector profiles
// isolate the layout/load improvement; pipeline profiles prefetch the next group
// while tensor cores consume the current one. Launch validation owns alignment.
template<int Rows, int Threads, bool Async>
__device__ __forceinline__ void load_vector_tile(
    const uint8_t* data, uint32_t* stage, int base, int block, int rows, int inner) {
    for (int index = threadIdx.x; index < Rows * 8; index += Threads) {
        const int row = index / 8, vector = index % 8;
        const bool valid = base + row < rows;
        const auto* source = data + (valid
            ? size_t(base + row) * inner + block * 128 + vector * 16 : 0);
        auto* destination = reinterpret_cast<uint4*>(
            stage + word_address<true>(row, vector * 4));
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

// Row/column ownership is independent of block size. Legacy instantiations keep
// their original mapping; configured kernels can trade more per-thread output
// for fewer warps without changing any output's K=128 dot/scale/FMA sequence.
// Tell ptxas the actual CTA size so the wide 16-warp tiles fit the hardware's
// per-block register budget on SM100 as well as other supported architectures.
template<int TileM, int TileN, bool Vector, bool Pipeline, int Profile,
         typename Output, int Warps = TileM / 8,
         int Stages = Pipeline ? 2 : 1, int GroupM = 1>
__global__ __launch_bounds__(Warps * 32) void projection_prefill(
    const uint8_t* input, const uint8_t* weight, const float* input_scale,
    const float* weight_scale, Output* output, int m, int n, int k,
    int combined_scales, uint32_t* receipt) {
#if __CUDA_ARCH__ >= 890
    constexpr int Threads = Warps * 32;
    constexpr int Features = gate_up_features(Profile);
    static_assert(!(Features & MatrixLoads) || Vector);
    static_assert(!(Features & ReuseBarrier) || (Pipeline && Stages >= 2));
    constexpr int Buffers = Pipeline ? Stages : 1;
    constexpr int Pitch = Vector ? 32 : 36;
    constexpr int Words = Buffers * (TileM + TileN) * Pitch;
    constexpr bool Dynamic = Profile >= 0x4000;
    constexpr int WarpRows = Warps < TileM / 16 ? Warps : TileM / 16;
    constexpr int WarpColumns = Warps / WarpRows;
    constexpr int RowsPerWarp = TileM / WarpRows;
    constexpr int ColumnsPerWarp = TileN / WarpColumns;
    constexpr int MFragments = RowsPerWarp / 16;
    constexpr int NFragments = ColumnsPerWarp / 8;
    static_assert(Warps % WarpRows == 0 && TileM % WarpRows == 0);
    static_assert(TileN % WarpColumns == 0 && ColumnsPerWarp % 8 == 0);
    static_assert(Dynamic || Words * 4 <= 48 * 1024);
    __shared__ __align__(16) uint32_t fixed[Dynamic ? 1 : Words];
    extern __shared__ __align__(16) uint32_t dynamic[];
    uint32_t* storage = Dynamic ? dynamic : fixed;
    const int grid_m = (m + TileM - 1) / TileM;
    const int grid_n = (n + TileN - 1) / TileN;
    const int group = blockIdx.x / (GroupM * grid_n);
    const int first_m = group * GroupM;
    const int group_m = min(GroupM, grid_m - first_m);
    const int within = blockIdx.x % (GroupM * grid_n);
    const int row_base = (first_m + within % group_m) * TileM;
    const int column_base = (within / group_m) * TileN;
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int lane_group = lane / 4, thread = lane & 3;
    const int local_row = (warp / WarpColumns) * RowsPerWarp + lane_group;
    const int local_column = (warp % WarpColumns) * ColumnsPerWarp;
    const int groups = k / 128;
    float total[MFragments][NFragments][4] = {};
    if constexpr (Pipeline) {
        for (int prime = 0; prime < Stages - 1 && prime < groups; ++prime) {
            auto* stage = storage + prime * (TileM + TileN) * Pitch;
            load_vector_tile<TileM, Threads, true>(
                input, stage, row_base, prime, m, k);
            load_vector_tile<TileN, Threads, true>(
                weight, stage + TileM * Pitch, column_base, prime, n, k);
            asm volatile("cp.async.commit_group;");
        }
    }
    for (int block = 0; block < groups; ++block) {
        auto* activations = storage + (block % Buffers) * (TileM + TileN) * Pitch;
        auto* weights = activations + TileM * Pitch;
        if constexpr (Pipeline) {
            // Complete the oldest pending group. Near the tail fewer groups
            // remain, so a fixed deep wait would incorrectly expose live data.
            if constexpr (Stages == 4) {
                if (groups - block >= 3) asm volatile("cp.async.wait_group 2;");
                else if (groups - block == 2) asm volatile("cp.async.wait_group 1;");
                else asm volatile("cp.async.wait_group 0;");
            } else if constexpr (Stages == 3) {
                if (groups - block >= 2) asm volatile("cp.async.wait_group 1;");
                else asm volatile("cp.async.wait_group 0;");
            } else asm volatile("cp.async.wait_group 0;");
        } else if constexpr (Vector) {
            load_vector_tile<TileM, Threads, false>(
                input, activations, row_base, block, m, k);
            load_vector_tile<TileN, Threads, false>(
                weight, weights, column_base, block, n, k);
        } else {
            for (int index = threadIdx.x; index < TileM * 32; index += Threads) {
                const int row = index / 32, word = index % 32;
                activations[row * Pitch + word] = load_word(
                    input, row_base + row, block * 128 + word * 4, m, k);
            }
            for (int index = threadIdx.x; index < TileN * 32; index += Threads) {
                const int row = index / 32, word = index % 32;
                weights[row * Pitch + word] = load_word(
                    weight, column_base + row, block * 128 + word * 4, n, k);
            }
        }
        __syncthreads();
        if constexpr (Pipeline) {
            const int future = block + Stages - 1;
            if (future < groups) {
                auto* next = storage + (future % Buffers) * (TileM + TileN) * Pitch;
                load_vector_tile<TileM, Threads, true>(
                    input, next, row_base, future, m, k);
                load_vector_tile<TileN, Threads, true>(
                    weight, next + TileM * Pitch, column_base, future, n, k);
                asm volatile("cp.async.commit_group;");
            }
        }
        float sum[MFragments][NFragments][4] = {};
        #pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const int word = tile * 8 + thread;
            #pragma unroll
            for (int mf = 0; mf < MFragments; ++mf) {
                const int row = local_row + mf * 16;
                uint32_t a[4];
                if constexpr (Features & MatrixLoads) {
                    activation_fragment(activations, row - lane_group, tile * 8, a);
                } else {
                    a[0] = activations[word_address<Vector>(row, word)];
                    a[1] = activations[word_address<Vector>(row + 8, word)];
                    a[2] = activations[word_address<Vector>(row, word + 4)];
                    a[3] = activations[word_address<Vector>(row + 8, word + 4)];
                }
                #pragma unroll
                for (int nf = 0; nf < NFragments; ++nf) {
                    const int column = local_column + nf * 8 + lane_group;
                    uint32_t b[2];
                    if constexpr (Features & MatrixLoads) {
                        weight_fragment(weights, column - lane_group, tile * 8, b);
                    } else {
                        b[0] = weights[word_address<Vector>(column, word)];
                        b[1] = weights[word_address<Vector>(column, word + 4)];
                    }
                    multiply_fragment(sum[mf][nf], a, b);
                }
            }
        }
        const float b = weight_scale[(column_base / 128) * groups + block];
        #pragma unroll
        for (int mf = 0; mf < MFragments; ++mf) {
            const int row0 = row_base + local_row + mf * 16, row1 = row0 + 8;
            const float a0 = row0 < m ? input_scale[row0 * groups + block] : 0.f;
            const float a1 = row1 < m ? input_scale[row1 * groups + block] : 0.f;
            #pragma unroll
            for (int nf = 0; nf < NFragments; ++nf) {
                accumulate_scaled_fragment(
                    total[mf][nf], sum[mf][nf], a0, a1, b, combined_scales);
            }
        }
        // The next iteration's wait and CTA barrier precede the asynchronous
        // refill of this slot. All warps have finished reading it by then.
        if constexpr (!(Features & ReuseBarrier)) __syncthreads();
    }
    #pragma unroll
    for (int mf = 0; mf < MFragments; ++mf) {
        const int row0 = row_base + local_row + mf * 16, row1 = row0 + 8;
        #pragma unroll
        for (int nf = 0; nf < NFragments; ++nf) {
            const int column = column_base + local_column + nf * 8 + thread * 2;
            if constexpr ((Features & PairStores) && std::is_same_v<Output, __nv_bfloat16>) {
                if (row0 < m && column < n)
                    tau_fp8::OutputStore<Output>::store_pair(
                        output + size_t(row0) * n + column, n - column,
                        total[mf][nf][0], total[mf][nf][1]);
                if (row1 < m && column < n)
                    tau_fp8::OutputStore<Output>::store_pair(
                        output + size_t(row1) * n + column, n - column,
                        total[mf][nf][2], total[mf][nf][3]);
                continue;
            }
            if (row0 < m && column < n) output[size_t(row0) * n + column] =
                tau_fp8::OutputStore<Output>::round(total[mf][nf][0]);
            if (row0 < m && column + 1 < n) output[size_t(row0) * n + column + 1] =
                tau_fp8::OutputStore<Output>::round(total[mf][nf][1]);
            if (row1 < m && column < n) output[size_t(row1) * n + column] =
                tau_fp8::OutputStore<Output>::round(total[mf][nf][2]);
            if (row1 < m && column + 1 < n) output[size_t(row1) * n + column + 1] =
                tau_fp8::OutputStore<Output>::round(total[mf][nf][3]);
        }
    }
    if (receipt && blockIdx.x == 0 && threadIdx.x == 0) {
        receipt[0] = 0x4650384d; receipt[1] = m; receipt[2] = n; receipt[3] = k;
        receipt[4] = combined_scales;
        receipt[5] = Profile | tau_fp8::OutputStore<Output>::Receipt;
    }
#endif
}

} // namespace tau_fp8_prefill
