#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>
#include <cuda/barrier>
#include <cstdint>
#include <cstring>

namespace tau_bf16_prefill_pv {
using B = __nv_bfloat16;
constexpr int HeadWidth = 256, TileN = 64, TileK = 64, Stages = 2;
constexpr int MathWarps = 4, MathThreads = 32 * MathWarps, Threads = MathThreads + 32;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ uint32_t shared_address(const void* p) {
    return uint32_t(__cvta_generic_to_shared(p));
}
using StageBarrier = cuda::barrier<cuda::thread_scope_block>;

// Each stage has 128 bytes per row. XOR the 16-byte column segment with the
// row's position in its group of eight, matching the native TMA swizzle.
__device__ __forceinline__ int swizzled(int row, int col) {
    return row * 64 + (col ^ ((row & 7) * 8));
}

__device__ __forceinline__ void prefetch_value(
    B* destination, const CUtensorMap* map, int col, int key, int head,
    StageBarrier* ready) {
    const int bytes = TileK * TileN * sizeof(B);
    (void)cuda::device::barrier_arrive_tx(*ready, 1, bytes);
    const uint32_t barrier = shared_address(cuda::device::barrier_native_handle(*ready));
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, %4}], [%5];"
                 :: "r"(shared_address(destination)), "l"(map), "r"(col), "r"(key),
                    "r"(head), "r"(barrier) : "memory");
}

// Load aligned BF16 probabilities into the swizzled shared panel.
template<int Rows>
__device__ __forceinline__ void copy_panel(
    const B* from, B* to, size_t pitch, int row_start, int col_start) {
    const int lane = threadIdx.x & 31;
    for (int i = lane; i < Rows * 8; i += 32) {
        const int row = i / 8, col = i % 8 * 8;
        const B* src = from + size_t(row_start + row) * pitch + col_start + col;
        B* dst = to + swizzled(row, col);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(shared_address(dst)), "l"(src) : "memory");
    }
}

// Each math warp owns distinct 16-row blocks of PV results. The loaded
// probability and value fragments remain BF16, and the warp writes each
// output once after it finishes the complete FP32 reduction.
template<int Cols>
struct Accumulator {
    float c[Cols / 8][4] = {};
    __device__ __forceinline__ void step(
        const B* p, const B* v, int warp_r, int warp_c, int k, int lane) {
        const uint32_t pa = shared_address(p + swizzled(
            warp_r + (lane & 15), k + (lane / 16) * 8));
        uint32_t a[4];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(pa));
        #pragma unroll
        for (int j = 0; j < Cols / 8; ++j) {
            const uint32_t va = shared_address(v + swizzled(
                k + (lane & 15), warp_c + j * 8));
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                : "=r"(b0), "=r"(b1) : "r"(va));
            auto& d = c[j];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
        }
    }
    __device__ __forceinline__ void store(B* out, int row, int col, int m, int lane) {
        const int r = row + lane / 4, x = col + (lane & 3) * 2;
        #pragma unroll
        for (int i = 0; i < Cols / 8; ++i) {
            if (r < m)
                *reinterpret_cast<__nv_bfloat162*>(out + size_t(r) * HeadWidth + x + i * 8)
                    = __floats2bfloat162_rn(c[i][0], c[i][1]);
            if (r + 8 < m)
                *reinterpret_cast<__nv_bfloat162*>(out + size_t(r + 8) * HeadWidth + x + i * 8)
                    = __floats2bfloat162_rn(c[i][2], c[i][3]);
        }
    }
};

#endif

// Prepared prefill assigns disjoint output rows to four math warps. One
// producer fills the two shared stages, bringing V in through its retained
// tensor map. The stage barriers protect the slabs through each FP32 update.
// The launch keeps the validated value base and capacity in the device ABI
// so the existing tensor-map parameter layout stays identical.
template<int TileM>
__global__ void pv(
    const B* probabilities, size_t p_pitch, const B* /* value_base */, B* output,
    int rows, int live, int /* capacity */, int per_group,
    __grid_constant__ const CUtensorMap value_map) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int StageElements = (TileM + TileK) * 64;
    constexpr int WarpColumns = MathWarps / (TileM / 16);
    constexpr int WarpN = TileN / WarpColumns;
    extern __shared__ __align__(1024) B panel[];
    __shared__ StageBarrier p_ready[Stages], v_ready[Stages], released[Stages];
    const int head = blockIdx.z, kv_head = head / per_group;
    const int row = blockIdx.x * TileM, col = blockIdx.y * TileN;
    const int groups = (live + TileK - 1) / TileK;
    const auto* p = probabilities + size_t(head) * rows * p_pitch;
    auto* out = output + size_t(head) * rows * HeadWidth;
    const int tid = threadIdx.x, lane = tid & 31;
    if (tid == 0) {
        for (int s = 0; s < Stages; ++s) {
            init(p_ready + s, 32);
            init(v_ready + s, 1);
            init(released + s, MathThreads);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (tid >= MathThreads) {
        for (int g = 0; g < groups; ++g) {
            const int s = g % Stages, key = g * TileK;
            if (g >= Stages) released[s].wait_parity(((g / Stages) - 1) & 1);
            B* memory = panel + s * StageElements;
            if (lane == 0)
                prefetch_value(memory + TileM * TileK, &value_map, col, key, kv_head,
                               v_ready + s);
            copy_panel<TileM>(p, memory, p_pitch, row, key);
            asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
            (void)p_ready[s].arrive();
        }
        return;
    }
    const int warp = tid / 32, warp_r = (warp / WarpColumns) * 16;
    const int warp_c = (warp % WarpColumns) * WarpN;
    Accumulator<WarpN> acc;
    for (int g = 0; g < groups; ++g) {
        const int s = g % Stages, phase = (g / Stages) & 1;
        p_ready[s].wait_parity(phase);
        v_ready[s].wait_parity(phase);
        const B* memory = panel + s * StageElements;
        #pragma unroll
        for (int k = 0; k < TileK; k += 16)
            acc.step(memory, memory + TileM * TileK, warp_r, warp_c, k, lane);
        if (g + Stages < groups) (void)released[s].arrive();
    }
    acc.store(out, row + warp_r, col + warp_c, rows, lane);
#endif
}

// Bind the existing head-major cache before recording the prefill graph.
// The live length describes available rows while the head stride retains capacity.
inline CUresult encode_value(CUtensorMap& map, B* value, int live, int capacity, int heads) {
    void* entry = nullptr;
    cudaDriverEntryPointQueryResult result;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry,
            12000, cudaEnableDefault, &result) != cudaSuccess ||
        result != cudaDriverEntryPointSuccess || !entry) return CUDA_ERROR_NOT_SUPPORTED;
    auto encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(entry);
    const cuuint64_t sizes[] = {HeadWidth, cuuint64_t(live), cuuint64_t(heads)};
    const cuuint64_t strides[] = {HeadWidth * sizeof(B),
                                   cuuint64_t(capacity) * HeadWidth * sizeof(B)};
    const cuuint32_t tile[] = {TileN, TileK, 1}, steps[] = {1, 1, 1};
    return encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, value, sizes, strides,
                  tile, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                  CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

template<int TileM>
inline int launch(
    const B* p, size_t pitch, const B* v, B* out, int m, int k, int capacity,
    int heads, int kv, const CUtensorMap& map, cudaStream_t stream) {
    if (!p || !v || !out || !stream || m <= 0 || m % TileM || k <= 0 || k % TileK ||
        pitch != size_t(k) || k > capacity ||
        kv <= 0 || heads <= 0 || heads % kv ||
        ((uintptr_t(p) | uintptr_t(v)) & 15) || (uintptr_t(out) & 3))
        return int(cudaErrorInvalidValue);
    constexpr int Scratch = Stages * (TileM + TileK) * 64 * sizeof(B);
    dim3 grid((m + TileM - 1) / TileM, HeadWidth / TileN, heads);
    pv<TileM><<<grid, Threads, Scratch, stream>>>(
        p, pitch, v, out, m, k, capacity, heads / kv, map);
    return int(cudaPeekAtLastError());
}
} // namespace tau_bf16_prefill_pv
