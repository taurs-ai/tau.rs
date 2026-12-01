// Complete-tile FP8 prefill with a TMA producer and one math warp per 16 rows.
// The shared FP8 fragments, scale order and store round also serve vector prefill.
#include "fp8_prefill.cuh"

#if CUDART_VERSION >= 12050
#include <cuda.h>
#include <cuda/barrier>
#include <cudaTypedefs.h>
#include <cstring>
#endif

namespace tau_fp8_prefill {
namespace {
// An automatic profile can fall back when this build or driver lacks tensor maps.
constexpr int TmaUnavailable = -1;

#if CUDART_VERSION >= 12050
// The prepared operation retains these two host descriptors. The launch copies
// them into grid-constant parameters. Their device addresses name the same
// retained quantization scratch and weight views on every replay.
struct TensorMaps {
    CUtensorMap input;
    CUtensorMap weight;
};
static_assert(sizeof(TensorMaps) == 256);

// Registry tags select the compiled ring while binding a prepared operation.
enum class TmaPresetRole { Input, GdnAttentionOutput, MlpDown };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ uint32_t shared_address(const void* p) {
    return uint32_t(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void init(uint64_t* barrier, int arrivals) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;"
                 :: "r"(shared_address(barrier)), "r"(arrivals) : "memory");
}

__device__ __forceinline__ void wait(const uint64_t* barrier, int phase) {
    asm volatile("{\n\t"
                 ".reg .pred complete;\n\t"
                 "retry: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
                 "complete, [%0], %1;\n\t"
                 "@!complete bra.uni retry;\n\t"
                 "}" :: "r"(shared_address(barrier)), "r"(phase) : "memory");
}

__device__ __forceinline__ void release_stage(uint64_t* barrier) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"
                 :: "r"(shared_address(barrier)) : "memory");
}

__device__ __forceinline__ void load_tile(
    void* destination, const CUtensorMap* map, int k, int row, const uint64_t* ready) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::"
                 "complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(shared_address(destination)), "l"(map), "r"(k), "r"(row),
                    "r"(shared_address(ready)) : "memory");
}

// Each math warp retains one 16-by-TileN block in FP32 through all K128 stages.
// The shared operand loaders feed four K32 instructions into each local sum.
// Staging changes how the operands arrive, leaving the FP8 accumulation order intact.
template<int TileN>
struct WarpAccumulator {
    static constexpr int Fragments = TileN / 8;
    float total[Fragments][4] = {};

    __device__ __forceinline__ void add(
        const uint32_t* input, const uint32_t* weights, int local_row,
        float a0, float a1, float b, int combined) {
        float partial[Fragments][4] = {};
        #pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            uint32_t a[4];
            activation_fragment(input, local_row, tile * 8, a);
            #pragma unroll
            for (int nf = 0; nf < Fragments; ++nf) {
                uint32_t w[2];
                weight_fragment(weights, nf * 8, tile * 8, w);
                multiply_fragment(partial[nf], a, w);
            }
        }
        #pragma unroll
        for (int nf = 0; nf < Fragments; ++nf) {
            accumulate_scaled_fragment(total[nf], partial[nf], a0, a1, b, combined);
        }
    }

    template<class Output>
    __device__ __forceinline__ void store(Output* out, int row, int column, int n) const {
        const int lane_column = (threadIdx.x & 3) * 2;
        #pragma unroll
        for (int nf = 0; nf < Fragments; ++nf) {
            auto* first = out + size_t(row) * n + column + nf * 8 + lane_column;
            auto* second = first + size_t(8) * n;
            if constexpr (std::is_same_v<Output, __nv_bfloat16>) {
                tau_fp8::OutputStore<Output>::store_pair(first, 2, total[nf][0], total[nf][1]);
                tau_fp8::OutputStore<Output>::store_pair(second, 2, total[nf][2], total[nf][3]);
            } else {
                first[0] = total[nf][0]; first[1] = total[nf][1];
                second[0] = total[nf][2]; second[1] = total[nf][3];
            }
        }
    }
};
#endif

template<int Rows, int TileM, int TileN, int Stages, class Output>
__global__ void projection_prefill_tma(
    const float* input_scale, const float* weight_scale, Output* out, int n, int k,
    int combined, __grid_constant__ const TensorMaps maps) {
#if __CUDA_ARCH__ >= 900
    constexpr int MathWarps = TileM / 16;
    constexpr int MathThreads = MathWarps * 32;
    constexpr int StageBytes = (TileM + TileN) * 128;
    // 128-byte swizzling cycles every eight rows. Align the first row of
    // both staged tiles to the same origin used by the matrix-load fragments.
    static_assert(TileM % 8 == 0 && StageBytes % 1024 == 0);
    extern __shared__ __align__(1024) uint32_t storage[];
    __shared__ __align__(8) uint64_t ready[Stages], released[Stages];
    const int groups = k / 128;
    const int row_base = (blockIdx.x % (Rows / TileM)) * TileM;
    const int col_base = (blockIdx.x / (Rows / TileM)) * TileN;

    if (threadIdx.x == 0) {
        for (int slot = 0; slot < Stages; ++slot) {
            init(ready + slot, 1);
            init(released + slot, MathWarps);
        }
        // Make initialized barriers visible to the async proxy before copies.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (threadIdx.x >= MathThreads) {
        if (threadIdx.x == MathThreads) {
            for (int g = 0; g < groups; ++g) {
                const int slot = g % Stages;
                // A slot can be overwritten after every math warp finishes reading it.
                if (g >= Stages) wait(released + slot, ((g / Stages) - 1) & 1);
                auto* stage = storage + slot * StageBytes / sizeof(uint32_t);
                asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 "
                             "_, [%0], %1;"
                             :: "r"(shared_address(ready + slot)), "r"(StageBytes)
                             : "memory");
                load_tile(stage, &maps.input, g * 128, row_base, ready + slot);
                load_tile(stage + TileM * 32, &maps.weight, g * 128, col_base, ready + slot);
            }
        }
        return;
    }
    WarpAccumulator<TileN> accumulator;
    const int lane = threadIdx.x & 31;
    const int warp_row = (threadIdx.x / 32) * 16;
    const int row = row_base + warp_row + lane / 4;
    for (int g = 0; g < groups; ++g) {
        const int slot = g % Stages;
        const auto* stage = storage + slot * StageBytes / sizeof(uint32_t);
        wait(ready + slot, (g / Stages) & 1);
        accumulator.add(stage, stage + TileM * 32, warp_row,
                        input_scale[row * groups + g], input_scale[(row + 8) * groups + g],
                        weight_scale[(col_base / 128) * groups + g], combined);
        // A release represents all lanes of this warp, including the last
        // ldmatrix reader. Final uses have no later producer waiting on them.
        __syncwarp();
        if (lane == 0 && g + Stages < groups) release_stage(released + slot);
    }
    accumulator.store(out, row, col_base, n);
#endif
}

// Output tiles track every math lane's release through the typed CUDA barrier.
// The producer reuses each slot only after the final shared operand reader.
template<int Rows, int TileM, int TileN, int Stages, class Output>
__global__ void projection_prefill_output(
    const float* activation_scale, const float* weights_scale, Output* out,
    int n, int k, int combined, __grid_constant__ const TensorMaps maps) {
#if __CUDA_ARCH__ >= 900
    using Barrier = cuda::barrier<cuda::thread_scope_block>;
    constexpr int MathThreads = (TileM / 16) * 32;
    constexpr int StageBytes = (TileM + TileN) * 128;
    static_assert(TileM % 16 == 0 && StageBytes % 1024 == 0 && 128 % TileN == 0);
    extern __shared__ __align__(1024) uint32_t storage[];
    __shared__ Barrier ready[Stages], released[Stages];
    const int groups = k / 128;
    const int row_base = (blockIdx.x % (Rows / TileM)) * TileM;
    const int col_base = (blockIdx.x / (Rows / TileM)) * TileN;
    const int lane = threadIdx.x & 31;
    if (threadIdx.x == 0) {
        for (int slot = 0; slot < Stages; ++slot) {
            init(ready + slot, 1);
            init(released + slot, MathThreads);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x >= MathThreads) {
        if (lane != 0) return;
        for (int g = 0; g < groups; ++g) {
            const int slot = g % Stages;
            if (g >= Stages) released[slot].wait_parity(((g / Stages) - 1) & 1);
            auto* stage = storage + slot * StageBytes / sizeof(uint32_t);
            auto& barrier = ready[slot];
            (void)cuda::device::barrier_arrive_tx(barrier, 1, StageBytes);
            const auto* handle = cuda::device::barrier_native_handle(barrier);
            load_tile(stage, &maps.input, g * 128, row_base, handle);
            load_tile(stage + TileM * 32, &maps.weight, g * 128, col_base, handle);
        }
        return;
    }

    WarpAccumulator<TileN> accumulator;
    const int warp_row = (threadIdx.x / 32) * 16;
    const int row = row_base + warp_row + lane / 4;
    for (int g = 0; g < groups; ++g) {
        const int slot = g % Stages;
        const auto* stage = storage + slot * StageBytes / sizeof(uint32_t);
        ready[slot].wait_parity((g / Stages) & 1);
        accumulator.add(stage, stage + TileM * 32, warp_row,
                        activation_scale[row * groups + g],
                        activation_scale[(row + 8) * groups + g],
                        weights_scale[(col_base / 128) * groups + g], combined);
        if (g + Stages < groups) (void)released[slot].arrive();
    }
    accumulator.store(out, row, col_base, n);
#endif
}

int encode(PFN_cuTensorMapEncodeTiled_v12000 encode_tiled, CUtensorMap* map,
           const void* base, int rows, int inner, int tile) {
    const cuuint64_t sizes[] = {cuuint64_t(inner), cuuint64_t(rows)};
    const cuuint64_t strides[] = {cuuint64_t(inner)};
    const cuuint32_t box[] = {128, cuuint32_t(tile)};
    const cuuint32_t steps[] = {1, 1};
    return int(encode_tiled(map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2,
        const_cast<void*>(base), sizes, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}

template<TmaPresetRole Role, int Rows, int TileM, int TileN, int Stages, class Output>
constexpr auto prefill_kernel() {
    if constexpr (Role == TmaPresetRole::Input) {
        return projection_prefill_tma<Rows, TileM, TileN, Stages, Output>;
    } else {
        return projection_prefill_output<Rows, TileM, TileN, Stages, Output>;
    }
}

template<TmaPresetRole Role, int Rows, int TileM, int TileN, int Stages>
int prepare(const void* input, const void* weight, int n, int k, void* storage) {
    cudaFuncAttributes attributes{};
    const auto bf16 = prefill_kernel<Role, Rows, TileM, TileN, Stages, __nv_bfloat16>();
    const auto f32 = prefill_kernel<Role, Rows, TileM, TileN, Stages, float>();
    auto status = cudaFuncGetAttributes(&attributes, bf16);
    if (status != cudaSuccess) return int(status);
    if (attributes.binaryVersion < 90) return TmaUnavailable;

    // Resolve the driver ABI through the existing CUDA runtime at cold bind.
    // This keeps the native kernel library's link dependencies unchanged.
    void* entry = nullptr;
    cudaDriverEntryPointQueryResult resolved;
    status = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &entry, 12000, cudaEnableDefault, &resolved);
    if (status == cudaErrorNotSupported) return TmaUnavailable;
    if (status != cudaSuccess) return int(status);
    if (resolved != cudaDriverEntryPointSuccess || !entry) return TmaUnavailable;
    const auto encoder = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(entry);

    TensorMaps maps{};
    if (int code = encode(encoder, &maps.input, input, Rows, k, TileM)) return code;
    if (int code = encode(encoder, &maps.weight, weight, n, k, TileN)) return code;
    constexpr int Scratch = (TileM + TileN) * 128 * Stages;
    status = cudaFuncSetAttribute(bf16, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  Scratch);
    if (status != cudaSuccess) return int(status);
    status = cudaFuncSetAttribute(f32, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  Scratch);
    if (status != cudaSuccess) return int(status);
    std::memcpy(storage, &maps, sizeof(maps));
    return 0;
}

template<TmaPresetRole Role, int Rows, int TileM, int TileN, int Stages, class Output>
void enqueue(const float* input_scale, const float* weight_scale, Output* out, int n, int k,
             int combined, const TensorMaps& maps, cudaStream_t stream) {
    constexpr int Threads = (TileM / 16 + 1) * 32;
    constexpr int Scratch = (TileM + TileN) * 128 * Stages;
    constexpr int RowTiles = Rows / TileM;
    if constexpr (Role == TmaPresetRole::Input) {
        projection_prefill_tma<Rows, TileM, TileN, Stages>
            <<<RowTiles * (n / TileN), Threads, Scratch, stream>>>(
                input_scale, weight_scale, out, n, k, combined, maps);
    } else {
        projection_prefill_output<Rows, TileM, TileN, Stages>
            <<<RowTiles * (n / TileN), Threads, Scratch, stream>>>(
                input_scale, weight_scale, out, n, k, combined, maps);
    }
}
#endif
} // namespace
} // namespace tau_fp8_prefill

extern "C" int tau_prepare_fp8_tma(
    int preset, const void* input, const void* weight, void* maps) {
#if CUDART_VERSION >= 12050
    if (!input || !weight || !maps || (uintptr_t(input) | uintptr_t(weight)) % 16)
        return int(cudaErrorInvalidValue);
    switch (preset) {
#define FP8_TMA(SLOT, MAJOR, MINOR, SMS, ROWS, N, K, TM, TN, STAGES, ROLE)             \
    case SLOT:                                                                     \
        return tau_fp8_prefill::prepare<tau_fp8_prefill::TmaPresetRole::ROLE,         \
                                        ROWS, TM, TN, STAGES>(input, weight, N, K, maps);
#include "fp8_prefill_tma.def"
#undef FP8_TMA
    default: return int(cudaErrorInvalidValue);
    }
#else
    return tau_fp8_prefill::TmaUnavailable;
#endif
}

extern "C" int tau_launch_fp8_tma(
    int preset, const void* maps, const float* input_scale, const float* weight_scale,
    void* out, int bf16, int combined, void* stream) {
#if CUDART_VERSION >= 12050
    if (!maps || !input_scale || !weight_scale || !out ||
        uintptr_t(out) % alignof(float) || (bf16 != 0 && bf16 != 1))
        return int(cudaErrorInvalidValue);
    tau_fp8_prefill::TensorMaps descriptors;
    std::memcpy(&descriptors, maps, sizeof(descriptors));
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    switch (preset) {
#define FP8_TMA(SLOT, MAJOR, MINOR, SMS, ROWS, N, K, TM, TN, STAGES, ROLE)           \
    case SLOT:                                                                     \
        if (bf16) tau_fp8_prefill::enqueue<tau_fp8_prefill::TmaPresetRole::ROLE,       \
                                           ROWS, TM, TN, STAGES>(                   \
            input_scale, weight_scale, static_cast<__nv_bfloat16*>(out), N, K,       \
            combined, descriptors, cuda_stream);                                    \
        else tau_fp8_prefill::enqueue<tau_fp8_prefill::TmaPresetRole::ROLE,           \
                                       ROWS, TM, TN, STAGES>(                       \
            input_scale, weight_scale, static_cast<float*>(out), N, K, combined,     \
            descriptors, cuda_stream);                                              \
        return int(cudaGetLastError());
#include "fp8_prefill_tma.def"
#undef FP8_TMA
    default: return int(cudaErrorInvalidValue);
    }
#else
    return tau_fp8_prefill::TmaUnavailable;
#endif
}
