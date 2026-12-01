// Multi-token FP32 GDN recurrence. Each lane retains one complete state column
// across the sequence. Inputs are normalized/scaled by the reference preparation.
// Separate state input/output makes eager execution and CUDA capture identical.
#include <cuda_runtime.h>
#include <cstdint>

#if CUDART_VERSION >= 12050
#include <cuda.h>
#include <cuda/barrier>
#include <cudaTypedefs.h>
#include <cstring>
#endif

namespace {
// Reproduce Candle fast_sum's 128-element tree, including separately rounded
// products. Compile-time indices keep the retained state in registers. Splitting
// even/odd leaves recreates the tree's first 0+64, then 0+32, ..., finally 0+1.
template<int Count, int Start = 0, int Step = 1>
__device__ __forceinline__ float dot(
    const float (&state)[128], const volatile float* vector) {
    if constexpr (Count == 1) {
        return __fmul_rn(state[Start], vector[Start]);
    } else {
        return __fadd_rn(dot<Count / 2, Start, Step * 2>(state, vector),
                        dot<Count / 2, Start + Step, Step * 2>(state, vector));
    }
}

__global__ void recurrent_prefill(
    const float* packed, const float* initial, float* output,
    int tokens, int heads) {
    const int lane = threadIdx.x;
    const int head = blockIdx.y;
    const int column = blockIdx.x * 32 + lane;
    const long long state_offset = (static_cast<long long>(head) * 128) * 128 + column;
    __shared__ volatile float query[128];
    __shared__ volatile float key[128];
    float state[128];
    #pragma unroll
    for (int row = 0; row < 128; ++row) {
        state[row] = initial[state_offset + row * 128];
    }
    for (int token = 0; token < tokens; ++token) {
        const long long offset = (static_cast<long long>(token) * heads + head) * 386;
        #pragma unroll
        for (int group = 0; group < 4; ++group) {
            query[group * 32 + lane] = packed[offset + group * 32 + lane];
            key[group * 32 + lane] = packed[offset + 128 + group * 32 + lane];
        }
        __syncwarp();
        const float alpha = packed[offset + 384];
        const float beta = packed[offset + 385];
        #pragma unroll
        for (int row = 0; row < 128; ++row) {
            state[row] = __fmul_rn(state[row], alpha);
        }
        const float prediction = dot<128>(state, key);
        const float delta = __fmul_rn(
            __fsub_rn(packed[offset + 256 + column], prediction), beta);
        #pragma unroll
        for (int row = 0; row < 128; ++row) {
            state[row] = __fadd_rn(state[row], __fmul_rn(key[row], delta));
        }
        output[(static_cast<long long>(token) * heads + head) * 128 + column] =
            dot<128>(state, query);
        __syncwarp();
    }
    float* final_state = output + static_cast<long long>(tokens) * heads * 128;
    #pragma unroll
    for (int row = 0; row < 128; ++row) {
        final_state[state_offset + row * 128] = state[row];
    }
}

// One lane holds an interleaved subtree of the original 128-term reduction.
// A four-lane column group joins those subtrees in the original even/odd order;
// separately rounded products/adds preserve the one-warp prefill control.
template<int Groups, int Count, int Start = 0, int Step = 1>
__device__ __forceinline__ float partition_dot(
    const float (&state)[128 / Groups], const float* vector,
    int partition) {
    if constexpr (Count == 1) {
        return __fmul_rn(state[Start], vector[partition + Groups * Start]);
    } else {
        return __fadd_rn(
            partition_dot<Groups, Count / 2, Start, Step * 2>(
                state, vector, partition),
            partition_dot<Groups, Count / 2, Start + Step, Step * 2>(
                state, vector, partition));
    }
}

// Only the group's first lane needs the complete result. Descending shuffle
// distances join (p0+p2)+(p1+p3) for four lanes; other group lanes' results are
// discarded. The caller broadcasts delta after computing it at that first lane.
template<int Groups>
__device__ __forceinline__ float column_sum(float value) {
    #pragma unroll
    for (int distance = Groups / 2; distance > 0; distance /= 2) {
        value = __fadd_rn(value,
            __shfl_down_sync(0xffffffff, value, distance, Groups));
    }
    return value;
}

// Advance one token for the lane's partition of a state column. Both
// multi-warp kernels provide resident shared inputs and publish the
// readout from the first lane of each column group.
template<int Warps>
__device__ __forceinline__ float advance_token(
    float (&state)[128 / Warps], const float* query, const float* key,
    const float* column_value, const float* gates, int partition) {
    constexpr int Rows = 128 / Warps;
    const float alpha = gates[0], beta = gates[1];
    #pragma unroll
    for (int index = 0; index < Rows; ++index) {
        state[index] = __fmul_rn(state[index], alpha);
    }
    const float prediction = column_sum<Warps>(
        partition_dot<Warps, Rows>(state, key, partition));
    float delta = 0.f;
    if (partition == 0) {
        delta = __fmul_rn(__fsub_rn(*column_value, prediction), beta);
    }
    delta = __shfl_sync(0xffffffff, delta, 0, Warps);
    #pragma unroll
    for (int index = 0; index < Rows; ++index) {
        state[index] = __fadd_rn(state[index],
            __fmul_rn(key[partition + Warps * index], delta));
    }
    return column_sum<Warps>(partition_dot<Warps, Rows>(state, query, partition));
}

// Prepared/eager prefill can distribute the same 128x32 state tile over several
// warps. Each warp owns distinct value columns; a lane group splits one column's
// key rows. Shared inputs are read-only between the two per-token CTA barriers.
// State stays lane-private and tokens retain their original sequential order.
template<int Warps>
__global__ void recurrent_prefill_warps(
    const float* packed, const float* initial, float* output,
    int tokens, int heads) {
    static_assert(Warps == 2 || Warps == 4 || Warps == 8);
    constexpr int Rows = 128 / Warps;
    constexpr int ColumnsPerWarp = 32 / Warps;
    const int thread = threadIdx.x;
    const int warp = thread / 32, lane = thread % 32;
    const int partition = lane % Warps;
    const int local_column = warp * ColumnsPerWarp + lane / Warps;
    const int column = blockIdx.x * 32 + local_column;
    const int head = blockIdx.y;
    const long long state_offset = static_cast<long long>(head) * 128 * 128;
    // CTA barriers bound the lifetime of these read-only token inputs. Ordinary
    // loads let the compiler retain/reuse key values across prediction/update.
    __shared__ float query[128], key[128], value[32], gates[2];
    float state[Rows];
    #pragma unroll
    for (int index = 0; index < Rows; ++index) {
        const int row = partition + Warps * index;
        state[index] = initial[state_offset + row * 128 + column];
    }
    for (int token = 0; token < tokens; ++token) {
        const long long offset =
            (static_cast<long long>(token) * heads + head) * 386;
        #pragma unroll
        for (int row = thread; row < 128; row += Warps * 32) {
            query[row] = packed[offset + row];
            key[row] = packed[offset + 128 + row];
        }
        if (thread < 32) value[thread] = packed[offset + 256
            + blockIdx.x * 32 + thread];
        if (thread == 0) {
            gates[0] = packed[offset + 384];
            gates[1] = packed[offset + 385];
        }
        __syncthreads();
        const float readout = advance_token<Warps>(
            state, query, key, value + local_column, gates, partition);
        if (partition == 0) {
            output[(static_cast<long long>(token) * heads + head) * 128
                + column] = readout;
        }
        __syncthreads();
    }
    float* final_state = output + static_cast<long long>(tokens) * heads * 128;
    #pragma unroll
    for (int index = 0; index < Rows; ++index) {
        const int row = partition + Warps * index;
        final_state[state_offset + row * 128 + column] = state[index];
    }
}

#if CUDART_VERSION >= 12050
// The BF16 producer pads its FP32 records to complete 16-byte sectors for
// the four-token TMA transfer.
constexpr int PanelTokens = 4, QkWords = 256, ValueGateWords = 132;
constexpr int PanelWords = QkWords + ValueGateWords;
constexpr int PanelHeads = 32, ChunkTokens = 256, PanelThreads = 64;
static_assert(PanelWords * sizeof(float) % 16 == 0);

// Each block overlaps two panels in shared memory. The separate aligned
// destinations let each TMA transfer fit its tensor-map box limits.
struct alignas(128) GdnPanel {
    float qk[PanelTokens][QkWords];
    alignas(128) float value_gate[PanelTokens][ValueGateWords];
};

// Maps point to the same immutable token-major FP32 input. They are encoded
// once on the host and copied by value into every launch or graph node.
struct PanelMaps {
    CUtensorMap qk;
    CUtensorMap value_gate;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
using PanelBarrier = cuda::barrier<cuda::thread_scope_block>;

__device__ __forceinline__ uint32_t panel_address(const void* p) {
    return uint32_t(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void prefetch_panel_tma(
    GdnPanel& destination, const PanelMaps& maps, int head, int token,
    PanelBarrier& ready) {
    constexpr int Bytes = PanelWords * PanelTokens * sizeof(float);
    (void)cuda::device::barrier_arrive_tx(ready, 1, Bytes);
    const uint32_t barrier =
        panel_address(cuda::device::barrier_native_handle(ready));
    const int offset = head * PanelWords;
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global."
                 "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(panel_address(destination.qk)), "l"(&maps.qk),
                    "r"(offset), "r"(token), "r"(barrier) : "memory");
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global."
                 "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(panel_address(destination.value_gate)),
                    "l"(&maps.value_gate), "r"(offset + QkWords),
                    "r"(token), "r"(barrier) : "memory");
}
#endif

// Each block keeps the stock W2 state tile and FP32 reduction tree. Inputs
// for future tokens are independent and may arrive early; state advances
// through the panel strictly in token order.
__global__ void recurrent_prefill_panel(
    const float* initial, float* output, __grid_constant__ const PanelMaps maps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int Warps = 2, Rows = 128 / Warps;
    const int thread = threadIdx.x;
    const int warp = thread / 32, lane = thread % 32;
    const int partition = lane % Warps;
    const int local_column = warp * (32 / Warps) + lane / Warps;
    const int column = blockIdx.x * 32 + local_column;
    const int head = blockIdx.y;
    const long long state_offset = static_cast<long long>(head) * 128 * 128;
    __shared__ GdnPanel panels[2];
    __shared__ PanelBarrier ready[2];

    if (thread == 0) {
        init(ready, 1);
        init(ready + 1, 1);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (thread == 0) {
        prefetch_panel_tma(panels[0], maps, head, 0, ready[0]);
    }

    float state[Rows];
    #pragma unroll
    for (int index = 0; index < Rows; ++index) {
        const int row = partition + Warps * index;
        state[index] = initial[state_offset + row * 128 + column];
    }
    constexpr int Groups = ChunkTokens / PanelTokens;
    for (int group = 0; group < Groups; ++group) {
        const int bank = group & 1, next = bank ^ 1;
        if (thread == 0 && group + 1 < Groups) {
            const int token = (group + 1) * PanelTokens;
            prefetch_panel_tma(panels[next], maps, head, token, ready[next]);
        }
        ready[bank].wait_parity((group / 2) & 1);

        // Keep the loop rolled so the compiler does not stretch 64 state
        // registers across four inlined copies of the recurrence.
        #pragma unroll 1
        for (int i = 0; i < PanelTokens; ++i) {
            const float* query = panels[bank].qk[i];
            const float* key = query + 128;
            const float* value_gate = panels[bank].value_gate[i];
            const float readout = advance_token<Warps>(
                state, query, key, value_gate + column, value_gate + 128, partition);
            if (partition == 0) {
                const int token = group * PanelTokens + i;
                output[(static_cast<long long>(token) * PanelHeads + head) * 128
                       + column] = readout;
            }
        }
        // Order every partition's shared reads before a future TMA refill.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
    }
    float* final_state = output + static_cast<long long>(ChunkTokens) * PanelHeads * 128;
    #pragma unroll
    for (int index = 0; index < Rows; ++index) {
        const int row = partition + Warps * index;
        final_state[state_offset + row * 128 + column] = state[index];
    }
#endif
}

// Both maps share the packed tensor's stride and differ in their box widths.
CUresult encode_panel(PFN_cuTensorMapEncodeTiled_v12000 encode, CUtensorMap& map,
                      const float* input, int width) {
    const cuuint64_t dimensions[] = {PanelHeads * PanelWords, ChunkTokens};
    const cuuint64_t stride[] = {PanelHeads * PanelWords * sizeof(float)};
    const cuuint32_t box[] = {cuuint32_t(width), PanelTokens}, steps[] = {1, 1};
    return encode(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, const_cast<float*>(input),
                  dimensions, stride, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
#endif
}  // namespace

// Build both tensor maps on the current context before the program records
// the recurrence. Leave the ordinary implementation available when TMA
// cannot run with the loaded library, launch image or driver.
extern "C" int tau_prepare_gdn_prefill_panel(const float* input, void* descriptor) {
    if (!input || !descriptor || (reinterpret_cast<uintptr_t>(input) & 15))
        return int(cudaErrorInvalidValue);
#if CUDART_VERSION >= 12050
    cudaFuncAttributes image{};
    const auto loaded = cudaFuncGetAttributes(&image, recurrent_prefill_panel);
    if (loaded == cudaErrorInvalidDeviceFunction || loaded == cudaErrorNoKernelImageForDevice ||
        loaded == cudaErrorNotSupported || (loaded == cudaSuccess && image.ptxVersion < 90))
        return -1;
    if (loaded != cudaSuccess)
        return int(loaded);

    void* entry = nullptr;
    cudaDriverEntryPointQueryResult resolved;
    const auto status = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &entry, 12000, cudaEnableDefault, &resolved);
    if (status == cudaErrorNotSupported)
        return -1;
    if (status != cudaSuccess)
        return int(status);
    if (resolved != cudaDriverEntryPointSuccess || !entry)
        return -1;
    const auto encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(entry);

    PanelMaps maps{};
    auto code = encode_panel(encode, maps.qk, input, QkWords);
    if (code == CUDA_SUCCESS)
        code = encode_panel(encode, maps.value_gate, input, ValueGateWords);
    if (code == CUDA_ERROR_NOT_SUPPORTED)
        return -1;
    if (code != CUDA_SUCCESS)
        return int(code);
    static_assert(sizeof(PanelMaps) == 256);
    std::memcpy(descriptor, &maps, sizeof(maps));
    return 0;
#else
    return -1;
#endif
}

// The CUDA-aligned copy is passed by value to the recorded kernel node.
extern "C" int tau_launch_gdn_prefill_panel(
    const void* descriptor, const float* initial, float* output, void* stream) {
    if (!descriptor || !initial || !output || !stream)
        return int(cudaErrorInvalidValue);
#if CUDART_VERSION >= 12050
    PanelMaps maps{};
    std::memcpy(&maps, descriptor, sizeof(maps));
    const dim3 grid(4, PanelHeads);
    recurrent_prefill_panel<<<grid, PanelThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        initial, output, maps);
    return int(cudaPeekAtLastError());
#else
    return int(cudaErrorNotSupported);
#endif
}

extern "C" int tau_launch_gdn_prefill_recurrence(
    const float* input, const float* initial, float* output,
    int tokens, int heads, void* stream) {
    if (!input || !initial || !output || !stream || tokens <= 1 || heads <= 0) {
        return -1;
    }
    recurrent_prefill<<<dim3(4, heads), 32, 0,
        static_cast<cudaStream_t>(stream)>>>(input, initial, output, tokens, heads);
    return static_cast<int>(cudaGetLastError());
}

// Cold-selected exact layout for eager/prepared prefill. The original entrypoint
// remains the one-warp control and the automatic unqualified-device fallback.
extern "C" int tau_launch_gdn_prefill_recurrence_warps(
    const float* input, const float* initial, float* output,
    int tokens, int heads, int warps, void* stream) {
    if (warps == 1) {
        return tau_launch_gdn_prefill_recurrence(
            input, initial, output, tokens, heads, stream);
    }
    if (!input || !initial || !output || !stream || tokens <= 1 || heads <= 0
        || (warps != 2 && warps != 4 && warps != 8)) {
        return -1;
    }
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (warps == 2) {
        recurrent_prefill_warps<2><<<dim3(4, heads), 64, 0, cuda_stream>>>(
            input, initial, output, tokens, heads);
    } else if (warps == 4) {
        recurrent_prefill_warps<4><<<dim3(4, heads), 128, 0, cuda_stream>>>(
            input, initial, output, tokens, heads);
    } else {
        recurrent_prefill_warps<8><<<dim3(4, heads), 256, 0, cuda_stream>>>(
            input, initial, output, tokens, heads);
    }
    return static_cast<int>(cudaGetLastError());
}
