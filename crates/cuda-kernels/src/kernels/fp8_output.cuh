// Storage policy shared by common FP8 prefill and decode kernels. Arithmetic
// stays FP32 in both instantiations; only the final store changes. BF16 callers
// replace the former FP32 tensor plus cast at exactly the same RNE boundary.
#pragma once
#include <cuda_bf16.h>
#include <cstdint>

namespace tau_fp8 {
// Compile-time epilogue policy used by both native prefill and decode GEMM.
// Receipt identifies the physical store; round converts only the final FP32
// accumulator. No policy instance or device scratch is allocated.
template <typename T> struct OutputStore;

// FP32 diagnostics and routed weighting retain the complete accumulator.
// round is an identity; Receipt keeps the existing kernel-profile word intact.
template <> struct OutputStore<float> {
    static constexpr uint32_t Receipt = 0;
    __device__ __forceinline__ static float round(float value) {
        return value;
    }
};

// Common projections finish at their established BF16 boundary. round applies
// RNE after all scale/FMA work, while Receipt proves a direct BF16 store ran.
// Callers therefore need no global FP32 result followed by a separate cast.
template <> struct OutputStore<__nv_bfloat16> {
    // Keep the six-word receipt layout: the low bits retain the kernel ID.
    static constexpr uint32_t Receipt = 1u << 16;
    __device__ __forceinline__ static __nv_bfloat16 round(float value) {
        return __float2bfloat16_rn(value);
    }

    // Cooperative gate/up publishes two neighboring accumulators in one aligned
    // store. Offset views and a final odd column keep scalar BF16 rounding.
    __device__ __forceinline__ static void store_pair(
        __nv_bfloat16* output, int remaining, float first, float second) {
        if (remaining >= 2 && reinterpret_cast<uintptr_t>(output) % 4 == 0) {
            *reinterpret_cast<__nv_bfloat162*>(output) =
                __floats2bfloat162_rn(first, second);
        } else {
            output[0] = round(first);
            if (remaining >= 2) output[1] = round(second);
        }
    }
};
} // namespace tau_fp8
