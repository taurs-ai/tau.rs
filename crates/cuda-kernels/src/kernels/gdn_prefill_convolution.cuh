// Four-tap filtering for both ordinary BF16 and the FP8 reference contract.
// Reference products round through BF16 before the FP32 sum and SiLU; only the
// final activation rounds again. Raw projected history is always read-only.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>

namespace tau_gdn_prefill {
// Match the decode activation's FP32 expression and round the activated value
// once for consumers of the filtered BF16 Q/K/V.
__device__ __forceinline__ __nv_bfloat16 silu_bf16(float sum) {
    return __float2bfloat16_rn(sum / (1.f + expf(-sum)));
}

__device__ __forceinline__ float
convolve(const __nv_bfloat16 *input, const __nv_bfloat16 *history,
         const __nv_bfloat16 *weight, int channel, int token, long long channel_stride,
         long long token_stride, long long history_channel_stride,
         long long history_token_stride) {
    float sum = 0.f;
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        const long long position = static_cast<long long>(token) + 1 + tap;
        const float value = __bfloat162float(
            position < 4
                ? history[channel * history_channel_stride +
                          position * history_token_stride]
                : input[channel * channel_stride + (position - 4) * token_stride]);
        const float gain = __bfloat162float(
            weight[static_cast<long long>(channel) * 4 + tap]);
        const float product =
            __bfloat162float(__float2bfloat16_rn(__fmul_rn(value, gain)));
        sum = __fadd_rn(sum, product);
    }
    return __bfloat162float(silu_bf16(sum));
}

/// Computes the ordinary BF16 four-tap filter with the original FP32 product
/// and reduction order. Callers retain the sum through SiLU when requested.
__device__ __forceinline__ float
convolve_fp32_products(const __nv_bfloat16 *input, const __nv_bfloat16 *history,
                       const __nv_bfloat16 *weight, int channel, int token,
                       long long input_channel_stride, long long input_token_stride,
                       long long history_channel_stride, long long history_token_stride) {
    float products[4];
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        // Treat history[4] and input[T] as one sequence without concatenating them.
        // Skip the history-only window at position 0: output token 0 uses
        // history[1], history[2], history[3], input[0]. Later windows slide forward
        // until all four values come from this chunk. The newest value is always
        // input[token], so the filter never reads a future token.
        const long long position = static_cast<long long>(token) + 1 + tap;
        const __nv_bfloat16 value = position < 4
                                        ? history[channel * history_channel_stride +
                                                  position * history_token_stride]
                                        : input[channel * input_channel_stride +
                                                (position - 4) * input_token_stride];
        products[tap] = __fmul_rn(
            __bfloat162float(value),
            __bfloat162float(weight[static_cast<long long>(channel) * 4 + tap]));
    }
    // Retain the accepted pairwise FP32 reduction. cuBLAS reduction order varies
    // with GPU/shape; near BF16 midpoints its rounded result can differ by one
    // BF16 step. Accuracy is checked against unoptimized FP32, not bitwise
    // cuBLAS agreement. Explicit adds fix the reduction independently of the
    // chosen epilogue.
    return __fadd_rn(__fadd_rn(products[0], products[1]),
                     __fadd_rn(products[2], products[3]));
}
} // namespace tau_gdn_prefill
