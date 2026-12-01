#pragma once

#include "gdn_prefill_convolution.cuh"

namespace tau_gdn_prefill {
// Shared projected-convolution boundary for the two prefill layouts. Read
// token-major BF16 projections and channel-major BF16 history and weights.
template <bool LegacyProducts>
__device__ __forceinline__ float projected_activation(
    const __nv_bfloat16 *input, const __nv_bfloat16 *history,
    const __nv_bfloat16 *weight, int channel, int token, long long token_stride) {
    if constexpr (LegacyProducts) {
        const float sum = convolve_fp32_products(
            input, history, weight, channel, token, 1, token_stride, 4, 1);
        return __bfloat162float(silu_bf16(sum));
    }
    return convolve(input, history, weight, channel, token, 1, token_stride, 4, 1);
}

// A 128-thread CTA normalizes one token and grouped Q/K head. Both output
// layouts retain the same FP32 pairwise sum and optional BF16 boundary.
__device__ __forceinline__ void normalize_projected_pair(
    float &q, float &k, int round_normalized) {
    const int row = threadIdx.x;
    __shared__ float qs[128], ks[128];
    qs[row] = __fmul_rn(q, q);
    ks[row] = __fmul_rn(k, k);
    for (int stride = 64; stride > 0; stride /= 2) {
        __syncthreads();
        if (row < stride) {
            qs[row] = __fadd_rn(qs[row], qs[row + stride]);
            ks[row] = __fadd_rn(ks[row], ks[row + stride]);
        }
    }
    __syncthreads();
    q = __fdiv_rn(q, sqrtf(__fadd_rn(qs[0], 1e-6f)));
    k = __fdiv_rn(k, sqrtf(__fadd_rn(ks[0], 1e-6f)));
    if (round_normalized) {
        q = __bfloat162float(__float2bfloat16_rn(q));
        k = __bfloat162float(__float2bfloat16_rn(k));
    }
}

constexpr float ProjectedQueryScale = 0x1.6a09e6p-4f;
} // namespace tau_gdn_prefill
