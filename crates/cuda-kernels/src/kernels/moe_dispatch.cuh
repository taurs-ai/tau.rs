#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>

// Router schema shared by device dispatch and expert projections. Tile retains
// the control kernel geometry; configurable prefill receives its M explicitly.
namespace tau_moe {
constexpr int Experts = 256, TopK = 8, Tile = 16;
constexpr int Status = 2 * Experts, PaddedRows = Status + 1;

__device__ __forceinline__ float contribution_fp32(float value) { return value; }
__device__ __forceinline__ float contribution_fp32(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

// All callers sum token/rank contributions in deterministic order and write
// BF16 once. Native BF16 prefill supplies FP32 contributions.
template <typename Contribution>
__device__ __forceinline__ __nv_bfloat16 combine_ranked(
    const Contribution* contributions, int width, int column) {
    float sum = 0.f;
    #pragma unroll
    for (int rank = 0; rank < TopK; ++rank)
        sum = __fadd_rn(sum, contribution_fp32(contributions[(size_t)rank * width + column]));
    return __float2bfloat16_rn(sum);
}
}
