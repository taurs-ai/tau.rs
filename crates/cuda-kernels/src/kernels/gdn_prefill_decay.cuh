#pragma once
#include <cuda_runtime.h>
#include <cmath>

namespace tau_gdn_prefill {
// Both projected prefill producers must derive the same original log decay
// before exponentiation, including when the corresponding alpha underflows.
__device__ inline float log_decay(float a, float bias, float gain) {
    const float argument = __fadd_rn(a, bias);
    const float correction = logf(__fadd_rn(expf(-fabsf(argument)), 1.f));
    const float step = __fadd_rn(fmaxf(argument, 0.f), correction);
    return __fmul_rn(step, -expf(gain));
}
} // namespace tau_gdn_prefill
