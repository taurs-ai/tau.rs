// FP8-only launch composition; tuned BF16 runners/kernels remain independent.
// "Grouped" schedules independent expert GEMMs in coordinated GPU grids. This
// is separate from fusion of consecutive operations: routing, quantization,
// grouped gate/up, activation, grouped down and combine remain explicit stages.
// The grouped-token/packed-weight design matches SGLang's Triton FP8 MoE contract:
// routed FP32 accumulation, routing weights before BF16 contribution storage,
// then an FP32 route-rank reduction. No expanded BF16 expert bank is retained.
#include "fp8_moe.cuh"
#include "moe_dispatch.cuh"
#include <climits>
#include <cmath>
#include <cuda_runtime.h>

extern "C" int tau_launch_moe_routing_fp32(const void *, float *, int, void *);
extern "C" int tau_launch_moe_prefill_dispatch(const float *, int *, int *, int *,
                                               int *, int, int, int, void *);
extern "C" int tau_launch_moe_prefill_combine(const void *, void *, const int *, int,
                                              int, void *);
extern "C" int tau_launch_fp8_quantize(const void *, void *, float *, int, int, void *);
extern "C" int tau_launch_silu_and_mul(const void *, void *, int, int, int, void *);

namespace {
// Single-token decode already has eight selected experts. Validate that small
// worklist directly instead of padding/sorting through all 256 expert buckets.
__global__ void decode_status(const float *routes, int *meta) {
    if (threadIdx.x)
        return;
    int invalid = 0;
    for (int rank = 0; rank < tau_moe::TopK; ++rank) {
        float id = routes[rank], weight = routes[tau_moe::TopK + rank];
        invalid |= !isfinite(id) || id < 0 || id >= tau_moe::Experts ||
                   floorf(id) != id || !isfinite(weight) || weight < 0;
        for (int previous = 0; previous < rank; ++previous)
            invalid |= id == routes[previous];
    }
    meta[tau_moe::Status] = invalid;
}

// Check capacities before any launch. The caller owns native FP8-capable device
// selection, immutable encoded banks and disjoint, aligned buffer lifetimes.
bool valid(const tau_fp8_moe::Launch *p) {
    if (!p || !p->input || !p->logits || !p->gate_up || !p->down || !p->gate_scale ||
        !p->down_scale || !p->quantized_input || !p->input_scale ||
        !p->quantized_down || !p->activated_scale || !p->routes || !p->meta ||
        !p->projected || !p->activated || !p->contributions || !p->output ||
        p->tokens <= 0 || p->tokens > 65535 || p->hidden < 256 ||
        p->intermediate < 256 || p->hidden % 128 || p->intermediate % 128 ||
        p->capacity <= 0 || (p->tile_n != 32 && p->tile_n != 64 && p->tile_n != 128) ||
        (p->decode != 0 && p->decode != 1))
        return false;
    if (p->decode) {
        if (p->tokens != 1 || p->capacity != 8)
            return false;
    } else {
        long long assignments = (long long)p->tokens * 8;
        long long bound = assignments + min(assignments, 256LL) * 15;
        if (!p->offsets || !p->slots || !p->tiles || p->capacity % 16 ||
            p->capacity < (bound + 15) / 16 * 16)
            return false;
    }
    return (long long)p->tokens * p->hidden <= INT_MAX &&
           (long long)p->capacity * p->intermediate * 2 <= INT_MAX &&
           (long long)p->tokens * 8 * p->hidden <= INT_MAX &&
           (reinterpret_cast<uintptr_t>(p->gate_up) & 15) == 0 &&
           (reinterpret_cast<uintptr_t>(p->down) & 15) == 0;
}
} // namespace

// One stateless entry queues both phases using already allocated FP8 storage.
// Original input rows are quantized once and shared across their selected
// experts; distinct activated expert rows receive independent down-input scales.
extern "C" int tau_launch_fp8_moe(const tau_fp8_moe::Launch *p, void *stream) {
    if (!valid(p))
        return (int)cudaErrorInvalidValue;
    if (p->receipts) {
        int code = (int)cudaMemsetAsync(p->receipts, 0, 524 * sizeof(uint32_t),
                                        (cudaStream_t)stream);
        if (code)
            return code;
    }
    int code = tau_launch_moe_routing_fp32(p->logits, p->routes, p->tokens, stream);
    if (code)
        return code;
    if (p->decode) {
        decode_status<<<1, 32, 0, (cudaStream_t)stream>>>(p->routes, p->meta);
        code = (int)cudaGetLastError();
    } else {
        code = tau_launch_moe_prefill_dispatch(p->routes, p->meta, p->offsets, p->slots,
                                               p->tiles, p->tokens, p->capacity, 16,
                                               stream);
    }
    if (code)
        return code;
    code = tau_launch_fp8_quantize(p->input, p->quantized_input, p->input_scale,
                                   p->tokens, p->hidden, stream);
    if (code)
        return code;
    code = tau_launch_fp8_moe_projection(p, 0, stream);
    if (code)
        return code;
    code = tau_launch_silu_and_mul(p->projected, p->activated, p->capacity,
                                   p->intermediate, 1, stream);
    if (code)
        return code;
    code = tau_launch_fp8_quantize(p->activated, p->quantized_down, p->activated_scale,
                                   p->capacity, p->intermediate, stream);
    if (code)
        return code;
    code = tau_launch_fp8_moe_projection(p, 1, stream);
    if (code)
        return code;
    return tau_launch_moe_prefill_combine(p->contributions, p->output, p->meta,
                                          p->tokens, p->hidden, stream);
}
