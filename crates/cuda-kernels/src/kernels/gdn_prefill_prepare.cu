// Read strided BF16 convolution output directly. Normalize Q/K and map grouped
// heads while packing the FP32 recurrence input; no expanded Q/K tensors.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include "gdn_prefill_decay.cuh"
#include "gdn_prefill_projected.cuh"

namespace {
__global__ void prepare(const __nv_bfloat16 *mixed, const float *alpha,
                        const __nv_bfloat16 *beta, float *output, int tokens,
                        int key_heads, int value_heads, long long token_stride,
                        long long channel_stride, int round_normalized) {
    const int row = threadIdx.x;
    const int token = blockIdx.x;
    const int head = blockIdx.y;
    const int key_head = head / (value_heads / key_heads);
    const long long base = static_cast<long long>(token) * token_stride;
    const float q =
        __bfloat162float(mixed[base + (key_head * 128 + row) * channel_stride]);
    const float k = __bfloat162float(
        mixed[base + ((key_heads + key_head) * 128 + row) * channel_stride]);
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
    const long long offset = (static_cast<long long>(token) * value_heads + head) * 386;
    float normalized_q = __fdiv_rn(q, sqrtf(__fadd_rn(qs[0], 1e-6f)));
    float normalized_k = __fdiv_rn(k, sqrtf(__fadd_rn(ks[0], 1e-6f)));
    // Reference prefill materializes normalized vectors in BF16 before query
    // scaling. Decode normalizes directly inside the FP32 recurrence instead.
    if (round_normalized) {
        normalized_q = __bfloat162float(__float2bfloat16_rn(normalized_q));
        normalized_k = __bfloat162float(__float2bfloat16_rn(normalized_k));
    }
    output[offset + row] =
        __fmul_rn(normalized_q, static_cast<float>(1.0 / std::sqrt(128.0)));
    output[offset + 128 + row] = normalized_k;
    output[offset + 256 + row] = __bfloat162float(
        mixed[base + ((2 * key_heads + head) * 128 + row) * channel_stride]);
    if (row == 0) {
        output[offset + 384] = alpha[token * value_heads + head];
        output[offset + 385] = __bfloat162float(beta[token * value_heads + head]);
    }
}
} // namespace

namespace {
// One block normalizes each key head once, then reuses Q/K for its value heads.
// The caller retains projections, history and packed output for the graph and
// publishes raw history separately after success.
template <bool ComputeGates, bool LegacyProducts = false, int PackedWidth = 386>
__global__ void
gdn_prepare_projected(const __nv_bfloat16 *input, const __nv_bfloat16 *history,
                      const __nv_bfloat16 *weight, const float *alpha,
                      const __nv_bfloat16 *beta, const __nv_bfloat16 *ba,
                      const void *dt_bias, const float *a_log, float *output,
                      int key_heads, int value_heads, long long token_stride,
                      long long gate_stride, int round_normalized, int bias_bf16) {
    const int row = threadIdx.x, token = blockIdx.x, key_head = blockIdx.y;
    const int groups = value_heads / key_heads;
    float normalized_q = tau_gdn_prefill::projected_activation<LegacyProducts>(
        input, history, weight, key_head * 128 + row, token, token_stride);
    float normalized_k = tau_gdn_prefill::projected_activation<LegacyProducts>(
        input, history, weight, (key_heads + key_head) * 128 + row, token, token_stride);
    tau_gdn_prefill::normalize_projected_pair(normalized_q, normalized_k, round_normalized);
    normalized_q = __fmul_rn(normalized_q, tau_gdn_prefill::ProjectedQueryScale);
    for (int rank = 0; rank < groups; ++rank) {
        const int head = key_head * groups + rank;
        const long long offset =
            (static_cast<long long>(token) * value_heads + head) * PackedWidth;
        output[offset + row] = normalized_q;
        output[offset + 128 + row] = normalized_k;
        output[offset + 256 + row] = tau_gdn_prefill::projected_activation<LegacyProducts>(
            input, history, weight, (2 * key_heads + head) * 128 + row, token,
            token_stride);
        if (row == 0) {
            if constexpr (PackedWidth == 388) {
                // Panel transport copies full 16-byte sectors, including these words.
                output[offset + 386] = 0.f;
                output[offset + 387] = 0.f;
            }
            if constexpr (ComputeGates) {
                const long long gate = static_cast<long long>(token) * gate_stride;
                const float b = __bfloat162float(ba[gate + head]);
                const float a = __bfloat162float(ba[gate + value_heads + head]);
                const float bias =
                    bias_bf16 ? __bfloat162float(
                                    static_cast<const __nv_bfloat16 *>(dt_bias)[head])
                              : static_cast<const float *>(dt_bias)[head];
                output[offset + 384] = expf(tau_gdn_prefill::log_decay(a, bias, a_log[head]));
                const float value = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-b)));
                output[offset + 385] = __bfloat162float(__float2bfloat16_rn(value));
            } else {
                output[offset + 384] = alpha[token * value_heads + head];
                output[offset + 385] =
                    __bfloat162float(beta[token * value_heads + head]);
            }
        }
    }
}
} // namespace

extern "C" int tau_launch_gdn_prefill_projected(const void *input, const void *history,
                                                const void *weight, const float *alpha,
                                                const void *beta, float *output,
                                                int tokens, int key_heads,
                                                int value_heads, long long token_stride,
                                                int round_normalized, void *stream) {
    if (!input || !history || !weight || !alpha || !beta || !output || !stream ||
        tokens <= 1 || key_heads <= 0 || value_heads <= 0 ||
        value_heads % key_heads != 0 || token_stride <= 0 ||
        (round_normalized != 0 && round_normalized != 1))
        return -1;
    gdn_prepare_projected<false>
        <<<dim3(tokens, key_heads), 128, 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<const __nv_bfloat16 *>(input),
            static_cast<const __nv_bfloat16 *>(history),
            static_cast<const __nv_bfloat16 *>(weight), alpha,
            static_cast<const __nv_bfloat16 *>(beta), nullptr, nullptr, nullptr, output,
            key_heads, value_heads, token_stride, 0, round_normalized, 0);
    return static_cast<int>(cudaPeekAtLastError());
}

namespace {
template<int PackedWidth>
void launch_legacy_projected(const void *input, const void *history,
                             const void *weight, const float *alpha,
                             const void *beta, float *output,
                             int tokens, int key_heads, int value_heads,
                             long long token_stride, int round_normalized,
                             cudaStream_t stream) {
    gdn_prepare_projected<false, true, PackedWidth>
        <<<dim3(tokens, key_heads), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16 *>(input),
            static_cast<const __nv_bfloat16 *>(history),
            static_cast<const __nv_bfloat16 *>(weight), alpha,
            static_cast<const __nv_bfloat16 *>(beta), nullptr, nullptr, nullptr, output,
            key_heads, value_heads, token_stride, 0, round_normalized, 0);
}
} // namespace

// Ordinary BF16 fused preparation takes independently prepared gate tensors.
// The aligned layout feeds the TMA panel recurrence directly.
extern "C" int tau_launch_gdn_prefill_legacy_projected(
    const void *input, const void *history, const void *weight,
    const float *alpha, const void *beta, float *output,
    int tokens, int key_heads, int value_heads, long long token_stride,
    int round_normalized, int aligned, void *stream) {
    if (!input || !history || !weight || !alpha || !beta || !output || !stream ||
        tokens <= 1 || key_heads <= 0 || value_heads <= 0 ||
        value_heads % key_heads != 0 || token_stride <= 0 ||
        (round_normalized != 0 && round_normalized != 1) ||
        (aligned != 0 && aligned != 1))
        return -1;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (aligned) {
        launch_legacy_projected<388>(input, history, weight, alpha, beta, output,
                                    tokens, key_heads, value_heads, token_stride,
                                    round_normalized, cuda_stream);
    } else {
        launch_legacy_projected<386>(input, history, weight, alpha, beta, output,
                                    tokens, key_heads, value_heads, token_stride,
                                    round_normalized, cuda_stream);
    }
    return static_cast<int>(cudaPeekAtLastError());
}

// Reference-precision FP8 prefill can consume the raw packed B/A projection.
// Gate scalars are stored only by row zero, avoiding separate full-tensor gate
// intermediates while preserving each FP32 expression and BF16 beta round.
extern "C" int tau_launch_gdn_prefill_projected_gates(
    const void *input, const void *history, const void *weight, const void *ba,
    const void *dt_bias, const float *a_log, float *output, int tokens, int key_heads,
    int value_heads, long long token_stride, long long gate_stride,
    int round_normalized, int bias_bf16, void *stream) {
    if (!input || !history || !weight || !ba || !dt_bias || !a_log || !output ||
        !stream || tokens <= 1 || key_heads <= 0 || value_heads <= 0 ||
        value_heads % key_heads != 0 || token_stride <= 0 ||
        gate_stride < value_heads * 2LL ||
        (round_normalized != 0 && round_normalized != 1) ||
        (bias_bf16 != 0 && bias_bf16 != 1))
        return -1;
    gdn_prepare_projected<true>
        <<<dim3(tokens, key_heads), 128, 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<const __nv_bfloat16 *>(input),
            static_cast<const __nv_bfloat16 *>(history),
            static_cast<const __nv_bfloat16 *>(weight), nullptr, nullptr,
            static_cast<const __nv_bfloat16 *>(ba), dt_bias, a_log, output, key_heads,
            value_heads, token_stride, gate_stride, round_normalized, bias_bf16);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" int tau_launch_gdn_prefill_prepare(const void *mixed, const float *alpha,
                                              const void *beta, float *output,
                                              int tokens, int key_heads,
                                              int value_heads, long long token_stride,
                                              long long channel_stride,
                                              int round_normalized, void *stream) {
    if (!mixed || !alpha || !beta || !output || !stream || tokens <= 1 ||
        key_heads <= 0 || value_heads <= 0 || value_heads % key_heads != 0 ||
        token_stride < 0 || channel_stride < 0) {
        return -1;
    }
    prepare<<<dim3(tokens, value_heads), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16 *>(mixed), alpha,
        static_cast<const __nv_bfloat16 *>(beta), output, tokens, key_heads,
        value_heads, token_stride, channel_stride, round_normalized);
    return static_cast<int>(cudaGetLastError());
}
