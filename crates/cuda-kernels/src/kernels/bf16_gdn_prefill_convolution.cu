// Four-tap depthwise convolution. Inputs/history are read-only. The chosen
// arithmetic policy sets the product and activation rounding boundaries.
// Each Q/K/V feature is filtered independently across the current token and its
// three predecessors, providing local context before GDN's recurrent update.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <climits>
#include "gdn_prefill_convolution.cuh"

namespace {
constexpr int kThreads = 256;

// Values match Bf16GdnConvolution in the Rust launch wrapper.
enum class Convolution { Filtered, ReferenceSilu, Silu };

template <Convolution Mode, bool TokenMajor>
__global__ void bf16_gdn_prefill_convolution(
    const __nv_bfloat16 *input, const __nv_bfloat16 *history,
    const __nv_bfloat16 *weight, __nv_bfloat16 *output, int channels, int tokens,
    long long input_channel_stride, long long input_token_stride,
    long long history_channel_stride, long long history_token_stride) {
    // One thread writes one [channel, token] result. Every window reads raw
    // projected values, so outputs can run in parallel without depending on
    // other threads' filtered results or modifying shared history.
    const long long index =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(channels) * tokens)
        return;
    // FP8 projections and their Q/K consumer use token-major storage. Adjacent
    // threads then access adjacent channels on both sides of this filter.
    // Legacy BF16 can use either layout with the same arithmetic.
    const int channel =
        static_cast<int>(TokenMajor ? index % channels : index / tokens);
    const int token = static_cast<int>(TokenMajor ? index / channels : index % tokens);
    if constexpr (Mode == Convolution::ReferenceSilu) {
        output[index] = __float2bfloat16_rn(tau_gdn_prefill::convolve(
            input, history, weight, channel, token, input_channel_stride,
            input_token_stride, history_channel_stride, history_token_stride));
    } else {
        const float sum = tau_gdn_prefill::convolve_fp32_products(
            input, history, weight, channel, token, input_channel_stride,
            input_token_stride, history_channel_stride, history_token_stride);
        if constexpr (Mode == Convolution::Silu)
            output[index] = tau_gdn_prefill::silu_bf16(sum);
        else
            output[index] = __float2bfloat16_rn(sum);
    }
}
} // namespace

extern "C" int tau_launch_bf16_gdn_prefill_convolution(
    const void *input, const void *history, const void *weight, void *output,
    int channels, int tokens, long long input_channel_stride,
    long long input_token_stride, long long history_channel_stride,
    long long history_token_stride, void *stream, int mode,
    int token_major) {
    const long long count = static_cast<long long>(channels) * tokens;
    const auto convolution = static_cast<Convolution>(mode);
    if (!input || !history || !weight || !output || channels <= 0 || tokens <= 0 ||
        (tokens == 1 && convolution != Convolution::ReferenceSilu) || count > INT_MAX ||
        input_channel_stride < 0 || input_token_stride < 0 ||
        history_channel_stride < 0 || history_token_stride < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
#define LAUNCH(MODE, TOKEN_MAJOR)                                                      \
    bf16_gdn_prefill_convolution<Convolution::MODE, TOKEN_MAJOR>                       \
        <<<static_cast<unsigned>((count + kThreads - 1) / kThreads), kThreads, 0,      \
           reinterpret_cast<cudaStream_t>(stream)>>>(                                  \
            static_cast<const __nv_bfloat16 *>(input),                                 \
            static_cast<const __nv_bfloat16 *>(history),                               \
            static_cast<const __nv_bfloat16 *>(weight),                                \
            static_cast<__nv_bfloat16 *>(output), channels, tokens,                    \
            input_channel_stride, input_token_stride, history_channel_stride,          \
            history_token_stride)
#define DISPATCH(MODE)                                                                \
    case Convolution::MODE:                                                           \
        if (token_major) { LAUNCH(MODE, true); }                                       \
        else { LAUNCH(MODE, false); }                                                  \
        break;
    switch (convolution) {
        DISPATCH(Filtered)
        DISPATCH(ReferenceSilu)
        DISPATCH(Silu)
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
#undef DISPATCH
#undef LAUNCH
    return static_cast<int>(cudaGetLastError());
}
