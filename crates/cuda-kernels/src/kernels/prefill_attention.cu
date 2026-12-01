// BF16-storage attention preparation and score processing for CUDA prefill.
// Normalization and GEMM stay with their existing owners. These kernels remove
// layout/cast intermediates while preserving explicit FP32 arithmetic and the
// established BF16 storage boundaries before the next activation quantizer.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <climits>
#include "fp32_precision.cuh"
#include "attention_pages.cuh"

namespace tau_prefill_attention {
using B = __nv_bfloat16;

// Match the original FP32 multiplication and FMA order before rounding to BF16.
__device__ __forceinline__ B rotate_component(B left, B right, float cosine,
    float sine, bool first_half) {
    const float a = __bfloat162float(left), b = __bfloat162float(right);
    return __float2bfloat16_rn(first_half
        ? __fmaf_rn(a, cosine, -__fmul_rn(b, sine))
        : __fmaf_rn(a, sine, __fmul_rn(b, cosine)));
}

// The BF16 coefficient path also rounds the second product before the FMA.
__device__ __forceinline__ B rotate_component(B a, B b, B cosine, B sine,
    bool first_half) {
    return first_half ? __hfma(a, cosine, __hneg(__hmul_rn(b, sine)))
                      : __hfma(a, sine, __hmul_rn(b, cosine));
}

// Each thread writes one packed head/token/feature coordinate. Input norm rows
// may still be token-major; direct strided reads avoid materialize/cast/concat.
// Preserve the ordinary FP32 rotation's product/FMA association on each half:
// fma(a,c,-round(b*s)) and fma(a,s,round(b*c)). Reassociating either expression
// changes rare BF16 midpoint ties and thus retained cache/activation bits.
__global__ void rotary(const B* input, const float* cosine, const float* sine,
    B* output, int rows, int heads, int dim, int rotated, int head_stride,
    int token_stride) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * heads * dim) return;
    const int d = i % dim;
    const int token = (i / dim) % rows;
    const int head = i / (dim * rows);
    const size_t base = (size_t)head * head_stride + (size_t)token * token_stride;
    if (d >= rotated) {
        output[i] = input[base + d];
        return;
    }
    const int half = rotated / 2, j = d % half;
    const size_t coefficient = (size_t)token * half + j;
    output[i] = rotate_component(input[base + j], input[base + j + half],
        cosine[coefficient], sine[coefficient], d < half);
}

// Consume strided BF16 normalized rows and publish either packed Q or the
// current cache slots for K. Each coefficient type keeps its arithmetic and
// the non-rotary suffix is copied as stored.
template<typename Coefficient>
__global__ void rotary_bf16_layout(const B* input, const Coefficient* cosine,
    const Coefficient* sine,
    B* output, int rows, int heads, int dim, int rotated, int head_stride,
    int token_stride, int output_head_stride, int output_token_stride,
    int output_feature_stride) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * heads * dim) return;
    const int d = i % dim;
    const int token = (i / dim) % rows;
    const int head = i / (dim * rows);
    const size_t base = (size_t)head * head_stride + (size_t)token * token_stride;
    const size_t target = (size_t)head * output_head_stride
        + (size_t)token * output_token_stride + (size_t)d * output_feature_stride;
    if (d >= rotated) {
        output[target] = input[base + d];
        return;
    }
    const int half = rotated / 2, j = d % half;
    const size_t coefficient = (size_t)token * half + j;
    output[target] = rotate_component(input[base + j], input[base + j + half],
        cosine[coefficient], sine[coefficient], d < half);
}

// Copy incoming V from the token-major projection directly to its retained
// head-major cache slots. Older tokens and unused capacity remain untouched.
__global__ void append_prefill_value(const B* input, B* output,
    int rows, int heads, int dim, int output_head_stride) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * heads * dim) return;
    const int d = i % dim;
    const int token = (i / dim) % rows;
    const int head = i / (dim * rows);
    output[(size_t)head * output_head_stride + (size_t)token * dim + d] =
        input[((size_t)token * heads + head) * dim + d];
}

// Consume head-major PV output and the gate half of token-major packed Q/gate.
// The projection receives token-major rows directly, without either layout copy.
// Preserve the model's selected gate arithmetic, including the intermediate
// BF16 sigmoid rounding in ordinary BF16 mode.
template<bool Fp32Gate, bool TokenMajor>
__global__ void gate(const B* context, const B* packed, B* output,
    int rows, int heads, int dim) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * heads * dim) return;
    const int d = i % dim, head = (i / dim) % heads, token = i / (dim * heads);
    const B x = context[TokenMajor ? i : ((size_t)head * rows + token) * dim + d];
    const B g = packed[((size_t)token * heads + head) * 2 * dim + dim + d];
    if constexpr (Fp32Gate) {
        output[i] = __float2bfloat16_rn(__fmul_rn(
            __bfloat162float(x), tau_precision::sigmoid(__bfloat162float(g))));
    } else {
        const B one = __float2bfloat16_rn(1.f);
        output[i] = x * (one / (one + hexp(-g)));
    }
}

template<bool Fp32Gate>
void launch_gate(const B* context, const B* packed, B* output, int rows, int heads,
    int dim, bool token_major, cudaStream_t stream) {
    const int blocks = ((size_t)rows * heads * dim + 255) / 256;
    if (token_major) {
        gate<Fp32Gate, true><<<blocks, 256, 0, stream>>>(context, packed, output, rows, heads, dim);
    } else {
        gate<Fp32Gate, false><<<blocks, 256, 0, stream>>>(context, packed, output, rows, heads, dim);
    }
}
} // namespace tau_prefill_attention

// Rust validates complete tensor views and coefficient tables before enqueue.
// All addresses refer to the owning stream and remain valid through graph use.
extern "C" int tau_launch_prefill_rotary(const void* input, const float* cosine,
    const float* sine, void* output, int rows, int heads, int dim, int rotated,
    int head_stride, int token_stride, void* stream) {
    if (!input || !cosine || !sine || !output || rows <= 0 || heads <= 0 ||
        dim <= 0 || rotated <= 0 || rotated > dim || rotated % 2 ||
        head_stride <= 0 || token_stride <= 0 ||
        (size_t)rows * heads * dim > INT_MAX) return (int)cudaErrorInvalidValue;
    tau_prefill_attention::rotary<<<((size_t)rows * heads * dim + 255) / 256, 256, 0,
        (cudaStream_t)stream>>>((const tau_prefill_attention::B*)input, cosine,
            sine, (tau_prefill_attention::B*)output, rows, heads, dim, rotated,
            head_stride, token_stride);
    return (int)cudaGetLastError();
}

// The Rust registrar checks the live view and its physical destination strides.
extern "C" int tau_launch_prefill_rotary_bf16_layout(const void* input,
    const void* cosine, const void* sine, void* output, int rows, int heads,
    int dim, int rotated, int head_stride, int token_stride, int output_head_stride,
    int output_token_stride, int output_feature_stride, int fp32_coefficients,
    void* stream) {
    if (!input || !cosine || !sine || !output || rows <= 0 || heads <= 0 ||
        dim <= 0 || rotated <= 0 || rotated > dim || rotated % 2 ||
        head_stride <= 0 || token_stride <= 0 || output_head_stride <= 0 ||
        output_token_stride <= 0 || output_feature_stride <= 0 ||
        (fp32_coefficients != 0 && fp32_coefficients != 1) ||
        (size_t)rows * heads * dim > INT_MAX) return (int)cudaErrorInvalidValue;
    using B = tau_prefill_attention::B;
    const int blocks = ((size_t)rows * heads * dim + 255) / 256;
    if (fp32_coefficients) {
        tau_prefill_attention::rotary_bf16_layout<float>
            <<<blocks, 256, 0, (cudaStream_t)stream>>>(
                (const B*)input, (const float*)cosine, (const float*)sine,
                (B*)output, rows, heads, dim, rotated, head_stride, token_stride,
                output_head_stride, output_token_stride, output_feature_stride);
    } else {
        tau_prefill_attention::rotary_bf16_layout<B>
            <<<blocks, 256, 0, (cudaStream_t)stream>>>(
                (const B*)input, (const B*)cosine, (const B*)sine, (B*)output,
                rows, heads, dim, rotated, head_stride, token_stride,
                output_head_stride, output_token_stride, output_feature_stride);
    }
    return (int)cudaGetLastError();
}

// The output pointer starts at this append's first token in the retained V.
extern "C" int tau_launch_append_prefill_value(const void* input, void* output,
    int rows, int heads, int dim, int output_head_stride, void* stream) {
    if (!input || !output || rows <= 0 || heads <= 0 || dim <= 0 ||
        output_head_stride <= 0 ||
        (size_t)rows * heads * dim > INT_MAX) return (int)cudaErrorInvalidValue;
    using B = tau_prefill_attention::B;
    tau_prefill_attention::append_prefill_value
        <<<((size_t)rows * heads * dim + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
            (const B*)input, (B*)output, rows, heads, dim, output_head_stride);
    return (int)cudaGetLastError();
}

// The only output is a disjoint packed BF16 projection-input slot.
extern "C" int tau_launch_prefill_attention_gate(const void* context,
    const void* packed, void* output, int rows, int heads, int dim, int fp32_gate,
    int token_major, void* stream) {
    if (!context || !packed || !output || rows <= 0 || heads <= 0 || dim <= 0 ||
        (fp32_gate != 0 && fp32_gate != 1) ||
        (token_major != 0 && token_major != 1) ||
        (size_t)rows * heads * dim > INT_MAX) return (int)cudaErrorInvalidValue;
    using B = tau_prefill_attention::B;
    if (fp32_gate) {
        tau_prefill_attention::launch_gate<true>((const B*)context, (const B*)packed,
            (B*)output, rows, heads, dim, token_major != 0, (cudaStream_t)stream);
    } else {
        tau_prefill_attention::launch_gate<false>((const B*)context, (const B*)packed,
            (B*)output, rows, heads, dim, token_major != 0, (cudaStream_t)stream);
    }
    return (int)cudaGetLastError();
}

namespace tau_prefill_attention {
// Explicit BF16 scale/add rounds precede the FP32 softmax. The mask is shared
// by heads, but each query row keeps its absolute-prefix causal boundary.
__device__ __forceinline__ float masked_score(const B* scores, const B* mask,
    size_t index, size_t mask_index, B scale) {
    const B scaled = __hadd_rn(__hmul_rn(scores[index], scale),
        __float2bfloat16_rn(0.f));
    return __bfloat162float(__hadd_rn(scaled, mask[mask_index]));
}

// One warp owns one complete softmax row, with the same lane-strided maximum,
// exponential sum and XOR tree as ordinary prefill. Recomputing exponentials in
// the final pass avoids global FP32 score/exponential/normalized-output buffers.
// Probability normalization still covers the entire live prefix before BF16
// rounding; independently normalizing KV tiles would change that contract.
__global__ void probabilities(const B* scores, const B* mask, B* output,
    int query_rows, int heads, int columns, B scale) {
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= query_rows * heads) return;
    const size_t start = (size_t)row * columns;
    const size_t mask_start = (size_t)(row % query_rows) * columns;
    float maximum = -INFINITY;
    for (int col = lane; col < columns; col += 32)
        maximum = fmaxf(maximum, masked_score(scores, mask,
            start + col, mask_start + col, scale));
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta));
    float sum = 0.f;
    for (int col = lane; col < columns; col += 32) {
        const float value = masked_score(scores, mask,
            start + col, mask_start + col, scale);
        sum += expf(value - maximum);
    }
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        sum += __shfl_xor_sync(0xffffffff, sum, delta);
    const float inverse = 1. / sum;
    for (int col = lane; col < columns; col += 32) {
        const float value = masked_score(scores, mask,
            start + col, mask_start + col, scale);
        output[start + col] = __float2bfloat16_rn(expf(value - maximum) * inverse);
    }
}
} // namespace tau_prefill_attention

// All dimensions and BF16 storage extents are checked before native dispatch.
// Each lane owns its final output positions, so output may be the score buffer.
extern "C" int tau_launch_prefill_attention_probabilities(const void* scores,
    const void* mask, void* output, int rows, int heads, int columns,
    unsigned short scale, void* stream) {
    if (!scores || !mask || !output || rows <= 0 || heads <= 0 || columns <= 0 ||
        (size_t)rows * heads * columns > INT_MAX)
        return (int)cudaErrorInvalidValue;
    tau_prefill_attention::probabilities<<<((size_t)rows * heads + 3) / 4,
        128, 0, (cudaStream_t)stream>>>((const tau_prefill_attention::B*)scores,
            (const tau_prefill_attention::B*)mask,
            (tau_prefill_attention::B*)output, rows, heads, columns,
            __ushort_as_bfloat16(scale));
    return (int)cudaGetLastError();
}

namespace {

// Copies each live D256 KV row from identity-mapped HND pages into the
// original head-major decode buffers. One thread moves eight BF16 values
// of each operand. The caller keeps both cache allocations through replay.
__global__ void paged_prefill_to_linear_kv(const uint4* paged_key,
    const uint4* paged_value, uint4* linear_key, uint4* linear_value,
    int live, int capacity, int heads) {
    constexpr int row_vectors = 256 / (sizeof(uint4) / sizeof(__nv_bfloat16));
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= heads * live * row_vectors) return;
    const int row = index / row_vectors;
    const int token = row % live;
    const int head = row / live;
    const int vector = index % row_vectors;
    const size_t source = tau_attention_pages::index(token, head, heads, row_vectors) + vector;
    const size_t target = (static_cast<size_t>(head) * capacity + token) * row_vectors + vector;
    linear_key[target] = paged_key[source];
    linear_value[target] = paged_value[source];
}

}  // namespace

extern "C" int tau_launch_paged_prefill_to_linear_kv(const void* paged_key,
    const void* paged_value, void* linear_key, void* linear_value,
    int live, int capacity, int heads, void* stream) {
    if (!paged_key || !paged_value || !linear_key || !linear_value ||
        (heads != 2 && heads != 4) || live <= 0 ||
        live > (INT_MAX - 255) / (heads * 32) || capacity < live) return cudaErrorInvalidValue;
    const int vectors = heads * live * 32;
    paged_prefill_to_linear_kv<<<(vectors + 255) / 256, 256, 0,
        static_cast<cudaStream_t>(stream)>>>(static_cast<const uint4*>(paged_key),
        static_cast<const uint4*>(paged_value), static_cast<uint4*>(linear_key),
        static_cast<uint4*>(linear_value), live, capacity, heads);
    return cudaGetLastError();
}
