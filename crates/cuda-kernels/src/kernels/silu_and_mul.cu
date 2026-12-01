#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>
#include <limits>

// Fused SwiGLU elementwise stage for a packed gate/up projection. Candle owns
// the input and output allocations and supplies its active CUDA stream.

namespace {

// A conventional elementwise block width gives one-token decode enough blocks
// to cover intermediate dimensions larger than 256 while retaining coalesced
// accesses within each packed half.
constexpr int kThreads = 256;

// Both launch paths widen the same BF16 operands and round once at the store.
__device__ __forceinline__ float silu_product(float gate, float up) {
    return (gate / (1.0f + expf(-gate))) * up;
}

// Promotes a stored input value to FP32 for the sigmoid and multiplication.
template <typename T>
__device__ float to_float(T value);

// F32 input already uses the arithmetic precision needed by this kernel.
template <>
__device__ float to_float<float>(float value) {
    return value;
}

// BF16 input is widened before evaluating SiLU and the gate/up product.
template <>
__device__ float to_float<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

// Converts the FP32 gated value back to the tensor's storage dtype.
template <typename T>
__device__ T from_float(float value);

// F32 output preserves the computed value directly.
template <>
__device__ float from_float<float>(float value) {
    return value;
}

// BF16 output uses round-to-nearest conversion after the FP32 calculation.
template <>
__device__ __nv_bfloat16 from_float<__nv_bfloat16>(float value) {
    return __float2bfloat16_rn(value);
}

// Evaluates one or more output elements per thread. Each input row stores
// `[gate..., up...]`; the output row is half as wide and contains
// `gate * sigmoid(gate) * up`.
template <typename T>
__global__ void silu_and_mul_kernel(
    const T* input,
    T* output,
    int rows,
    int columns) {
    const long long output_count =
        static_cast<long long>(rows) * static_cast<long long>(columns);
    const long long thread_index =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long thread_stride =
        static_cast<long long>(gridDim.x) * blockDim.x;

    // A grid-stride loop also covers unusually large tensors whose output has
    // more elements than a single maximum-width one-dimensional grid.
    for (long long output_index = thread_index; output_index < output_count;
         output_index += thread_stride) {
        const long long row = output_index / columns;
        const int column = static_cast<int>(output_index % columns);
        const long long input_row = row * static_cast<long long>(columns) * 2;
        const float gate = to_float(input[input_row + column]);
        const float up = to_float(input[input_row + columns + column]);
        output[output_index] = from_float<T>(silu_product(gate, up));
    }
}

// Applies the FP32 operation to two BF16 pairs already in registers.
__device__ __forceinline__ uint32_t silu_product_pair(uint32_t gate, uint32_t up) {
    const auto low = silu_product(
        __bfloat162float(__ushort_as_bfloat16(uint16_t(gate))),
        __bfloat162float(__ushort_as_bfloat16(uint16_t(up))));
    const auto high = silu_product(
        __bfloat162float(__ushort_as_bfloat16(uint16_t(gate >> 16))),
        __bfloat162float(__ushort_as_bfloat16(uint16_t(up >> 16))));
    return uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(low)))
        | (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(high))) << 16);
}

// Expands each packed pair to FP32 for arithmetic and packs the BF16 stores.
__device__ __forceinline__ uint4 silu_vector(uint4 gate, uint4 up) {
    return make_uint4(
        silu_product_pair(gate.x, up.x), silu_product_pair(gate.y, up.y),
        silu_product_pair(gate.z, up.z), silu_product_pair(gate.w, up.w));
}

#if CUDART_VERSION >= 13000
__device__ __forceinline__ uint64_t silu_product_four(uint64_t gate, uint64_t up) {
    const uint32_t low = silu_product_pair(uint32_t(gate), uint32_t(up));
    const uint32_t high = silu_product_pair(uint32_t(gate >> 32), uint32_t(up >> 32));
    return uint64_t(low) | (uint64_t(high) << 32);
}

// The CUDA vector type allows a single 32-byte load or store on Blackwell.
__device__ __forceinline__ ulonglong4_32a silu_vector(
    ulonglong4_32a gate, ulonglong4_32a up) {
    return {silu_product_four(gate.x, up.x), silu_product_four(gate.y, up.y),
        silu_product_four(gate.z, up.z), silu_product_four(gate.w, up.w)};
}
#endif

// A dense prefill thread consumes one vector from each half of a packed row.
// Blocks cover consecutive output vectors and may cross row boundaries.
template <typename Vector>
__global__ void silu_and_mul_bf16_prefill(
    const Vector* input, Vector* output, uint32_t vectors_per_row, uint32_t count) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    const uint32_t row = index / vectors_per_row;
    const auto* gate = input + (uint64_t(index) + uint64_t(row) * vectors_per_row);
    output[index] = silu_vector(*gate, gate[vectors_per_row]);
}

// Validates all packed gate, up and output row starts for this vector type.
// A zero count lets the caller try a narrower path for the same view.
template <typename Vector>
uint32_t prefill_vector_count(const void* input, void* output, int rows, int columns) {
    constexpr int elements = sizeof(Vector) / sizeof(__nv_bfloat16);
    if (columns % elements != 0
        || ((uintptr_t(input) | uintptr_t(output)) & (alignof(Vector) - 1)) != 0) {
        return 0;
    }
    const uint64_t count = uint64_t(rows) * (columns / elements);
    return count <= std::numeric_limits<uint32_t>::max() ? uint32_t(count) : 0;
}

template <typename Vector>
int launch_prefill_vectors(const void* input, void* output, int columns,
    uint32_t count, cudaStream_t stream) {
    constexpr int elements = sizeof(Vector) / sizeof(__nv_bfloat16);
    const uint32_t blocks = uint32_t((uint64_t(count) + kThreads - 1) / kThreads);
    silu_and_mul_bf16_prefill<<<blocks, kThreads, 0, stream>>>(
        static_cast<const Vector*>(input), static_cast<Vector*>(output),
        columns / elements, count);
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

// Validates the language-neutral ABI and enqueues the typed elementwise kernel.
// Dtype 0 is F32 and dtype 1 is BF16, matching Rust's `SiluAndMulDType`.
// Execution remains asynchronous on the caller-provided stream.
extern "C" int tau_launch_silu_and_mul(
    const void* input,
    void* output,
    int rows,
    int columns,
    int dtype,
    void* stream) {
    // Tensor pointers and logical dimensions must describe a non-empty packed
    // gate/up tensor. A null stream remains CUDA's valid default stream.
    if (input == nullptr || output == nullptr || rows <= 0 || columns <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const long long output_count =
        static_cast<long long>(rows) * static_cast<long long>(columns);
    const long long required_blocks =
        (output_count + kThreads - 1) / kThreads;
    // CUDA one-dimensional grids use a signed-31-bit practical limit on the
    // supported NVIDIA targets. Capping the grid still lets the grid-stride
    // loop process every output element.
    const int blocks = static_cast<int>(
        required_blocks > INT_MAX ? INT_MAX : required_blocks);
    const dim3 grid(blocks);
    const dim3 block(kThreads);
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    // Cast opaque ABI pointers only after the dtype tag selects their concrete
    // representation.
    switch (dtype) {
        case 0:
            silu_and_mul_kernel<<<grid, block, 0, cuda_stream>>>(
                static_cast<const float*>(input),
                static_cast<float*>(output),
                rows,
                columns);
            break;
        case 1:
            silu_and_mul_kernel<<<grid, block, 0, cuda_stream>>>(
                static_cast<const __nv_bfloat16*>(input),
                static_cast<__nv_bfloat16*>(output),
                rows,
                columns);
            break;
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }

    // Surface configuration and enqueue failures without synchronizing.
    return static_cast<int>(cudaGetLastError());
}

// Dense BF16 prefill opts in after resolving its device profile. Reuse the
// general BF16 launch for decode and views that cannot use aligned vectors.
extern "C" int tau_launch_silu_and_mul_bf16_prefill(
    const void* input, void* output, int rows, int columns, int vector_width,
    void* stream) {
    if (!input || !output || columns <= 0 || rows < 2) {
        return tau_launch_silu_and_mul(input, output, rows, columns, 1, stream);
    }
    const auto queue = static_cast<cudaStream_t>(stream);
#if CUDART_VERSION >= 13000
    if (vector_width == 16) {
        const auto count =
            prefill_vector_count<ulonglong4_32a>(input, output, rows, columns);
        if (count != 0) {
            return launch_prefill_vectors<ulonglong4_32a>(
                input, output, columns, count, queue);
        }
    }
#endif
    const auto count = prefill_vector_count<uint4>(input, output, rows, columns);
    if (count != 0) {
        return launch_prefill_vectors<uint4>(input, output, columns, count, queue);
    }
    return tau_launch_silu_and_mul(input, output, rows, columns, 1, stream);
}
