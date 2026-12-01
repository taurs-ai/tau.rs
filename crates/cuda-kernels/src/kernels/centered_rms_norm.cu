#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <climits>
#include "attention_pages.cuh"

// Centered RMSNorm kernels for the hybrid Candle/native boundary. The caller owns all
// device allocations and supplies Candle's active stream; this file does not
// implement a separate tensor runtime.

namespace {

// Keep complete warps even for narrow rows: lanes without input contribute zero
// and still participate in every shuffle. Wider rows use strided accumulation.
constexpr int kThreads = 256;
constexpr int kWarpSize = 32;
constexpr int kWarps = kThreads / kWarpSize;
static_assert(kThreads % kWarpSize == 0 && kWarps <= kWarpSize);

// All 32 lanes must call this together; lane zero receives the complete sum.
__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

// Promotes an input or weight value to FP32 so both supported storage dtypes use
// the same accumulation precision.
template <typename T>
__device__ float to_float(T value);

// F32 storage already has the precision used by the reduction.
template <>
__device__ float to_float<float>(float value) {
    return value;
}

// BF16 values are widened before multiplication and summation.
template <>
__device__ float to_float<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

// Converts the normalized FP32 result back to the tensor's storage dtype.
template <typename T>
__device__ T from_float(float value);

// Preserve the normalized value directly for F32 output tensors.
template <>
__device__ float from_float<float>(float value) {
    return value;
}

// Round the normalized value to the nearest representable BF16 value.
template <>
__device__ __nv_bfloat16 from_float<__nv_bfloat16>(float value) {
    return __float2bfloat16_rn(value);
}

// Normalizes one row per block. Every thread accumulates a strided subset of the
// row in FP32, the block reduces those partial sums, and all threads then write
// their strided output elements. `weight` is centered, so its effective scale is
// `1 + weight[column]` rather than `weight[column]`.
template <typename T>
__global__ void centered_rms_norm_kernel(
    const T* input,
    const T* weight,
    T* output,
    int columns,
    float epsilon) {
    // The launcher creates exactly one block for each logical input row.
    const int row = blockIdx.x;
    const int row_offset = row * columns;

    // Accumulate this thread's portion of the sum of squares. The strided loop
    // supports arbitrary positive hidden widths with the fixed-size block.
    float square_sum = 0.0f;
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        const float value = to_float(input[row_offset + column]);
        square_sum += value * value;
    }

    // Reduce within each warp in registers, then publish one sum per warp.
    // All lanes participate, including those beyond the end of a short row.
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    __shared__ float warp_sums[kWarps];
    __shared__ float row_sum;
    square_sum = warp_sum(square_sum);
    if (lane == 0) {
        warp_sums[warp] = square_sum;
    }
    __syncthreads();

    // The first warp combines the eight warp sums. Its unused lanes contribute
    // zero, so the same full-warp shuffle mask remains valid. A separate result
    // slot avoids overwriting the warp sums while they are being read.
    if (warp == 0) {
        const float total = warp_sum(lane < kWarps ? warp_sums[lane] : 0.0f);
        if (lane == 0) {
            row_sum = total;
        }
    }
    __syncthreads();

    // The shared result is visible to every thread after the final barrier.
    const float inverse_rms = rsqrtf(row_sum / columns + epsilon);

    // Apply normalization and the centered learned scale, then convert back to
    // the original storage dtype.
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        const float value = to_float(input[row_offset + column]);
        const float scale = 1.0f + to_float(weight[column]);
        output[row_offset + column] = from_float<T>(value * inverse_rms * scale);
    }
}

// Compile fixed-width memory operations, then select among them at launch.
// The preferred width is a policy ceiling; actual pointers may require less.
template <typename T, int VectorBytes>
struct alignas(VectorBytes) NormVector {
    T values[VectorBytes / sizeof(T)];
};

// Specialized widths bound the register array and let nvcc unroll its accesses.
// Input values survive the reduction in registers, avoiding a second global read.
template <typename T, int Columns, int Threads, int VectorBytes>
__global__ void vectorized_centered_rms_norm_kernel(
    const T* input, const T* weight, T* output, float epsilon) {
    constexpr int kElements = VectorBytes / sizeof(T);
    constexpr int kVectors = Columns / kElements;
    constexpr int kIterations = (kVectors + Threads - 1) / Threads;
    constexpr int kBlockWarps = Threads / kWarpSize;
    static_assert(Columns % kElements == 0 && Threads % kWarpSize == 0);
    static_assert(VectorBytes == 4 || VectorBytes == 8 || VectorBytes == 16);
    static_assert(sizeof(NormVector<T, VectorBytes>) == VectorBytes);
    const size_t row_offset = size_t(blockIdx.x) * kVectors;
    const auto* row =
        reinterpret_cast<const NormVector<T, VectorBytes>*>(input) + row_offset;
    const auto* scales = reinterpret_cast<const NormVector<T, VectorBytes>*>(weight);
    auto* result =
        reinterpret_cast<NormVector<T, VectorBytes>*>(output) + row_offset;
    float values[kIterations][kElements];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kIterations; ++i) {
        const int vector = threadIdx.x + i * Threads;
        if (vector < kVectors) {
            const NormVector<T, VectorBytes> loaded = row[vector];
#pragma unroll
            for (int element = 0; element < kElements; ++element) {
                const float value = to_float(loaded.values[element]);
                values[i][element] = value;
                sum += value * value;
            }
        }
    }

    // Every launched lane participates, including lanes with no vector to load.
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    sum = warp_sum(sum);
    if constexpr (Threads == kWarpSize) {
        sum = __shfl_sync(0xffffffffu, sum, 0);
    } else {
        __shared__ float partial[kBlockWarps];
        __shared__ float total;
        if (lane == 0) partial[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            const float reduced = warp_sum(lane < kBlockWarps ? partial[lane] : 0.0f);
            if (lane == 0) total = reduced;
        }
        __syncthreads();
        sum = total;
    }
    const float inverse_rms = rsqrtf(sum / Columns + epsilon);
#pragma unroll
    for (int i = 0; i < kIterations; ++i) {
        const int vector = threadIdx.x + i * Threads;
        if (vector < kVectors) {
            const NormVector<T, VectorBytes> scale = scales[vector];
            NormVector<T, VectorBytes> normalized;
#pragma unroll
            for (int element = 0; element < kElements; ++element) {
                normalized.values[element] = from_float<T>(
                    values[i][element] * inverse_rms *
                    (1.0f + to_float(scale.values[element])));
            }
            result[vector] = normalized;
        }
    }
}

template <typename T, int Threads, int VectorBytes>
bool launch_vectorized_width(
    const T* input, const T* weight, T* output, int rows, int columns,
    float epsilon, cudaStream_t stream) {
    switch (columns) {
        case 256:
            vectorized_centered_rms_norm_kernel<T, 256, Threads, VectorBytes>
                <<<rows, Threads, 0, stream>>>(input, weight, output, epsilon);
            return true;
        case 2560:
            vectorized_centered_rms_norm_kernel<T, 2560, Threads, VectorBytes>
                <<<rows, Threads, 0, stream>>>(input, weight, output, epsilon);
            return true;
        case 5120:
            vectorized_centered_rms_norm_kernel<T, 5120, Threads, VectorBytes>
                <<<rows, Threads, 0, stream>>>(input, weight, output, epsilon);
            return true;
        default:
            return false;
    }
}

// Thread layout remains the measured narrow/wide policy, independent of the
// memory vector width. The benchmark can still compare alternate layouts.
template <typename T, int VectorBytes>
bool launch_vectorized_threads(
    const T* input, const T* weight, T* output, int rows, int columns,
    float epsilon, cudaStream_t stream, int threads) {
    switch (threads) {
        case 32:
            return launch_vectorized_width<T, 32, VectorBytes>(
                input, weight, output, rows, columns, epsilon, stream);
        case 64:
            return launch_vectorized_width<T, 64, VectorBytes>(
                input, weight, output, rows, columns, epsilon, stream);
        case 128:
            return launch_vectorized_width<T, 128, VectorBytes>(
                input, weight, output, rows, columns, epsilon, stream);
        case 256:
            return launch_vectorized_width<T, 256, VectorBytes>(
                input, weight, output, rows, columns, epsilon, stream);
        default:
            return false;
    }
}

// Automatic mode chooses the access width from the live storage layout.
int aligned_width(std::uintptr_t alignment) {
    return alignment % 16 == 0 ? 16 : alignment % 8 == 0 ? 8 : alignment % 4 == 0 ? 4 : 0;
}

// The configured access width is a launch contract for the contiguous views.
template <typename T>
bool launch_vectorized(
    const T* input, const T* weight, T* output, int rows, int columns,
    float epsilon, cudaStream_t stream, int threads, int preferred_bytes = 16) {
    const auto alignment = reinterpret_cast<std::uintptr_t>(input) |
                           reinterpret_cast<std::uintptr_t>(weight) |
                           reinterpret_cast<std::uintptr_t>(output) |
                           (size_t(columns) * sizeof(T));
    if (preferred_bytes == 16 && alignment % 16 == 0) {
        return launch_vectorized_threads<T, 16>(
            input, weight, output, rows, columns, epsilon, stream, threads);
    }
    if (preferred_bytes == 8 && alignment % 8 == 0) {
        return launch_vectorized_threads<T, 8>(
            input, weight, output, rows, columns, epsilon, stream, threads);
    }
    if (preferred_bytes == 4 && alignment % 4 == 0) {
        return launch_vectorized_threads<T, 4>(
            input, weight, output, rows, columns, epsilon, stream, threads);
    }
    return false;
}

// Match Candle's storage-dtype addition before normalization. In particular,
// BF16 addition rounds here, not after an FP32 sum has already been normalized.
__device__ __forceinline__ float residual_add(float a, float b) {
    return __fadd_rn(a, b);
}
__device__ __forceinline__ __nv_bfloat16 residual_add(__nv_bfloat16 a, __nv_bfloat16 b) {
    return __hadd(a, b);
}

// A BF16 branch is widened before it is added to a retained FP32 residual.
__device__ __forceinline__ float residual_add(float a, __nv_bfloat16 b) {
    return __fadd_rn(a, to_float(b));
}

// Generic fused path for irregular widths and naturally aligned scalar slices.
// Norm-only callers read the existing residual without allocating a second copy.
// The block barrier publishes the stored sum when the kernel also writes it.
template <typename Residual, typename T, bool AddBranch>
__global__ void scalar_fused_residual_rms_norm_kernel(
    const Residual* input, const T* branch, const T* weight, Residual* residual_output,
    T* output, int columns, float epsilon) {
    const size_t row_offset = size_t(blockIdx.x) * columns;
    float sum = 0.0f;
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        const size_t index = row_offset + column;
        Residual combined = input[index];
        if constexpr (AddBranch) {
            combined = residual_add(combined, branch[index]);
            residual_output[index] = combined;
        }
        const float value = to_float(combined);
        sum += value * value;
    }
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    __shared__ float partial[kWarps];
    __shared__ float total;
    sum = warp_sum(sum);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const float reduced = warp_sum(lane < kWarps ? partial[lane] : 0.0f);
        if (lane == 0) total = reduced;
    }
    __syncthreads();
    const float inverse_rms = rsqrtf(total / columns + epsilon);
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        const Residual* values = AddBranch ? residual_output : input;
        const float value = to_float(values[row_offset + column]);
        output[row_offset + column] = from_float<T>(
            value * inverse_rms * (1.0f + to_float(weight[column])));
    }
}

// One vector contains the same coordinates in both storage types. The wider
// residual access establishes the vector width, and the stored value remains
// in registers across normalization. The BF16 normalized output is independent
// of the residual's storage width.
template <typename Residual, typename T, bool AddBranch, int Columns, int Threads, int VectorBytes>
__global__ void fused_residual_rms_norm_kernel(
    const Residual* input, const T* branch, const T* weight,
    Residual* residual_output, T* output, float epsilon) {
    constexpr int kElements = VectorBytes / sizeof(Residual);
    constexpr int kVectors = Columns / kElements;
    constexpr int kIterations = (kVectors + Threads - 1) / Threads;
    constexpr int kBlockWarps = Threads / kWarpSize;
    static_assert(Columns % kElements == 0 && Threads % kWarpSize == 0);
    static_assert(VectorBytes == 4 || VectorBytes == 8 || VectorBytes == 16);
    using ResidualVector = NormVector<Residual, VectorBytes>;
    using ActivationVector = NormVector<T, kElements * sizeof(T)>;
    static_assert(sizeof(ResidualVector) == VectorBytes);
    static_assert(sizeof(ActivationVector) == kElements * sizeof(T));
    const size_t row_offset = size_t(blockIdx.x) * kVectors;
    const auto* row = reinterpret_cast<const ResidualVector*>(input) + row_offset;
    const auto* branches = reinterpret_cast<const ActivationVector*>(branch);
    auto* residuals = reinterpret_cast<ResidualVector*>(residual_output);
    const auto* scales = reinterpret_cast<const ActivationVector*>(weight);
    auto* result = reinterpret_cast<ActivationVector*>(output) + row_offset;
    float values[kIterations][kElements];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kIterations; ++i) {
        const int vector = threadIdx.x + i * Threads;
        if (vector < kVectors) {
            ResidualVector combined = row[vector];
            if constexpr (AddBranch) {
                const ActivationVector added = branches[row_offset + vector];
#pragma unroll
                for (int element = 0; element < kElements; ++element) {
                    combined.values[element] =
                        residual_add(combined.values[element], added.values[element]);
                }
                residuals[row_offset + vector] = combined;
            }
#pragma unroll
            for (int element = 0; element < kElements; ++element) {
                const float value = to_float(combined.values[element]);
                values[i][element] = value;
                sum += value * value;
            }
        }
    }

    // Every launched lane participates, including lanes with no vector to load.
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    sum = warp_sum(sum);
    if constexpr (Threads == kWarpSize) {
        sum = __shfl_sync(0xffffffffu, sum, 0);
    } else {
        __shared__ float partial[kBlockWarps];
        __shared__ float total;
        if (lane == 0) partial[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            const float reduced = warp_sum(lane < kBlockWarps ? partial[lane] : 0.0f);
            if (lane == 0) total = reduced;
        }
        __syncthreads();
        sum = total;
    }
    const float inverse_rms = rsqrtf(sum / Columns + epsilon);
#pragma unroll
    for (int i = 0; i < kIterations; ++i) {
        const int vector = threadIdx.x + i * Threads;
        if (vector < kVectors) {
            const ActivationVector scale = scales[vector];
            ActivationVector normalized;
#pragma unroll
            for (int element = 0; element < kElements; ++element) {
                normalized.values[element] = from_float<T>(
                    values[i][element] * inverse_rms *
                    (1.0f + to_float(scale.values[element])));
            }
            result[vector] = normalized;
        }
    }
}

template <typename Residual, typename T, bool AddBranch, int VectorBytes>
bool launch_fused_width(
    const Residual* input, const T* branch, const T* weight, Residual* residual_output, T* output,
    int rows, int columns, float epsilon, cudaStream_t stream) {
    switch (columns) {
        case 256:
            fused_residual_rms_norm_kernel<Residual, T, AddBranch, 256, 32, VectorBytes>
                <<<rows, 32, 0, stream>>>(input, branch, weight, residual_output, output, epsilon);
            return true;
        case 2048:
            if constexpr (sizeof(Residual) > sizeof(T)) {
                fused_residual_rms_norm_kernel<Residual, T, AddBranch, 2048, 256, VectorBytes>
                    <<<rows, 256, 0, stream>>>(input, branch, weight, residual_output, output, epsilon);
                return true;
            }
            return false;
        case 2560:
            fused_residual_rms_norm_kernel<Residual, T, AddBranch, 2560, 256, VectorBytes>
                <<<rows, 256, 0, stream>>>(input, branch, weight, residual_output, output, epsilon);
            return true;
        case 5120:
            fused_residual_rms_norm_kernel<Residual, T, AddBranch, 5120, 256, VectorBytes>
                <<<rows, 256, 0, stream>>>(input, branch, weight, residual_output, output, epsilon);
            return true;
        default:
            return false;
    }
}

template <typename Residual, typename T = Residual, bool AddBranch = true>
bool launch_fused(
    const void* input, const void* branch, const void* weight, void* residual_output,
    void* output, int rows, int columns, float epsilon, cudaStream_t stream, int preferred_bytes) {
    const auto* x = static_cast<const Residual*>(input);
    const auto* b = static_cast<const T*>(branch);
    const auto* w = static_cast<const T*>(weight);
    auto* r = static_cast<Residual*>(residual_output);
    auto* y = static_cast<T*>(output);
    const auto alignment = reinterpret_cast<std::uintptr_t>(x) |
        reinterpret_cast<std::uintptr_t>(b) | reinterpret_cast<std::uintptr_t>(w) |
        reinterpret_cast<std::uintptr_t>(r) | reinterpret_cast<std::uintptr_t>(y) |
        (size_t(columns) * sizeof(Residual)) | (size_t(columns) * sizeof(T));
    if (preferred_bytes == -1) {
        const bool vector_columns = columns == 256 || columns == 2560 || columns == 5120 ||
            (sizeof(Residual) > sizeof(T) && columns == 2048);
        preferred_bytes = vector_columns ? aligned_width(alignment) : 0;
    }
    bool launched = false;
    if (preferred_bytes == 16 && alignment % 16 == 0) {
        launched = launch_fused_width<Residual, T, AddBranch, 16>(x, b, w, r, y, rows, columns, epsilon, stream);
    } else if (preferred_bytes == 8 && alignment % 8 == 0) {
        launched = launch_fused_width<Residual, T, AddBranch, 8>(x, b, w, r, y, rows, columns, epsilon, stream);
    } else if (preferred_bytes == 4 && alignment % 4 == 0) {
        launched = launch_fused_width<Residual, T, AddBranch, 4>(x, b, w, r, y, rows, columns, epsilon, stream);
    }
    if (preferred_bytes == 0) {
        scalar_fused_residual_rms_norm_kernel<Residual, T, AddBranch><<<rows, kThreads, 0, stream>>>(
            x, b, w, r, y, columns, epsilon);
        return true;
    }
    return launched;
}

// The FFN addition can retain the widened result alone when the caller
// schedules its consumer in a separate layer or graph.
__global__ void fp32_residual_add_kernel(
    const float* input, const __nv_bfloat16* branch, float* output, size_t count) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        output[index] = residual_add(input[index], branch[index]);
    }
}

}  // namespace

// Validates the language-neutral ABI arguments and enqueues the matching typed
// kernel on the caller-owned CUDA stream. Dtype 0 is F32 and dtype 1 is BF16,
// matching Rust's `RmsNormDType`. The function returns a CUDA runtime status and
// deliberately does not synchronize, so execution remains asynchronous.
extern "C" int tau_launch_centered_rms_norm_configured(
    const void* input,
    const void* weight,
    void* output,
    int rows,
    int columns,
    float epsilon,
    int dtype,
    void* stream,
    int preferred_bytes) {
    // A null stream selects CUDA's valid default stream, but tensor pointers,
    // shapes, and epsilon must describe a usable RMSNorm operation.
    if (input == nullptr || weight == nullptr || output == nullptr || rows <= 0 ||
        columns <= 0 || !(epsilon > 0.0f) ||
        (preferred_bytes != -1 && preferred_bytes != 0 && preferred_bytes != 4 &&
         preferred_bytes != 8 && preferred_bytes != 16)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    if (preferred_bytes == -1) {
        const bool vector_columns = columns == 256 || columns == 2560 || columns == 5120;
        const auto alignment = reinterpret_cast<std::uintptr_t>(input) |
            reinterpret_cast<std::uintptr_t>(weight) | reinterpret_cast<std::uintptr_t>(output) |
            (size_t(columns) * (dtype == 0 ? sizeof(float) : sizeof(__nv_bfloat16)));
        preferred_bytes = vector_columns ? aligned_width(alignment) : 0;
    }
    // Scalar execution is selected by a zero access width.
    const dim3 grid(rows);
    const dim3 block(kThreads);
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    // Local SM120 measurements favor 256 threads for wide decode/prefill rows.
    // Width 256 fits one warp and avoids all block-wide barriers. Other GPUs
    // retain this portable layout until their own benchmark justifies tuning.
    const int vector_threads = columns == 256 ? 32 : 256;
    // Cast the opaque ABI pointers only after the dtype tag has selected their
    // concrete element representation.
    switch (dtype) {
        case 0:
            if (launch_vectorized(static_cast<const float*>(input),
                    static_cast<const float*>(weight), static_cast<float*>(output),
                    rows, columns, epsilon, cuda_stream,
                    vector_threads, preferred_bytes)) {
                break;
            }
            if (preferred_bytes != 0) return static_cast<int>(cudaErrorInvalidValue);
            centered_rms_norm_kernel<<<grid, block, 0, cuda_stream>>>(
                static_cast<const float*>(input),
                static_cast<const float*>(weight),
                static_cast<float*>(output),
                columns,
                epsilon);
            break;
        case 1:
            if (launch_vectorized(static_cast<const __nv_bfloat16*>(input),
                    static_cast<const __nv_bfloat16*>(weight),
                    static_cast<__nv_bfloat16*>(output), rows, columns,
                    epsilon, cuda_stream, vector_threads, preferred_bytes)) {
                break;
            }
            if (preferred_bytes != 0) return static_cast<int>(cudaErrorInvalidValue);
            centered_rms_norm_kernel<<<grid, block, 0, cuda_stream>>>(
                static_cast<const __nv_bfloat16*>(input),
                static_cast<const __nv_bfloat16*>(weight),
                static_cast<__nv_bfloat16*>(output),
                columns,
                epsilon);
            break;
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
    // Report configuration or enqueue failures without waiting for completion.
    return static_cast<int>(cudaGetLastError());
}

// Preserve the original ABI for standalone callers using the portable heuristic.
extern "C" int tau_launch_centered_rms_norm(
    const void* input, const void* weight, void* output, int rows, int columns,
    float epsilon, int dtype, void* stream) {
    return tau_launch_centered_rms_norm_configured(
        input, weight, output, rows, columns, epsilon, dtype, stream, -1);
}

namespace {

// Each warp owns one query row. This launch width is internal so future GPU
// tuning can change it without adding a public model or command-line option.
constexpr int kPrefillQueryWarps = 4;
static_assert(kPrefillQueryWarps > 0 && kPrefillQueryWarps <= kWarpSize);

// The prepared FP8 Q/gate projection stores Q in the first 256 features of
// each 512-feature row. Each warp reads that strided Q directly and writes one
// packed BF16 row. Its eight register segments reproduce the original 256-leaf
// FP32 sum tree, including round-to-nearest square, square root and reciprocal.
template <typename Weight>
__global__ void strided_prefill_q_rms_norm(
    const __nv_bfloat16* input, const Weight* weight, __nv_bfloat16* output,
    int rows, float epsilon) {
    constexpr int Width = 256;
    constexpr int RowStride = 512;
    const unsigned row = blockIdx.x * kPrefillQueryWarps + threadIdx.x / kWarpSize;
    if (row >= static_cast<unsigned>(rows)) {
        return;
    }
    const int lane = threadIdx.x % kWarpSize;
    const auto* source = input + static_cast<int64_t>(row) * RowStride;
    auto* destination = output + static_cast<int64_t>(row) * Width;

    float values[Width / kWarpSize];
    float squares[Width / kWarpSize];
    #pragma unroll
    for (int i = 0; i < Width / kWarpSize; ++i) {
        const float value = __bfloat162float(source[lane + i * kWarpSize]);
        values[i] = value;
        squares[i] = __fmul_rn(value, value);
    }
    // Columns c and c+128 are joined first, followed by distances 64 and 32.
    const float a = __fadd_rn(__fadd_rn(squares[0], squares[4]),
                             __fadd_rn(squares[2], squares[6]));
    const float b = __fadd_rn(__fadd_rn(squares[1], squares[5]),
                             __fadd_rn(squares[3], squares[7]));
    const float total = warp_sum(__fadd_rn(a, b));
    float inverse = 0.0f;
    if (lane == 0) {
        const float mean = __fmul_rn(total, 1.0f / Width);
        inverse = __frcp_rn(__fsqrt_rn(__fadd_rn(mean, epsilon)));
    }
    inverse = __shfl_sync(0xffffffffu, inverse, 0);
    #pragma unroll
    for (int i = 0; i < Width / kWarpSize; ++i) {
        const int column = lane + i * kWarpSize;
        const float gain = __fadd_rn(1.0f, to_float(weight[column]));
        destination[column] = __float2bfloat16_rn(
            __fmul_rn(__fmul_rn(values[i], inverse), gain));
    }
}

} // namespace

// Dispatches the retained prepared Q view. The checked model bridge handles
// view offsets and owns both source tensors and the packed output until replay.
extern "C" int tau_launch_strided_prefill_q_rms_norm(
    const void* input, const void* weight, void* output, int rows,
    float epsilon, int weight_dtype, void* stream) {
    if (!input || !weight || !output || rows <= 0 ||
        !(epsilon > 0.0f) || !std::isfinite(epsilon)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const dim3 grid(
        (static_cast<unsigned>(rows) + kPrefillQueryWarps - 1) / kPrefillQueryWarps);
    const dim3 block(kPrefillQueryWarps * kWarpSize);
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const auto* q = static_cast<const __nv_bfloat16*>(input);
    auto* normalized = static_cast<__nv_bfloat16*>(output);
    switch (weight_dtype) {
        case 0:
            strided_prefill_q_rms_norm<<<grid, block, 0, cuda_stream>>>(
                q, static_cast<const float*>(weight), normalized, rows, epsilon);
            break;
        case 1:
            strided_prefill_q_rms_norm<<<grid, block, 0, cuda_stream>>>(
                q, static_cast<const __nv_bfloat16*>(weight), normalized, rows, epsilon);
            break;
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

// Standalone benchmark only: compare thread layouts without a serving option or
// duplicated candidate math. This symbol is absent from normal Cargo builds.
#ifdef TAU_RMSNORM_BENCHMARK
extern "C" int tau_launch_centered_rms_norm_tuned(
    const void* input, const void* weight, void* output, int rows, int columns,
    float epsilon, int dtype, void* stream, int threads) {
    if (!input || !weight || !output || rows <= 0 || columns <= 0 || !(epsilon > 0)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    bool launched = false;
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (dtype == 0) {
        launched = launch_vectorized(static_cast<const float*>(input),
            static_cast<const float*>(weight), static_cast<float*>(output),
            rows, columns, epsilon, cuda_stream, threads);
    } else if (dtype == 1) {
        launched = launch_vectorized(static_cast<const __nv_bfloat16*>(input),
            static_cast<const __nv_bfloat16*>(weight),
            static_cast<__nv_bfloat16*>(output),
            rows, columns, epsilon, cuda_stream, threads);
    }
    return static_cast<int>(launched ? cudaGetLastError() : cudaErrorInvalidValue);
}
#endif

// Both outputs are distinct, caller-owned buffers. Neither input may be mutated;
// the caller retains the rounded residual for the layer's later MLP addition.
extern "C" int tau_launch_fused_residual_rms_norm(
    const void* input, const void* branch, const void* weight, void* residual_output,
    void* output, int rows, int columns, float epsilon, int dtype, void* stream,
    int preferred_bytes) {
    if (!input || !branch || !weight || !residual_output || !output ||
        rows <= 0 || columns <= 0 || !(epsilon > 0.0f) || !std::isfinite(epsilon) ||
        (preferred_bytes != -1 && preferred_bytes != 0 && preferred_bytes != 4 && preferred_bytes != 8 && preferred_bytes != 16)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    bool launched;
    if (dtype == 0) {
        launched = launch_fused<float>(input, branch, weight, residual_output, output,
            rows, columns, epsilon, cuda_stream, preferred_bytes);
    } else if (dtype == 1) {
        launched = launch_fused<__nv_bfloat16>(input, branch, weight, residual_output, output,
            rows, columns, epsilon, cuda_stream, preferred_bytes);
    } else {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(launched ? cudaGetLastError() : cudaErrorInvalidValue);
}

// A branch and a residual output are both present for fused addition, or both
// absent for normalization alone. Inputs and outputs have fixed storage types.
extern "C" int tau_launch_fp32_residual_rms_norm(
    const void* input, const void* branch, const void* weight, void* residual_output,
    void* output, int rows, int columns, float epsilon, void* stream, int preferred_bytes) {
    if (!input || !weight || !output || bool(branch) != bool(residual_output) ||
        rows <= 0 || columns <= 0 || !(epsilon > 0.0f) || !std::isfinite(epsilon) ||
        (preferred_bytes != -1 && preferred_bytes != 0 && preferred_bytes != 4 && preferred_bytes != 8 && preferred_bytes != 16)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    bool launched;
    if (branch) {
        launched = launch_fused<float, __nv_bfloat16, true>(input, branch, weight, residual_output,
            output, rows, columns, epsilon, cuda_stream, preferred_bytes);
    } else {
        launched = launch_fused<float, __nv_bfloat16, false>(input, nullptr, weight, nullptr,
            output, rows, columns, epsilon, cuda_stream, preferred_bytes);
    }
    return static_cast<int>(launched ? cudaGetLastError() : cudaErrorInvalidValue);
}

extern "C" int tau_launch_fp32_residual_add(
    const void* input, const void* branch, void* output, int count, void* stream) {
    if (!input || !branch || !output || count <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const unsigned blocks = (size_t(count) + kThreads - 1) / kThreads;
    fp32_residual_add_kernel<<<blocks, kThreads, 0, cuda_stream>>>(
        static_cast<const float*>(input), static_cast<const __nv_bfloat16*>(branch),
        static_cast<float*>(output), count);
    return static_cast<int>(cudaGetLastError());
}

namespace {

// A warp prepares one query or key head. Q keeps the strided prefill sum tree;
// K keeps the aligned eight-element norm. Both round before applying RoPE.
// New K/V rows land in their final HND pages on the consumer stream.
template <typename Rope>
__global__ void paged_prefill_prepare(const __nv_bfloat16* qg,
    const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* qw,
    const __nv_bfloat16* kw, const Rope* cos, const Rope* sin, __nv_bfloat16* q,
    __nv_bfloat16* cache_k, __nv_bfloat16* cache_v, int rows, int offset,
    int rotary, float qe, float ke, int query_heads, int kv_heads) {
    using B = __nv_bfloat16;
    constexpr int dim = 256;
    constexpr int warps = 4;
    __shared__ B normalized[warps][dim];
    const int warp = threadIdx.x / kWarpSize;
    const int lane = threadIdx.x % kWarpSize;
    const int row = blockIdx.x * warps + warp;
    if (row >= rows * (query_heads + kv_heads)) return;
    const int token = row / (query_heads + kv_heads);
    const int kind = row % (query_heads + kv_heads);
    const bool is_key = kind >= query_heads;
    const int head = is_key ? kind - query_heads : kind;
    const int src_row = token * (is_key ? kv_heads : query_heads) + head;
    const B* input = is_key ? k + src_row * dim : qg + src_row * 2 * dim;
    const B* weight = is_key ? kw : qw;
    auto* shared = normalized[warp];
    const size_t cache_base = tau_attention_pages::index(offset + token, head, kv_heads, dim);
    B* output = is_key ? cache_k + cache_base : q + src_row * dim;
    float vals[8], squares[8];
    float sum = 0.f;
    if (is_key) {
        const auto packed = reinterpret_cast<const NormVector<B, 16>*>(input)[lane];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float x = to_float(packed.values[i]);
            vals[i] = x;
            sum += x * x;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float x = to_float(input[lane + i * kWarpSize]);
            vals[i] = x;
            squares[i] = __fmul_rn(x, x);
        }
        const float even = __fadd_rn(__fadd_rn(squares[0], squares[4]),
                                    __fadd_rn(squares[2], squares[6]));
        const float odd = __fadd_rn(__fadd_rn(squares[1], squares[5]),
                                   __fadd_rn(squares[3], squares[7]));
        sum = __fadd_rn(even, odd);
    }
    sum = warp_sum(sum);
    sum = __shfl_sync(0xffffffffu, sum, 0);
    const float inv = is_key ? rsqrtf(sum / dim + ke)
        : __frcp_rn(__fsqrt_rn(__fadd_rn(__fmul_rn(sum, 1.f / dim), qe)));
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = is_key ? lane * 8 + i : lane + i * kWarpSize;
        const float gain = __fadd_rn(1.f, to_float(weight[d]));
        shared[d] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(vals[i], inv), gain));
    }
    __syncwarp();
    const int half = rotary / 2;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + i * kWarpSize;
        B result = shared[d];
        if (d < rotary) {
            const int j = d % half;
            const size_t pos = static_cast<size_t>(offset + token) * half + j;
            if constexpr (sizeof(Rope) == sizeof(float)) {
                const float a = to_float(shared[j]), b = to_float(shared[j + half]);
                result = __float2bfloat16_rn(d < half
                    ? __fmaf_rn(a, cos[pos], -__fmul_rn(b, sin[pos]))
                    : __fmaf_rn(a, sin[pos], __fmul_rn(b, cos[pos])));
            } else {
                const B a = shared[j], b = shared[j + half];
                result = d < half ? __hfma(a, cos[pos], __hneg(__hmul_rn(b, sin[pos])))
                                  : __hfma(a, sin[pos], __hmul_rn(b, cos[pos]));
            }
        }
        output[d] = result;
        if (is_key) cache_v[cache_base + d] = v[src_row * dim + d];
    }
}

}  // namespace

extern "C" int tau_launch_paged_prefill_prepare(const void* qg, const void* key,
    const void* value, const void* qw, const void* kw, const void* cos, const void* sin,
    void* q, void* cache_k, void* cache_v, int rows, int offset, int rotary,
    float qe, float ke, int fp32_rope, int query_heads, int kv_heads, void* stream) {
    using B = __nv_bfloat16;
    if (!qg || !key || !value || !qw || !kw || !cos || !sin || !q || !cache_k || !cache_v ||
        rows < 1 || rows > 2048 || offset < 0 || offset > INT_MAX - rows ||
        rotary <= 0 || rotary > 256 || rotary % 2 || !(qe > 0.f) || !(ke > 0.f) ||
        (reinterpret_cast<uintptr_t>(key) | reinterpret_cast<uintptr_t>(kw)) % 16 ||
        !((query_heads == 16 && kv_heads == 2) || ((query_heads == 16 || query_heads == 24) && kv_heads == 4))) {
        return cudaErrorInvalidValue;
    }
    const int blocks = (rows * (query_heads + kv_heads) + 3) / 4;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (fp32_rope) {
        paged_prefill_prepare<<<blocks, 128, 0, cuda_stream>>>((const B*)qg, (const B*)key,
            (const B*)value, (const B*)qw, (const B*)kw, (const float*)cos, (const float*)sin,
            (B*)q, (B*)cache_k, (B*)cache_v, rows, offset, rotary, qe, ke, query_heads, kv_heads);
    } else {
        paged_prefill_prepare<<<blocks, 128, 0, cuda_stream>>>((const B*)qg, (const B*)key,
            (const B*)value, (const B*)qw, (const B*)kw, (const B*)cos, (const B*)sin,
            (B*)q, (B*)cache_k, (B*)cache_v, rows, offset, rotary, qe, ke, query_heads, kv_heads);
    }
    return cudaGetLastError();
}
