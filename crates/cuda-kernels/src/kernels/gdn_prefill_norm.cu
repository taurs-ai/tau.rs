// GDN readout rounds through BF16 before FP32 gated RMSNorm. Keep each
// separately rounded expression and Candle's reduction tree intact.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cuda_runtime.h>
#include <cmath>

namespace {
// Gain storage follows the model's explicit precision policy. Reduction and
// gating stay FP32; BF16 gains are promoted only at their scalar load sites.
__device__ __forceinline__ float gain(const void* weight, int column, int bf16) {
    return bf16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(weight)[column])
                : static_cast<const float*>(weight)[column];
}
template<bool StridedZ>
__global__ void gated_norm(const float* input, const __nv_bfloat16* gate,
    const void* weight, __nv_bfloat16* output, float epsilon, int weight_bf16,
    int value_heads, int gate_token_stride) {
    const int col = threadIdx.x;
    const long long index = static_cast<long long>(blockIdx.x) * 128 + col;
    const float value = __bfloat162float(__float2bfloat16(input[index]));
    __shared__ float squares[128];
    squares[col] = __fmul_rn(value, value);
    for (int stride = 64; stride > 0; stride /= 2) {
        __syncthreads();
        if (col < stride) {
            squares[col] = __fadd_rn(squares[col], squares[col + stride]);
        }
    }
    __syncthreads();
    const float inverse = __fdiv_rn(1.0f,
        sqrtf(__fadd_rn(__fmul_rn(squares[0], 1.0f / 128), epsilon)));
    // The strided pointer starts at Z within the first packed QKVZ row.
    const long long gate_index = StridedZ
        ? static_cast<long long>(blockIdx.x / value_heads) * gate_token_stride
            + (blockIdx.x % value_heads) * 128 + col
        : index;
    const float z = __bfloat162float(gate[gate_index]);
    const float activated = __fdiv_rn(z, __fadd_rn(1.0f, expf(-z)));
    const float normalized = __fmul_rn(
        __fmul_rn(value, inverse), gain(weight, col, weight_bf16));
    output[index] = __float2bfloat16(__fmul_rn(normalized, activated));
}
// One warp owns a head row, with four independent rows per block. The four
// values held by each lane reproduce the original 64-then-32 shared-memory
// joins before the warp finishes the same reduction with shuffles.
__global__ void gated_norm_strided_z_warp(const float* input,
    const __nv_bfloat16* gate, const void* weight, __nv_bfloat16* output,
    int rows, float epsilon, int weight_bf16, int value_heads, int gate_token_stride) {
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;

    const long long base = static_cast<long long>(row) * 128;
    const long long gate_base = static_cast<long long>(row / value_heads) * gate_token_stride
        + (row % value_heads) * 128;
    float values[4], squares[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = lane + i * 32;
        values[i] = __bfloat162float(__float2bfloat16(input[base + col]));
        squares[i] = __fmul_rn(values[i], values[i]);
    }
    float sum = __fadd_rn(__fadd_rn(squares[0], squares[2]),
                         __fadd_rn(squares[1], squares[3]));
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, offset));
    }
    sum = __shfl_sync(0xffffffff, sum, 0);
    const float inverse = __fdiv_rn(1.0f,
        sqrtf(__fadd_rn(__fmul_rn(sum, 1.0f / 128), epsilon)));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = lane + i * 32;
        const float z = __bfloat162float(gate[gate_base + col]);
        const float activated = __fdiv_rn(z, __fadd_rn(1.0f, expf(-z)));
        const float normalized = __fmul_rn(
            __fmul_rn(values[i], inverse), gain(weight, col, weight_bf16));
        output[base + col] = __float2bfloat16(__fmul_rn(normalized, activated));
    }
}

// A warp processes the 128 values of one head. Four independent values per
// lane permit the same FP32 RMS tree as the 128-thread norm: 64 and 32 element
// joins happen in registers, followed by 16, 8, 4, 2 and 1 lane joins.
__global__ void gated_norm_quantize(const float* input, const __nv_bfloat16* gate,
    const void* weight, uint8_t* encoded, float* scales, float epsilon, int weight_bf16) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int token = row / 32;
    const int head = row % 32;
    const int begin = row * 128;
    const int z_begin = token * 12288 + head * 128;
    float x[4], square[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] = __bfloat162float(__float2bfloat16(input[begin + lane + i * 32]));
        square[i] = __fmul_rn(x[i], x[i]);
    }
    float sum = __fadd_rn(__fadd_rn(square[0], square[2]),
                         __fadd_rn(square[1], square[3]));
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, offset));
    sum = __shfl_sync(0xffffffff, sum, 0);
    const float inverse = __fdiv_rn(1.0f,
        sqrtf(__fadd_rn(__fmul_rn(sum, 1.0f / 128), epsilon)));

    float maximum = 0.0f;
    bool finite = true;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = lane + i * 32;
        const float z = __bfloat162float(gate[z_begin + col]);
        const float activated = __fdiv_rn(z, __fadd_rn(1.0f, expf(-z)));
        const float normalized = __fmul_rn(
            __fmul_rn(x[i], inverse), gain(weight, col, weight_bf16));
        // Preserve the public BF16 normalized boundary before finding scales.
        x[i] = __bfloat162float(__float2bfloat16(__fmul_rn(normalized, activated)));
        finite &= isfinite(x[i]);
        maximum = fmaxf(maximum, fabsf(x[i]));
    }
    if (!__all_sync(0xffffffff, finite)) {
        if (lane == 0) scales[row] = nanf("");
#pragma unroll
        for (int i = 0; i < 4; ++i) encoded[begin + lane + i * 32] = 0x7f;
        return;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
    maximum = fmaxf(maximum, 1e-10f);
    if (lane == 0) scales[row] = maximum * (1.f / 448.f);
    const float multiplier = __fdividef(448.f, maximum);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        encoded[begin + lane + i * 32] = __nv_cvt_float_to_fp8(
            fmaxf(fminf(x[i] * multiplier, 448.f), -448.f), __NV_SATFINITE, __NV_E4M3);
}

// Both strided-Z launchers consume the same readout, projection and gain views.
bool valid_strided_z(int rows, float epsilon, int weight_bf16, int value_heads,
    int gate_token_stride) {
    return rows > 0 && value_heads > 0 && rows % value_heads == 0 &&
        gate_token_stride >= static_cast<long long>(value_heads) * 128 &&
        std::isfinite(epsilon) && epsilon > 0 && (weight_bf16 == 0 || weight_bf16 == 1);
}
}  // namespace

extern "C" int tau_launch_gdn_prefill_norm(const float* input, const void* gate,
    const void* weight, void* output, int rows, float epsilon, int weight_bf16,
    void* stream) {
    if (!input || !gate || !weight || !output || !stream || rows <= 0 ||
        !std::isfinite(epsilon) || epsilon <= 0) { return -1; }
    gated_norm<false><<<rows, 128, 0, static_cast<cudaStream_t>(stream)>>>(input,
        static_cast<const __nv_bfloat16*>(gate), weight,
        static_cast<__nv_bfloat16*>(output), epsilon, weight_bf16, 0, 0);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int tau_launch_gdn_prefill_norm_strided_z(const float* input,
    const void* gate, const void* weight, void* output, int rows, float epsilon,
    int weight_bf16, int value_heads, int gate_token_stride, void* stream) {
    if (!input || !gate || !weight || !output || !stream ||
        !valid_strided_z(rows, epsilon, weight_bf16, value_heads, gate_token_stride)) return -1;
    gated_norm<true><<<rows, 128, 0, static_cast<cudaStream_t>(stream)>>>(input,
        static_cast<const __nv_bfloat16*>(gate), weight,
        static_cast<__nv_bfloat16*>(output), epsilon, weight_bf16,
        value_heads, gate_token_stride);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int tau_launch_gdn_prefill_norm_strided_z_warp(const float* input,
    const void* gate, const void* weight, void* output, int rows, float epsilon,
    int weight_bf16, int value_heads, int gate_token_stride, void* stream) {
    if (!input || !gate || !weight || !output || !stream ||
        !valid_strided_z(rows, epsilon, weight_bf16, value_heads, gate_token_stride)) return -1;
    const int blocks = 1 + (rows - 1) / 4;
    gated_norm_strided_z_warp<<<blocks, 128, 0, static_cast<cudaStream_t>(stream)>>>(input,
        static_cast<const __nv_bfloat16*>(gate), weight,
        static_cast<__nv_bfloat16*>(output), rows, epsilon, weight_bf16,
        value_heads, gate_token_stride);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int tau_launch_gdn_prefill_strided_norm_quant(const float* input,
    const void* gate, const void* weight, uint8_t* encoded, float* scales, int rows,
    float epsilon, int weight_bf16, void* stream) {
    if (!input || !gate || !weight || !encoded || !scales || !stream ||
        rows != 256 * 32 || !std::isfinite(epsilon) || epsilon <= 0 ||
        (weight_bf16 != 0 && weight_bf16 != 1)) return -1;
    gated_norm_quantize<<<rows / 4, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        input, static_cast<const __nv_bfloat16*>(gate), weight, encoded, scales,
        epsilon, weight_bf16);
    return static_cast<int>(cudaGetLastError());
}
