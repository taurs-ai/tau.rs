// Native W8A8 projections for eager text-model execution.
// Activation scales are per token/128 channels; weights keep their checkpoint
// E4M3 bytes and per-128x128 FP32 dequantization scales. Dense and routed callers
// select FP32 output or a direct BF16 store at their existing boundary.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>
#include "fp8_output.cuh"
#include "fp8_decode.cuh"
#include "fp8_prefill.cuh"

namespace {
// One warp quantizes one complete group. Max reduction is exact on BF16 inputs;
// the quantization multiplier and stored dequant scale are independently rounded
// FP32 operations, matching the selected dynamic activation contract.
template<bool Silu>
__global__ void quantize_groups(const __nv_bfloat16* input, uint8_t* output,
    float* scales, int groups, int per_token_mode, int inner) {
    const int lane = threadIdx.x & 31;
    const int group = blockIdx.x * 8 + threadIdx.x / 32;
    if (group >= groups) return;
    const int base = group * 128 + lane * 4;
    float values[4];
    float maximum = 0.f;
    bool finite = true;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if constexpr (Silu) {
            // Packed MLP producers preserve the separate SiLU kernel's BF16
            // store before max reduction/scaling. No FP32 activation bypasses it.
            const int row = (base + i) / inner;
            const int column = (base + i) % inner;
            const float gate = __bfloat162float(input[row * inner * 2 + column]);
            const float up = __bfloat162float(input[row * inner * 2 + inner + column]);
            values[i] = __bfloat162float(__float2bfloat16(
                (gate / (1.f + expf(-gate))) * up));
        } else values[i] = __bfloat162float(input[base + i]);
        finite = finite && isfinite(values[i]);
        maximum = fmaxf(maximum, fabsf(values[i]));
    }
    // Unsupported nonfinite activations must reach the model's invalid-logit
    // gate rather than become plausible saturated finite projections.
    if (!__all_sync(0xffffffff, finite)) {
        if (lane == 0) scales[group] = nanf("");
        #pragma unroll
        for (int i = 0; i < 4; ++i) output[base + i] = 0x7f;
        return;
    }
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, stride));
    // Whole-row K=128 uses the reference's per-token route. Its small-row
    // zero case stores scale=0 and clips 0*infinity to +448; the large-row
    // route uses multiplier=0 instead. Grouped production widths use a floor.
    if (!per_token_mode) maximum = fmaxf(maximum, 1e-10f);
    const float dequant = per_token_mode ? __fdiv_rn(maximum, 448.f)
                                        : maximum * (1.f / 448.f);
    const float multiplier = per_token_mode
        ? ((per_token_mode == 2 && dequant == 0.f) ? 0.f
                                                               : __frcp_rn(dequant))
        : __fdividef(448.f, maximum);
    if (lane == 0) scales[group] = dequant;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        output[base + i] = __nv_cvt_float_to_fp8(
            fmaxf(fminf(values[i] * multiplier, 448.f), -448.f),
            __NV_SATFINITE, __NV_E4M3);
}

// Packed four-byte operands follow the PTX m16n8k32 E4M3 fragment layout.
// Invalid M/N rows become zero fragments; K consists of complete 128 groups.
__device__ __forceinline__ uint32_t packed(const uint8_t* value, int row,
                                          int column, int rows, int width) {
    if (row >= rows) return 0;
    return *reinterpret_cast<const uint32_t*>(value + size_t(row) * width + column);
}

// The projection kernels here and in the decode helper serve dense, attention,
// GDN and expert layers.
// Native E4M3 tensor-core MMA plus explicit FP32 scale application preserves
// the same activation-group/weight-block contract across Hopper and Blackwell.
// cuBLASLt supports FP8 and heuristic algorithm selection, but availability of
// this particular FP32 block-scaling combination depends on the GPU and library.
// Owning the scale application avoids requiring that vendor operation on every
// target; it does not imply that the GPU lacks native FP8 arithmetic.
//
// The block-scaled arithmetic matches SGLang's custom Triton FP8 path: native
// FP8 dot products, explicit FP32 scaling/accumulation and BF16 activation storage
// at the corresponding layer boundaries. Triton compiles custom GPU kernels;
// that path also works independently of cuBLASLt's block-scaling availability.
// SGLang selects tiles from tuned GPU/shape configurations with default fallbacks
// and normally converts to BF16 inside the output store. Tau exposes FP32 here
// so dense and routed-expert callers can apply their required rounding boundary,
// including routing weights before BF16 storage. Automatic tile dispatch and
// fused output conversion can improve this implementation without changing that
// precision contract; explicit profiles currently support qualification and A/B
// comparisons.
//
// Rebuild for each target architecture. Successful compilation alone does not
// establish runtime correctness or throughput on H200/B200/B300. Tile choices
// still need device/shape-specific numerical gates and timing; the measured
// default is provisional until production-GPU tuning. Evidence is recorded in
// benchmark/2026-11-14-fp8-prefill-step01/README.md.
//
// Four warps cover 16 token rows and 32 output channels. Each K group starts a
// fresh FP32 dot accumulator before applying its own token and weight scales.
// This avoids materializing BF16 weights or expanding scales over a full matrix.
template<typename Output>
__global__ void projection(const uint8_t* input, const uint8_t* weight,
                           const float* input_scale, const float* weight_scale,
                           Output* output, int m, int n, int k, int combined_scales,
                           uint32_t* receipt) {
#if __CUDA_ARCH__ >= 890
    const int tiles_n = (n + 31) / 32;
    const int row_base = (blockIdx.x / tiles_n) * 16;
    const int column_base = (blockIdx.x % tiles_n) * 32 + (threadIdx.x / 32) * 8;
    const int lane = threadIdx.x & 31;
    const int group = lane / 4;
    const int thread = lane & 3;
    const int row0 = row_base + group;
    const int row1 = row0 + 8;
    const int column0 = column_base + thread * 2;
    const int groups = k / 128;
    float total[4] = {0.f, 0.f, 0.f, 0.f};
    for (int block = 0; block < groups; ++block) {
        float sum[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const int offset = block * 128 + tile * 32 + thread * 4;
            const uint32_t a0 = packed(input, row0, offset, m, k);
            const uint32_t a1 = packed(input, row1, offset, m, k);
            const uint32_t a2 = packed(input, row0, offset + 16, m, k);
            const uint32_t a3 = packed(input, row1, offset + 16, m, k);
            const uint32_t b0 = packed(weight, column_base + group, offset, n, k);
            const uint32_t b1 = packed(weight, column_base + group, offset + 16, n, k);
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        const float a0 = row0 < m ? input_scale[row0 * groups + block] : 0.f;
        const float a1 = row1 < m ? input_scale[row1 * groups + block] : 0.f;
        const float b = weight_scale[(column_base / 128) * groups + block];
        if (combined_scales) {
            // Routed projections combine their scales before the accumulation
            // FMA; dense/shared projections retain the separate-scale boundary.
            const float scale0 = __fmul_rn(a0, b);
            const float scale1 = __fmul_rn(a1, b);
            total[0] = fmaf(sum[0], scale0, total[0]);
            total[1] = fmaf(sum[1], scale0, total[1]);
            total[2] = fmaf(sum[2], scale1, total[2]);
            total[3] = fmaf(sum[3], scale1, total[3]);
        } else {
            total[0] = fmaf(sum[0] * a0, b, total[0]);
            total[1] = fmaf(sum[1] * a0, b, total[1]);
            total[2] = fmaf(sum[2] * a1, b, total[2]);
            total[3] = fmaf(sum[3] * a1, b, total[3]);
        }
    }
    if (row0 < m && column0 < n)
        output[size_t(row0) * n + column0] =
            tau_fp8::OutputStore<Output>::round(total[0]);
    if (row0 < m && column0 + 1 < n)
        output[size_t(row0) * n + column0 + 1] =
            tau_fp8::OutputStore<Output>::round(total[1]);
    if (row1 < m && column0 < n)
        output[size_t(row1) * n + column0] =
            tau_fp8::OutputStore<Output>::round(total[2]);
    if (row1 < m && column0 + 1 < n)
        output[size_t(row1) * n + column0 + 1] =
            tau_fp8::OutputStore<Output>::round(total[3]);
    if (receipt && blockIdx.x == 0 && threadIdx.x == 0) {
        receipt[0] = 0x4650384d;  // FP8M: written only after native MMA execution.
        receipt[1] = m;
        receipt[2] = n;
        receipt[3] = k;
        receipt[4] = combined_scales;
        receipt[5] = tau_fp8::OutputStore<Output>::Receipt;
    }
#endif
}

// Unsupported hardware fails synchronously; it cannot produce an uninitialized
// output from the compiled-out MMA body or silently substitute BF16 arithmetic.
cudaError_t check_device() {
    int device, major;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    status = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (status != cudaSuccess) return status;
    return major >= 9 ? cudaSuccess : cudaErrorNotSupported;
}
}  // namespace

namespace {
// Both producers share quantization, including the K128 zero-row policy. Only
// the input load differs: plain BF16 rows or a packed gate/up SiLU producer.
template<bool Silu>
int launch_quantize(const void* input, void* output, float* scales,
                    int rows, int inner, void* stream) {
    if (!input || !output || !scales || rows <= 0 || inner <= 0 || inner % 128
        || (long long)rows * inner * (Silu ? 2 : 1) > INT_MAX)
        return cudaErrorInvalidValue;
    auto status = check_device();
    if (status != cudaSuccess) return status;
    const int groups = rows * (inner / 128);
    int per_token_mode = 0;
    if (inner == 128) {
        int device, sms;
        status = cudaGetDevice(&device);
        if (status != cudaSuccess) return status;
        status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        if (status != cudaSuccess) return status;
        per_token_mode = rows >= sms * 16 ? 2 : 1;
    }
    quantize_groups<Silu><<<(groups + 7) / 8, 256, 0,
        static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(input), static_cast<uint8_t*>(output),
        scales, groups, per_token_mode, inner);
    return cudaGetLastError();
}
} // namespace

extern "C" int tau_launch_fp8_quantize(const void* input, void* output,
    float* scales, int rows, int inner, void* stream) {
    return launch_quantize<false>(input, output, scales, rows, inner, stream);
}

extern "C" int tau_launch_fp8_quantize_silu(const void* input, void* output,
    float* scales, int rows, int inner, void* stream) {
    return launch_quantize<true>(input, output, scales, rows, inner, stream);
}

namespace {
// Automatic tail dispatch reuses the 32×64 pipeline body. This separate receipt
// lets validation distinguish the short-row launch from exact public profiles.
constexpr int MaskedTail32x64 = 14;

// Each visitor below registers resource preparation, launch or validation from
// the same geometry. Calibration slots occupy their own range of receipt IDs.
#define FP8_PREFILL(M,N,W,S,G) \
    COMPILED_PREFILL(tau_fp8_prefill::profile_id(M,N,W,S,G),M,N,W,S,G)
#define FP8_GATE_UP(SLOT,MAJ,MIN,SMS,ROWS,COLS,K,M,N,W,S,G,L,B,P) \
    COMPILED_PREFILL(tau_fp8_prefill::gate_up_id(SLOT),M,N,W,S,G)
// One typed launcher owns validation and profile selection for both output
// formats. The C wrappers select storage without duplicating numerical kernels.
template<typename Output>
int launch_projection(const void* input, const void* weight,
    const float* input_scale, const float* weight_scale, Output* output,
    int rows, int columns, int inner, int combined_scales, int prefill_kernel,
    uint32_t* receipt, void* stream) {
    if (!input || !weight || !input_scale || !weight_scale || !output
        || rows <= 0 || columns <= 0 || inner <= 0 || inner % 128)
        return cudaErrorInvalidValue;
    bool configured = false;
    switch (prefill_kernel) {
#define COMPILED_PREFILL(ID,M,N,W,S,G) case ID: configured = true; break;
#include "fp8_prefill_profiles.def"
#include "fp8_gate_up_presets.def"
#undef COMPILED_PREFILL
    }
    const bool masked_tail = prefill_kernel == MaskedTail32x64;
    if (masked_tail && (rows < 2 || rows >= 16))
        return cudaErrorInvalidValue;
    if (!configured && !masked_tail && (prefill_kernel < 0 || prefill_kernel > 13))
        return cudaErrorInvalidValue;
    auto status = check_device();
    if (status != cudaSuccess) return status;
    // Explicit prefill selection applies only to multi-row work. The original
    // decode and short-tail kernel remains available in the same executable.
    if ((rows >= 16 || masked_tail) && prefill_kernel != 0) {
        if (prefill_kernel >= 3 &&
            (reinterpret_cast<uintptr_t>(input) % 16 ||
             reinterpret_cast<uintptr_t>(weight) % 16))
            return cudaErrorInvalidValue;
        const auto cuda_stream = static_cast<cudaStream_t>(stream);
#define PREFILL(ID, M, N, V, P)                                                 \
    case ID:                                                                    \
        tau_fp8_prefill::projection_prefill<M, N, V, P, ID, Output>               \
            <<<((rows + M - 1u) / M) * ((columns + N - 1u) / N),                 \
               (M / 8) * 32, 0, cuda_stream>>>(                                \
                static_cast<const uint8_t*>(input),                             \
                static_cast<const uint8_t*>(weight), input_scale, weight_scale, \
                output, rows, columns, inner, combined_scales, receipt);        \
        break
        switch (prefill_kernel) {
            PREFILL(1, 32, 64, false, false);
            PREFILL(2, 32, 128, false, false);
            PREFILL(3, 32, 64, true, false);
            PREFILL(4, 32, 128, true, false);
            PREFILL(5, 32, 64, true, true);
            PREFILL(MaskedTail32x64, 32, 64, true, true);
            PREFILL(6, 32, 128, true, true);
            PREFILL(7, 64, 64, true, false);
            PREFILL(8, 64, 128, true, false);
            PREFILL(9, 64, 64, true, true);
            PREFILL(10, 64, 128, true, true);
            PREFILL(11, 128, 64, true, false);
            PREFILL(12, 128, 64, true, true);
            PREFILL(13, 128, 128, true, false);
#define COMPILED_PREFILL(ID,M,N,W,S,G)                                            \
    case ID:                                                                    \
        tau_fp8_prefill::projection_prefill<M,N,true,true,                       \
            ID,Output,W,S,G><<<                                                 \
            ((rows+M-1u)/M)*((columns+N-1u)/N), W*32,                           \
            (M+N)*128*S,cuda_stream>>>(                                        \
                static_cast<const uint8_t*>(input),                            \
                static_cast<const uint8_t*>(weight),input_scale,weight_scale,   \
                output,rows,columns,inner,combined_scales,receipt);             \
        break;
#include "fp8_prefill_profiles.def"
#include "fp8_gate_up_presets.def"
#undef COMPILED_PREFILL
        }
#undef PREFILL
        return cudaGetLastError();
    }
    const unsigned tiles = ((rows + 15u) / 16) * ((columns + 31u) / 32);
    projection<Output><<<tiles, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(input), static_cast<const uint8_t*>(weight),
        input_scale, weight_scale, output, rows, columns, inner,
        combined_scales, receipt);
    return cudaGetLastError();
}

// Fixed-M=1 entry point keeps decode tuning independent of prefill selection.
// Zero retains the original executable control, including its scale/FMA order.
template<typename Output>
int launch_decode(const void* input, const void* weight,
    const float* input_scale, const float* weight_scale, Output* output,
    int columns, int inner, int combined_scales, int profile,
    uint32_t* receipt, void* stream) {
    if (profile == 0)
        return launch_projection(input, weight, input_scale, weight_scale,
            output, 1, columns, inner, combined_scales, 0, receipt, stream);
    if (!input || !weight || !input_scale || !weight_scale || !output
        || columns <= 0 || inner <= 0 || inner % 128
        || int64_t(columns) * inner > INT32_MAX
        || reinterpret_cast<uintptr_t>(weight) % 16
        || reinterpret_cast<uintptr_t>(input) % 4)
        return cudaErrorInvalidValue;
    auto status = check_device();
    if (status != cudaSuccess) return status;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (profile == 18) {
        tau_fp8_decode::projection_staged<128, false, 18, Output><<<
            (columns + 127u) / 128,
            128, 0, cuda_stream>>>(static_cast<const uint8_t*>(input),
            static_cast<const uint8_t*>(weight), input_scale, weight_scale,
            output, columns, inner, combined_scales, receipt);
    } else if (profile == 19) {
        tau_fp8_decode::projection_staged<64, true, 19, Output><<<(columns + 63u) / 64,
            128, 0, cuda_stream>>>(static_cast<const uint8_t*>(input),
            static_cast<const uint8_t*>(weight), input_scale, weight_scale,
            output, columns, inner, combined_scales, receipt);
    } else if (profile == 20) {
        tau_fp8_decode::projection_staged<128, true, 20, Output><<<
            (columns + 127u) / 128,
            128, 0, cuda_stream>>>(static_cast<const uint8_t*>(input),
            static_cast<const uint8_t*>(weight), input_scale, weight_scale,
            output, columns, inner, combined_scales, receipt);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

} // namespace

// Configure opt-in shared memory during model/prepared-program construction.
// Actual launches never query occupancy or modify function attributes in replay.
extern "C" int tau_prepare_fp8_prefill(int profile) {
    switch (profile) {
#define COMPILED_PREFILL(ID,M,N,W,S,G)                                            \
    case ID: {                                                                  \
        auto status = cudaFuncSetAttribute(                                    \
            tau_fp8_prefill::projection_prefill<M,N,true,true,                  \
                ID,float,W,S,G>,                                                \
            cudaFuncAttributeMaxDynamicSharedMemorySize,(M+N)*128*S);          \
        if (status != cudaSuccess) return status;                              \
        return cudaFuncSetAttribute(                                           \
            tau_fp8_prefill::projection_prefill<M,N,true,true,                  \
                ID,__nv_bfloat16,W,S,G>,                                        \
            cudaFuncAttributeMaxDynamicSharedMemorySize,(M+N)*128*S);          \
    }
#include "fp8_prefill_profiles.def"
#include "fp8_gate_up_presets.def"
#undef COMPILED_PREFILL
        case MaskedTail32x64: return cudaSuccess; // Uses static shared storage.
        default: return profile >= 0 && profile <= 13
            ? cudaSuccess : cudaErrorInvalidValue;
    }
}

#undef FP8_GATE_UP
#undef FP8_PREFILL

// Output tags come from the typed Rust destination. Unknown tags fail before
// enqueue; BF16 storage never uses an intermediate FP32 device allocation.
extern "C" int tau_launch_fp8_projection(
    const void* input, const void* weight, const float* input_scale,
    const float* weight_scale, void* output, int output_bf16, int rows,
    int columns, int inner, int combined_scales, int prefill_kernel,
    uint32_t* receipt, void* stream) {
    if (output_bf16 == 0)
        return launch_projection(input, weight, input_scale, weight_scale,
            static_cast<float*>(output), rows, columns, inner, combined_scales,
            prefill_kernel, receipt, stream);
    if (output_bf16 == 1)
        return launch_projection(input, weight, input_scale, weight_scale,
            static_cast<__nv_bfloat16*>(output), rows, columns, inner,
            combined_scales, prefill_kernel, receipt, stream);
    return cudaErrorInvalidValue;
}

extern "C" int tau_launch_fp8_decode(
    const void* input, const void* weight, const float* input_scale,
    const float* weight_scale, void* output, int output_bf16, int columns,
    int inner, int combined_scales, int profile, uint32_t* receipt, void* stream) {
    if (output_bf16 == 0)
        return launch_decode(input, weight, input_scale, weight_scale,
            static_cast<float*>(output), columns, inner, combined_scales,
            profile, receipt, stream);
    if (output_bf16 == 1)
        return launch_decode(input, weight, input_scale, weight_scale,
            static_cast<__nv_bfloat16*>(output), columns, inner, combined_scales,
            profile, receipt, stream);
    return cudaErrorInvalidValue;
}
