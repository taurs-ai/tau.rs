//! Native W8A8 launch contracts shared by dense and expert projection bridges.

use crate::{LaunchError, cuda_ffi};
use core::ffi::c_void;

mod prefill;
mod tma;
pub use prefill::{
    Fp8PrefillHardware, Fp8PrefillKernel, Fp8PrefillProfile, Fp8TmaOutputRole,
    Fp8TmaProfile,
};
pub use tma::PreparedFp8Tma;

/// Prepares an exact profile's native resource attributes before capture.
/// Legacy profiles need no extra setup. The caller makes the projection's CUDA
/// context current; this cold operation allocates no tensor or sequence state.
pub fn prepare_fp8_prefill(kernel: Fp8PrefillKernel) -> Result<(), LaunchError> {
    if !matches!(kernel, Fp8PrefillKernel::Configured(_)) {
        return Ok(());
    }
    // SAFETY: Only registry-backed profile codes reach the native configuration.
    let code = unsafe { cuda_ffi::tau_prepare_fp8_prefill(kernel.id()) };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "FP8 prefill resource preparation",
        })
    }
}

/// Destination storage for native FP8 projections, independent of FP32 math.
/// Model callers choose BF16 at an existing layer boundary; diagnostics and
/// expert weighting can retain FP32. BF16 pointers address raw 16-bit BF16 words.
#[derive(Clone, Copy)]
pub enum Fp8Output {
    F32(*mut f32),
    Bf16(*mut u16),
}

impl Fp8Output {
    /// Device receipts combine this bit with the unchanged kernel profile ID.
    /// It proves a BF16 store ran rather than a later conversion of FP32 output.
    pub const BF16_RECEIPT: u32 = 1 << 16;

    /// Shares one C ABI while retaining explicit destination types in Rust.
    fn parts(self) -> (*mut c_void, i32) {
        match self {
            Self::F32(pointer) => (pointer.cast(), 0),
            Self::Bf16(pointer) => (pointer.cast(), 1),
        }
    }
}

/// Single-row policy independent of the multi-row prefill tile. Auto resolves
/// once per projection from GPU and fixed N/K geometry. Explicit profiles are
/// hidden developer controls; unknown automatic geometries retain baseline.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Fp8DecodeKernel {
    Baseline = 0,
    Staged128 = 18,
    Pipeline64 = 19,
    Pipeline128 = 20,
    #[default]
    Auto = 255,
}

impl Fp8DecodeKernel {
    /// Pure construction-time dispatch shared with CPU policy tests. A geometry
    /// enters the measured table only after its numerical/timing gates pass.
    /// These SM120 full-width trained shapes cover gate/up, down, GDN and
    /// attention. Unknown GPU/shape combinations retain the original control.
    pub fn resolve(self, capability: (i32, i32), n: usize, k: usize) -> Self {
        if self != Self::Auto {
            return self;
        }
        if capability != (12, 0) {
            return Self::Baseline;
        }
        match (n, k) {
            (18432 | 8192 | 1024, 2560) | (2560, 9216 | 4096) => Self::Pipeline64,
            (12288, 2560) => Self::Pipeline128,
            (12288, 2048) => Self::Staged128,
            (512 | 1024 | 8192, 2048) | (2048, 512 | 4096) => Self::Pipeline64,
            _ => Self::Baseline,
        }
    }
}

impl std::fmt::Display for Fp8DecodeKernel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Baseline => "baseline",
            Self::Staged128 => "staged:128",
            Self::Pipeline64 => "pipeline:64",
            Self::Pipeline128 => "pipeline:128",
            Self::Auto => "auto",
        })
    }
}

impl std::str::FromStr for Fp8DecodeKernel {
    type Err = String;

    /// Reject arbitrary shapes rather than silently changing a tuning request.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "baseline" => Ok(Self::Baseline),
            "staged:128" => Ok(Self::Staged128),
            "pipeline:64" => Ok(Self::Pipeline64),
            "pipeline:128" => Ok(Self::Pipeline128),
            "auto" => Ok(Self::Auto),
            _ => Err(format!("invalid FP8 decode kernel {value:?}")),
        }
    }
}

/// Quantizes complete per-token 128-channel BF16 groups into E4M3 and F32 scales.
/// The model bridge owns short-lived activation buffers; weights are untouched.
///
/// # Safety
/// Input/output cover rows*inner BF16/E4M3 elements and scales cover rows*inner/128
/// F32 values. All arrays are disjoint on the stream device, rows/inner are positive,
/// inner%128=0 and rows*inner fits i32. Owners survive ordered stream execution.
pub unsafe fn launch_fp8_quantize(
    input: *const c_void,
    output: *mut c_void,
    scales: *mut f32,
    rows: i32,
    inner: i32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: The caller supplies the documented checked buffer/stream contract.
    let code = unsafe {
        cuda_ffi::tau_launch_fp8_quantize(input, output, scales, rows, inner, stream)
    };
    status(code, "FP8 dynamic activation quantization")
}

/// Quantizes packed BF16 gate/up rows after SiLU with the original BF16 round.
/// Prepared MLP prefill can omit the separate activation allocation/launch while
/// retaining the plain producer's FP32 scales and E4M3 conversion mathematics.
///
/// # Safety
/// Input covers [rows,2*inner] BF16, output [rows,inner] E4M3 and scales
/// [rows,inner/128] F32. Sizes fit positive i32, inner%128=0, all arrays are
/// disjoint on the stream device and owners survive ordered stream execution.
pub unsafe fn launch_fp8_quantize_silu(
    input: *const c_void,
    output: *mut c_void,
    scales: *mut f32,
    rows: i32,
    inner: i32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: The caller supplies the documented packed producer/storage contract.
    let code = unsafe {
        cuda_ffi::tau_launch_fp8_quantize_silu(
            input, output, scales, rows, inner, stream,
        )
    };
    status(code, "FP8 SiLU activation quantization")
}

/// Projects native E4M3 rows/weights using FP32 block-scaled MMA accumulators.
/// Output selects FP32 or BF16 storage; math stays FP32 with the same scale order.
/// Six-word receipts prove dimensions, kernel profile and output storage.
/// Configured profiles require prepare_fp8_prefill on the current CUDA context
/// before warmup/capture; enqueue never changes function resource attributes.
///
/// # Safety
/// X/W cover [rows,inner]/[columns,inner] E4M3 elements. FP32 scales cover
/// [rows,inner/128]/[ceil(columns/128),inner/128], output covers rows*columns
/// values of its selected storage type.
/// Dimensions/products fit positive i32, inner%128=0, all outputs are disjoint,
/// receipt is null or covers six u32 words, and all owners survive stream use.
/// The prefill request is resolved to an exact profile before this native enqueue.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_fp8_projection(
    input: *const c_void,
    weight: *const c_void,
    input_scale: *const f32,
    weight_scale: *const f32,
    output: Fp8Output,
    rows: i32,
    columns: i32,
    inner: i32,
    combined_scales: bool,
    prefill_kernel: Fp8PrefillKernel,
    receipt: *mut u32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    let (output, output_bf16) = output.parts();
    // SAFETY: The model bridge validates the documented typed views and lifetimes.
    let code = unsafe {
        cuda_ffi::tau_launch_fp8_projection(
            input,
            weight,
            input_scale,
            weight_scale,
            output,
            output_bf16,
            rows,
            columns,
            inner,
            i32::from(combined_scales),
            prefill_kernel.id(),
            receipt,
            stream,
        )
    };
    status(code, "FP8 block-scaled projection")
}

/// Projects one encoded row into selected storage with FP32 math. The caller resolves
/// Auto before enqueue; it is not a native launch mode.
///
/// # Safety
/// Input/weights cover [1,inner]/[columns,inner] E4M3 values; weights are 16-byte
/// aligned and input four-byte aligned. FP32 scales cover [inner/128] and
/// [ceil(columns/128),inner/128]. Output covers columns disjoint values of the selected type;
/// receipt is null or six u32 words. Positive dimensions/products fit i32,
/// inner%128=0, and guarded owners survive execution on the supplied stream.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_fp8_decode(
    input: *const c_void,
    weight: *const c_void,
    input_scale: *const f32,
    weight_scale: *const f32,
    output: Fp8Output,
    columns: i32,
    inner: i32,
    combined_scales: bool,
    kernel: Fp8DecodeKernel,
    receipt: *mut u32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    let (output, output_bf16) = output.parts();
    // SAFETY: The common bridge validates storage, placement and lifetimes.
    let code = unsafe {
        cuda_ffi::tau_launch_fp8_decode(
            input,
            weight,
            input_scale,
            weight_scale,
            output,
            output_bf16,
            columns,
            inner,
            i32::from(combined_scales),
            kernel as i32,
            receipt,
            stream,
        )
    };
    status(code, "FP8 single-row projection")
}

/// Keeps native launch failures at the named primitive boundary for callers.
fn status(code: i32, kernel: &'static str) -> Result<(), LaunchError> {
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError { code, kernel })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Default policy is shape/device-qualified, while explicit controls retain
    /// their identity for reproducible target-GPU tests and rollback.
    #[test]
    fn decode_policy_resolves_only_qualified_shapes_and_preserves_overrides() {
        assert_eq!(Fp8DecodeKernel::default(), Fp8DecodeKernel::Auto);
        for (n, k, expected) in [
            (18432, 2560, Fp8DecodeKernel::Pipeline64),
            (8192, 2560, Fp8DecodeKernel::Pipeline64),
            (1024, 2560, Fp8DecodeKernel::Pipeline64),
            (2560, 9216, Fp8DecodeKernel::Pipeline64),
            (2560, 4096, Fp8DecodeKernel::Pipeline64),
            (12288, 2560, Fp8DecodeKernel::Pipeline128),
            (12288, 2048, Fp8DecodeKernel::Staged128),
            (512, 2048, Fp8DecodeKernel::Pipeline64),
            (1024, 2048, Fp8DecodeKernel::Pipeline64),
            (8192, 2048, Fp8DecodeKernel::Pipeline64),
            (2048, 512, Fp8DecodeKernel::Pipeline64),
            (2048, 4096, Fp8DecodeKernel::Pipeline64),
        ] {
            assert_eq!(Fp8DecodeKernel::Auto.resolve((12, 0), n, k), expected);
            for gpu in [(9, 0), (10, 0), (10, 3)] {
                assert_eq!(
                    Fp8DecodeKernel::Auto.resolve(gpu, n, k),
                    Fp8DecodeKernel::Baseline
                );
            }
        }
        assert_eq!(
            Fp8DecodeKernel::Auto.resolve((12, 0), 2048, 1536),
            Fp8DecodeKernel::Baseline
        );
        for profile in [
            Fp8DecodeKernel::Baseline,
            Fp8DecodeKernel::Auto,
            Fp8DecodeKernel::Staged128,
            Fp8DecodeKernel::Pipeline64,
            Fp8DecodeKernel::Pipeline128,
        ] {
            assert_eq!(
                profile.to_string().parse::<Fp8DecodeKernel>().unwrap(),
                profile
            );
        }
        assert_eq!(
            Fp8DecodeKernel::Staged128.resolve((9, 0), 2048, 512),
            Fp8DecodeKernel::Staged128
        );
        assert!("pipeline:256".parse::<Fp8DecodeKernel>().is_err());
    }
}
