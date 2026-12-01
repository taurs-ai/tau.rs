//! Native grouped FP8 MoE contracts, independent of tuned BF16 execution.
//!
//! Grouping schedules multiple experts' independent GEMMs in a launch. It is
//! different from fusion of consecutive operations. Prefill and decode share
//! arithmetic contracts while retaining separate scheduling and buffer owners.

use crate::{LaunchError, cuda_ffi};
use core::ffi::c_void;

/// Hidden construction-time FP8 expert execution selection. Automatic presets
/// cover only qualified GPU/geometry combinations; baseline stays available for
/// correctness controls and unsupported combinations, without allocating scratch.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Fp8MoeKernel {
    #[default]
    Auto = -1,
    Reference = 0,
    Grouped32 = 32,
    Grouped64 = 64,
    Grouped128 = 128,
}

impl Fp8MoeKernel {
    /// Resolve once while constructing a model. Explicit requests retain their
    /// exact tile; native eligibility checks reject unsupported weights/shapes.
    pub fn resolve(self, capability: (i32, i32), hidden: usize, inner: usize) -> Self {
        if self != Self::Auto {
            return self;
        }
        match (capability, hidden, inner) {
            ((12, 0), 2048, 512) => Self::Grouped64,
            _ => Self::Reference,
        }
    }
}

impl std::fmt::Display for Fp8MoeKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Auto => "auto",
            Self::Reference => "baseline",
            Self::Grouped32 => "grouped:32",
            Self::Grouped64 => "grouped:64",
            Self::Grouped128 => "grouped:128",
        })
    }
}

impl std::str::FromStr for Fp8MoeKernel {
    type Err = String;
    /// Accept compiled profiles only; explicit tuning must not silently fall back.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "baseline" => Ok(Self::Reference),
            "grouped:32" => Ok(Self::Grouped32),
            "grouped:64" => Ok(Self::Grouped64),
            "grouped:128" => Ok(Self::Grouped128),
            _ => Err(format!("invalid grouped FP8 MoE kernel {value:?}")),
        }
    }
}

/// Independent prefill/decode requests for the FP8 runner. Ordinary BF16/F32
/// construction preserves omission; these choices never modify BF16 presets.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Fp8MoeConfig {
    pub prefill: Fp8MoeKernel,
    pub decode: Fp8MoeKernel,
}

/// Checked launch packet shared with fp8_moe.cuh. The model runner owns every
/// allocation; the packet is consumed synchronously during enqueue. GPU kernels
/// receive copies of its pointer/dimension values, not a borrowed host packet.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct Fp8MoeLaunch {
    pub input: *const c_void,
    pub logits: *const c_void,
    pub gate_up: *const c_void,
    pub down: *const c_void,
    pub gate_scale: *const f32,
    pub down_scale: *const f32,
    pub quantized_input: *mut c_void,
    pub input_scale: *mut f32,
    pub quantized_down: *mut c_void,
    pub activated_scale: *mut f32,
    pub routes: *mut f32,
    pub meta: *mut i32,
    pub offsets: *mut i32,
    pub slots: *mut i32,
    pub tiles: *mut i32,
    pub projected: *mut c_void,
    pub activated: *mut c_void,
    pub contributions: *mut c_void,
    pub output: *mut c_void,
    pub receipts: *mut u32,
    pub diagnostic_down: *mut f32,
    pub tokens: i32,
    pub hidden: i32,
    pub intermediate: i32,
    pub capacity: i32,
    pub tile_n: i32,
    pub decode: i32,
}

/// Enqueue routing, grouping, FP8 projections and ordered combine. Grouped
/// means a coordinated grid of expert GEMMs, not one fused kernel for all stages.
///
/// # Safety
/// The stream device supports native E4M3 MMA (SM89 or later).
/// T/H/I/C are positive checked dimensions, H/I are multiples of 128 and >=256.
/// Input/logits are BF16 [T,H]/[T,256]; gate/down are E4M3 [256,2I,H]/[256,H,I]
/// with FP32 [256,ceil(2I/128),H/128]/[256,ceil(H/128),I/128] scales. Encoded input
/// and scales cover [T,H]/[T,H/128]; encoded activation/scales cover [C,I]/[C,I/128].
/// Routes cover F32 [T,16]; metadata/offsets cover 514/257 i32. Prefill slots/tiles
/// cover C/C/16 i32, C meets moe_prefill_capacity(T); decode uses T=1,C=8 instead.
/// Projected/activated are BF16 [C,2I]/[C,I], contributions BF16 [T*8,H], output
/// BF16 [T,H]. Receipts is null or 524 u32 (two headers and per-expert CTA counts).
/// diagnostic_down is null or F32 [T*8,H] before routing/output rounding.
/// Buffers are disjoint, correctly
/// aligned and retained on the stream device through ordered completion. Element
/// products fit i32; encoded banks remain immutable. tile_n is 32,64 or128.
pub unsafe fn launch_fp8_moe(
    packet: &Fp8MoeLaunch,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: The checked model bridge retains every documented buffer/guard.
    let code = unsafe { cuda_ffi::tau_launch_fp8_moe(packet, stream) };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "grouped FP8 MoE",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_moe_profiles_roundtrip_and_do_not_infer_unknown_defaults() {
        for p in [
            Fp8MoeKernel::Auto,
            Fp8MoeKernel::Reference,
            Fp8MoeKernel::Grouped32,
            Fp8MoeKernel::Grouped64,
            Fp8MoeKernel::Grouped128,
        ] {
            assert_eq!(p.to_string().parse::<Fp8MoeKernel>().unwrap(), p);
        }
        assert!("grouped:48".parse::<Fp8MoeKernel>().is_err());
        assert_eq!(
            Fp8MoeKernel::Auto.resolve((12, 0), 2048, 512),
            Fp8MoeKernel::Grouped64
        );
        assert_eq!(
            Fp8MoeKernel::Auto.resolve((9, 0), 2048, 512),
            Fp8MoeKernel::Reference
        );
        assert_eq!(
            Fp8MoeKernel::Auto.resolve((12, 0), 4096, 512),
            Fp8MoeKernel::Reference
        );
        assert_eq!(std::mem::size_of::<Fp8MoeLaunch>(), 192);
    }
}
