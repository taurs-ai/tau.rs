//! Cold tensor-map binding and graph-safe submission for complete FP8 prefill tiles.

use super::{Fp8Output, Fp8TmaProfile, status};
use crate::{LaunchError, cuda_ffi};
use core::ffi::c_void;

/// Address-bound native prefill operation. The enclosing prepared program owns
/// the encoded activation and weight buffers for the lifetime of the maps.
/// Quantization rewrites activation contents at the same address before each
/// enqueue. Graph replay uses the captured map values directly.
pub struct PreparedFp8Tma {
    profile: Fp8TmaProfile,
    // Native code encodes and reads these opaque bytes with CUDA's own type.
    maps: Box<[u8; 256]>,
}

impl PreparedFp8Tma {
    /// Bind the two tensor maps and configure shared memory before capture.
    /// The selected profile requires the tensor-map ABI and its launch image.
    ///
    /// # Safety
    /// The caller makes the operand context current and supplies aligned,
    /// contiguous E4M3 allocations of the profile's M×K and N×K shapes. The
    /// addresses must stay valid and fixed through the last enqueued use.
    pub unsafe fn prepare(
        profile: Fp8TmaProfile,
        input: *const c_void,
        weight: *const c_void,
    ) -> Result<Self, LaunchError> {
        let mut maps = Box::new([0; 256]);
        // SAFETY: The caller owns the bound allocations. Native code fills the
        // storage with the two native descriptors on the current context.
        let code = unsafe {
            cuda_ffi::tau_prepare_fp8_tma(
                i32::from(profile.slot),
                input,
                weight,
                maps.as_mut_ptr().cast(),
            )
        };
        status(
            code,
            "selected FP8 prefill tensor-map preparation (select an explicit non-TMA FP8 prefill profile for ordinary GEMM)",
        )?;
        Ok(Self { profile, maps })
    }

    /// Enqueue with the prepared addresses and the caller's output precision.
    ///
    /// # Safety
    /// The mapped allocations must still have the same shape and addresses.
    /// Scale buffers cover M×(K/128) and ceil(N/128)×(K/128). The aligned
    /// destination covers M×N output elements and is disjoint from the inputs.
    /// Buffers and stream share a CUDA context and outlive GPU work.
    pub unsafe fn enqueue(
        &self,
        input_scale: *const f32,
        weight_scale: *const f32,
        output: Fp8Output,
        combined_scales: bool,
        stream: *mut c_void,
    ) -> Result<(), LaunchError> {
        let (output, bf16) = output.parts();
        // SAFETY: The caller retains the stable allocations and typed views.
        let code = unsafe {
            cuda_ffi::tau_launch_fp8_tma(
                i32::from(self.profile.slot),
                self.maps.as_ptr().cast(),
                input_scale,
                weight_scale,
                output,
                bf16,
                i32::from(combined_scales),
                stream,
            )
        };
        status(code, "FP8 prefill TMA projection")
    }
}
