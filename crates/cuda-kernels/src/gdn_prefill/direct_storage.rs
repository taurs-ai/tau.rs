//! Cold-bound direct storage for the dense FP8 GDN prefill block.

use super::gdn_block_output_words;
use crate::{LaunchError, cuda_ffi};
use core::ffi::c_void;

/// Retains the tensor map for the prepared full-chunk recurrent output. The
/// model owns the destination on the recorded context and retains its address
/// through graph replay. Both launches reuse the validated projection strides
/// and write independently retained state slots on the caller's stream.
pub struct PreparedGdnDirect {
    state_address: usize,
    map: [u8; 128],
    raw_stride: i64,
    gate_stride: i64,
    bias_bf16: bool,
}

impl PreparedGdnDirect {
    /// Bind the fixed state destination before recording the chunk. Returns
    /// `None` when the CUDA toolkit, kernel image or driver lacks TMA support.
    ///
    /// # Safety
    /// `state` is a 16-byte-aligned, contiguous CUDA allocation containing
    /// 32×128×128 FP32 values on the current context. Its address stays valid
    /// until all recorded work completes. The supplied strides describe the BF16
    /// projection views documented by [`Self::launch`].
    pub unsafe fn new(
        state: *mut f32,
        raw_stride: i64,
        gate_stride: i64,
        bias_bf16: bool,
    ) -> Result<Option<Self>, LaunchError> {
        let mut map = [0; 128];
        // SAFETY: The caller owns the destination on the current CUDA context.
        // The native binder copies its aligned tensor map into these host bytes.
        let code = unsafe {
            cuda_ffi::tau_prepare_gdn_direct_state_map(state, map.as_mut_ptr().cast())
        };
        match code {
            0 => Ok(Some(Self {
                state_address: state as usize,
                map,
                raw_stride,
                gate_stride,
                bias_bf16,
            })),
            -1 => Ok(None),
            code => Err(LaunchError {
                code,
                kernel: "prepare GDN direct state map",
            }),
        }
    }

    /// Enqueue the grouped producer, local coefficients and compensated carry.
    /// The combined FP32 bank retains its ordinary reservation size. Readouts
    /// occupy its prefix and the mapped state is published into a different
    /// slot that the next chunk can consume without copying it.
    ///
    /// # Safety
    /// `inputs` are, in order, raw BF16 Q/K/V `[256,8192]`, incoming BF16
    /// history `[8192,4]`, BF16 convolution coefficients `[8192,4]`, BF16 B/A
    /// `[256,64]`, 32 BF16 or FP32 bias elements and 32 FP32 decay gains. The
    /// projection row strides and bias type match the bound values. Incoming
    /// and final state are disjoint compact FP32 `[32,128,128]` views. `state`
    /// is the address passed to [`Self::new`]. `output` is 32-byte aligned,
    /// disjoint from the other operands, and has room for
    /// [`gdn_block_output_words`] FP32 elements. All views live on the bound
    /// context until work on `stream` completes.
    pub unsafe fn launch(
        &self,
        inputs: [*const c_void; 6],
        initial: *const f32,
        state: *mut f32,
        output: *mut f32,
        stream: *mut c_void,
    ) -> Result<(), LaunchError> {
        if state as usize != self.state_address {
            return Err(LaunchError {
                code: -1,
                kernel: "GDN direct state address changed after preparation",
            });
        }
        let [raw, history, weights, ba, bias, gain] = inputs;
        // SAFETY: The documented views retain disjoint state and workspace.
        let code = unsafe {
            cuda_ffi::tau_launch_gdn_direct(
                raw,
                history,
                weights,
                ba,
                bias,
                gain.cast(),
                self.raw_stride,
                self.gate_stride,
                i32::from(self.bias_bf16),
                initial,
                state,
                self.map.as_ptr().cast(),
                output,
                gdn_block_output_words(),
                stream,
            )
        };
        if code == 0 {
            Ok(())
        } else {
            Err(LaunchError {
                code,
                kernel: "GDN direct prefill",
            })
        }
    }

    /// Publish the last four raw projection rows to the retained history slot.
    /// The next chunk consumes this channel-major BF16 view during convolution.
    ///
    /// # Safety
    /// `raw` has shape `[256,8192]` with adjacent features and the bound row
    /// stride. `history` is a separate, 16-byte-aligned BF16 `[8192,4]` view.
    /// Both views remain live on the bound context until the work on `stream`
    /// completes, and `history` is distinct from this chunk's incoming history.
    pub unsafe fn launch_history(
        &self,
        raw: *const c_void,
        history: *mut c_void,
        stream: *mut c_void,
    ) -> Result<(), LaunchError> {
        // SAFETY: The caller retains the bound layout and disjoint destination.
        let code = unsafe {
            cuda_ffi::tau_launch_gdn_direct_history(
                raw,
                history,
                self.raw_stride,
                stream,
            )
        };
        if code == 0 {
            Ok(())
        } else {
            Err(LaunchError {
                code,
                kernel: "GDN direct history",
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::ptr::null_mut;

    #[test]
    fn direct_state_binding_rejects_null_destination() {
        // The native binder rejects the null pointer before querying CUDA.
        let result = unsafe { PreparedGdnDirect::new(null_mut(), 8192, 64, true) };
        assert!(result.is_err());
    }
}
