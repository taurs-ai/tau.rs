//! Rust launch wrappers and safety contracts for GDN's prefill stages.
//!
//! Prefill processes known prompt tokens before one-token decode begins. These
//! wrappers prepare recurrence inputs, advance memory across the chunk, and gate
//! the resulting activations. All native C ABI declarations live in `cuda_ffi.rs`;
//! this module documents the caller's buffer contracts and converts native status
//! codes to Rust `Result` values. Candle owns the buffers and CUDA stream.

use crate::{LaunchError, cuda_ffi};
use core::ffi::c_void;

mod direct_storage;
pub use direct_storage::PreparedGdnDirect;

/// Construction-time recurrence policy for GDN prefill. Model builders retain the
/// request, resolve Auto against qualified hardware/geometry, and record one exact
/// layout in eager/prepared launches. Decode and other prefill operators have
/// independent policies; graph replay performs no tuning or property queries.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum GdnPrefillWarps {
    One = 1,
    Two = 2,
    Four = 4,
    Eight = 8,
    #[default]
    Auto = 0,
}

impl std::fmt::Display for GdnPrefillWarps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Auto => "auto",
            Self::One => "1",
            Self::Two => "2",
            Self::Four => "4",
            Self::Eight => "8",
        })
    }
}

impl std::str::FromStr for GdnPrefillWarps {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "1" => Ok(Self::One),
            "2" => Ok(Self::Two),
            "4" => Ok(Self::Four),
            "8" => Ok(Self::Eight),
            _ => Err(format!(
                "invalid GDN prefill warps {value:?}; expected auto, 1, 2, 4 or 8"
            )),
        }
    }
}

/// Gate source for a fixed 256-token block launch. The eager owner already
/// has original FP32 log decay. Prepared prefill can derive the same values
/// from its immutable projection and sensitive weights during input packing.
pub enum GdnBlockGates {
    Logs(*const f32),
    Projected {
        ba: *const c_void,
        bias: *const c_void,
        gain: *const f32,
        stride: i32,
        bf16_bias: bool,
    },
}

/// Words in the combined readout, final-state and workspace allocation.
/// Both eager and graph recorders reserve one slot before enqueue or capture.
pub fn gdn_block_output_words() -> usize {
    // SAFETY: The native function returns a compile-time size without device access.
    (256 + 128) * 32 * 128 + unsafe { cuda_ffi::tau_gdn_block_workspace_words() }
}

/// Returns the number of FP32 words reserved as scratch for one full BF16
/// prefill chunk. Eager and graph callers allocate the scratch before enqueue.
pub fn bf16_gdn_b64_scratch_words() -> usize {
    // SAFETY: The fixed geometry query is a host-only size calculation.
    unsafe { cuda_ffi::tau_bf16_gdn_block_workspace_bytes(256, 32) }.div_ceil(4)
}

/// Enqueues fixed B64 BF16 prefill in the caller's CUDA stream.
///
/// # Safety
/// All buffers must be disjoint, on the same device, and live until the stream
/// completes. `packed` is contiguous FP32 `[256, 32, 386]` with scaled Q and
/// normalized K shared by adjacent pairs of value heads, and `log_decay` is
/// contiguous FP32 `[256, 32]`. The aligned `initial` and `output` pointers
/// have FP32 storage for `[32, 128, 128]` K,V state and `[256, 32, 128]`
/// readout followed by K,V state, respectively. `scratch` is 32-byte aligned
/// and holds `bf16_gdn_b64_scratch_words()` FP32 words. The scratch may be
/// uninitialized. Callers must select qualified device and model geometry.
pub unsafe fn launch_bf16_gdn_b64(
    packed: *const f32,
    log_decay: *const f32,
    initial: *const f32,
    output: *mut f32,
    scratch: *mut c_void,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: The caller guarantees the documented buffers and stream.
    let code = unsafe {
        cuda_ffi::tau_launch_bf16_gdn_block(
            packed, log_decay, initial, output, scratch, 256, 32, stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            kernel: "bf16_gdn_b64",
            code,
        })
    }
}

/// Runs B64 with a separate readout and an in-place recurrent state.
///
/// # Safety
/// The caller supplies the same aligned geometry and stream as the ordinary
/// B64 launcher. The FP32 readout has only [256, 32, 128] elements. State is
/// writable [32, 128, 128] storage, initially populated, and disjoint from all
/// other operands. All buffers live until the stream completes.
pub unsafe fn launch_bf16_gdn_b64_inplace(
    packed: *const f32,
    log_decay: *const f32,
    state: *mut f32,
    readout: *mut f32,
    scratch: *mut c_void,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    let code = unsafe {
        cuda_ffi::tau_launch_bf16_gdn_block_inplace(
            packed, log_decay, state, readout, scratch, stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            kernel: "bf16_gdn_b64_inplace",
            code,
        })
    }
}

/// Enqueues the compensated GDN recurrence into caller-owned FP32 storage.
///
/// # Safety
/// The batch-one inputs must be contiguous [256,32,386] and [32,128,128].
/// The prepared pack contains BF16-representable Q/K/V; Q is scaled by
/// 1/sqrt(128), and each adjacent pair of value heads shares one Q/K head.
/// The caller selects a qualified GPU/geometry before capture. State uses K,V axes.
/// Logs have shape [256,32]; projected BF16 B/A has 64 columns and the given
/// row stride, bias and gain have 32 elements at their declared types.
/// The 32-byte-aligned destination holds at least gdn_block_output_words()
/// floats, is disjoint from all inputs, and lives on their stream until completion.
pub unsafe fn launch_gdn_block(
    packed: *const f32,
    initial: *const f32,
    gates: GdnBlockGates,
    output: *mut f32,
    words: usize,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    use std::ptr::null;
    let (logs, ba, bias, gain, stride, bf16) = match gates {
        GdnBlockGates::Logs(logs) => (logs, null(), null(), null(), 0, false),
        GdnBlockGates::Projected {
            ba,
            bias,
            gain,
            stride,
            bf16_bias,
        } => (null(), ba, bias, gain, stride, bf16_bias),
    };
    // SAFETY: The caller guarantees the documented typed storage and stream.
    let code = unsafe {
        cuda_ffi::tau_launch_gdn_block(
            packed,
            initial,
            logs,
            ba,
            bias,
            gain,
            stride,
            i32::from(bf16),
            output,
            words,
            stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "compensated GDN prefill",
        })
    }
}

/// Launches an exact GDN prefill layout into the existing packed destination.
/// Selection is resolved before execution; Auto here is a construction error.
///
/// # Safety
/// The buffers, positive dimensions, products and stream obey
/// launch_gdn_prefill_recurrence's contract. The caller retains immutable packed
/// input/state and disjoint output through ordered execution.
pub unsafe fn launch_gdn_prefill_recurrence_warps(
    input: *const f32,
    initial: *const f32,
    output: *mut f32,
    tokens: i32,
    heads: i32,
    warps: GdnPrefillWarps,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    if warps == GdnPrefillWarps::Auto {
        return Err(LaunchError {
            code: -1,
            kernel: "unresolved GDN prefill warps",
        });
    }
    // SAFETY: The caller proves the documented recurrence storage/stream contract.
    let code = unsafe {
        cuda_ffi::tau_launch_gdn_prefill_recurrence_warps(
            input,
            initial,
            output,
            tokens,
            heads,
            warps as i32,
            stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "GDN prefill recurrence warps",
        })
    }
}

/// Retains the Q/K and V/gate tensor maps for the ordered BF16 prefill
/// recurrence. The program also retains the packed tensor on its recording
/// context so eager launches and CUDA graph replays use the same address.
pub struct PreparedGdnPanel {
    input_address: usize,
    maps: [u8; 256],
}

impl PreparedGdnPanel {
    /// Binds the packed input before recording the recurrence. Returns `None`
    /// when the CUDA toolkit, launch image or driver lacks TMA support.
    ///
    /// # Safety
    /// The calling thread has bound the CUDA context. The input is a
    /// 16-byte-aligned contiguous FP32 `[256,32,388]` allocation on that
    /// context. Keep its address valid until all recorded work completes.
    pub unsafe fn prepare(input: *const f32) -> Result<Option<Self>, LaunchError> {
        let mut maps = [0; 256];
        // SAFETY: The caller supplies the active context and a checked packed view.
        // The native binder copies its aligned maps into this host byte array.
        let code = unsafe {
            cuda_ffi::tau_prepare_gdn_prefill_panel(input, maps.as_mut_ptr().cast())
        };
        match code {
            0 => Ok(Some(Self {
                input_address: input as usize,
                maps,
            })),
            -1 => Ok(None),
            code => Err(LaunchError {
                code,
                kernel: "prepare ordered GDN recurrence panel",
            }),
        }
    }

    /// Advances the ordered FP32 recurrence using the bound TMA panels.
    ///
    /// # Safety
    /// Inputs and stream satisfy launch_gdn_prefill_recurrence's contract
    /// with the fixed prepared geometry. The packed pointer equals the bound
    /// address and holds 388 words per head including initialized padding.
    pub unsafe fn launch(
        &self,
        input: *const f32,
        initial: *const f32,
        output: *mut f32,
        stream: *mut c_void,
    ) -> Result<(), LaunchError> {
        if input as usize != self.input_address {
            return Err(LaunchError {
                code: -1,
                kernel: "GDN panel input address changed after preparation",
            });
        }
        // SAFETY: The caller keeps all ordered input and output views alive.
        let code = unsafe {
            cuda_ffi::tau_launch_gdn_prefill_panel(
                self.maps.as_ptr().cast(),
                initial,
                output,
                stream,
            )
        };
        if code == 0 {
            Ok(())
        } else {
            Err(LaunchError {
                code,
                kernel: "ordered GDN recurrence panel",
            })
        }
    }
}

/// Prepares FP8 prefill directly from raw QKV/B/A projections and gate weights.
/// The caller publishes raw history separately; this function mutates no inputs.
///
/// # Safety
/// Input/history/weight/output have launch_gdn_prefill_projected's contracts.
/// BA is a bounded BF16 [1,tokens,2*value_heads] view, contiguous along features,
/// with supplied gate_stride. dt_bias is contiguous BF16/F32 [value_heads],
/// selected by bias_bf16=1/0; a_log is contiguous FP32 [value_heads]. Shapes and
/// strides fit the native indices and every buffer remains live on stream's
/// device. Gate arithmetic uses reference precision, including BF16 beta storage.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_gdn_prefill_projected_gates(
    input: *const c_void,
    history: *const c_void,
    weight: *const c_void,
    ba: *const c_void,
    dt_bias: *const c_void,
    a_log: *const f32,
    output: *mut f32,
    tokens: i32,
    key_heads: i32,
    value_heads: i32,
    token_stride: i64,
    gate_stride: i64,
    round_normalized: i32,
    bias_bf16: i32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: The prepared builder validates all dimensions, layouts and devices.
    let code = unsafe {
        cuda_ffi::tau_launch_gdn_prefill_projected_gates(
            input,
            history,
            weight,
            ba,
            dt_bias,
            a_log,
            output,
            tokens,
            key_heads,
            value_heads,
            token_stride,
            gate_stride,
            round_normalized,
            bias_bf16,
            stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "GDN projected prefill gates",
        })
    }
}

/// Filters raw projected Q/K/V and reuses normalized Q/K across grouped heads.
/// The packed output feeds the existing FP32 recurrence in prepared FP8 prefill.
///
/// # Safety
/// Input is a bounded BF16 [1,tokens,channels] view, contiguous along channels,
/// with channels=(2*key_heads+value_heads)*128 and the supplied token stride.
/// History is packed BF16 [channels,4], weights packed BF16 [channels,1,4].
/// Alpha is packed FP32 [tokens,value_heads], beta is packed BF16 of that shape.
/// Output is disjoint FP32 [tokens,value_heads,386]. Positive products fit i32;
/// tokens>1, value_heads is divisible by key_heads, and round_normalized is 0/1.
/// All buffers remain live on the supplied stream's device through completion.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_gdn_prefill_projected(
    input: *const c_void,
    history: *const c_void,
    weight: *const c_void,
    alpha: *const f32,
    beta: *const c_void,
    output: *mut f32,
    tokens: i32,
    key_heads: i32,
    value_heads: i32,
    token_stride: i64,
    round_normalized: i32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: The component and prepared adapter prove the declared contracts.
    let code = unsafe {
        cuda_ffi::tau_launch_gdn_prefill_projected(
            input,
            history,
            weight,
            alpha,
            beta,
            output,
            tokens,
            key_heads,
            value_heads,
            token_stride,
            round_normalized,
            stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "GDN projected prefill preparation",
        })
    }
}

/// Filters raw projected Q/K/V and reuses normalized Q/K across grouped heads.
/// The packed output feeds the existing FP32 recurrence in ordinary BF16 prefill.
///
/// # Safety
/// Input is a bounded BF16 [1,tokens,channels] view, contiguous along channels,
/// with channels=(2*key_heads+value_heads)*128 and the supplied token stride.
/// History is packed BF16 [channels,4], weights packed BF16 [channels,1,4].
/// Alpha is packed FP32 [tokens,value_heads], beta is packed BF16 of that shape.
/// Output is disjoint FP32 [tokens,value_heads,386]. `aligned` selects the
/// 388-word TMA input record, including two initialized padding words.
/// Positive products fit i32.
/// tokens>1, value_heads is divisible by key_heads, and round_normalized is 0/1.
/// All buffers remain live on the supplied stream's device through completion.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_gdn_prefill_legacy_projected(
    input: *const c_void,
    history: *const c_void,
    weight: *const c_void,
    alpha: *const f32,
    beta: *const c_void,
    output: *mut f32,
    tokens: i32,
    key_heads: i32,
    value_heads: i32,
    token_stride: i64,
    round_normalized: i32,
    aligned: bool,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: The component and prepared adapter prove the declared contracts.
    let code = unsafe {
        cuda_ffi::tau_launch_gdn_prefill_legacy_projected(
            input,
            history,
            weight,
            alpha,
            beta,
            output,
            tokens,
            key_heads,
            value_heads,
            token_stride,
            round_normalized,
            i32::from(aligned),
            stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "GDN legacy projected prefill preparation",
        })
    }
}

/// Applies BF16 rounding, FP32 RMSNorm and SiLU gating to all prefill rows.
///
/// # Safety
/// Input is contiguous FP32 [rows,128], gate BF16 [rows,128], weight BF16/F32 [128].
/// Output is disjoint BF16 [rows,128]. rows>0 fits i32; epsilon is finite/positive.
/// weight_bf16 selects BF16 (1) or FP32 (0) gain reads.
/// Storage belongs to stream's device and remains alive through execution.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_gdn_prefill_norm(
    input: *const f32,
    gate: *const c_void,
    weight: *const c_void,
    output: *mut c_void,
    rows: i32,
    epsilon: f32,
    weight_bf16: i32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: The caller upholds the documented tensor and stream contract.
    let code = unsafe {
        cuda_ffi::tau_launch_gdn_prefill_norm(
            input,
            gate,
            weight,
            output,
            rows,
            epsilon,
            weight_bf16,
            stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "GDN prefill gated norm",
        })
    }
}

/// Launches the block-wide strided-Z prefill norm for qualification.
/// A block processes one head row directly from the packed QKVZ gate view.
///
/// # Safety
/// Input is contiguous FP32 [rows,128] and output is disjoint BF16 [rows,128].
/// Z points to the first gate feature, with contiguous heads within each token
/// and `gate_token_stride` BF16 elements between tokens. The views fit in their
/// allocations. Rows and value heads are positive and rows is a multiple of
/// value heads. Epsilon is finite and positive. The 128-element gain is BF16
/// when `weight_bf16` is 1 and FP32 when it is 0. All storage belongs to the
/// stream's device and stays alive through execution.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_gdn_prefill_norm_strided_z(
    input: *const f32,
    gate: *const c_void,
    weight: *const c_void,
    output: *mut c_void,
    rows: i32,
    epsilon: f32,
    weight_bf16: i32,
    value_heads: i32,
    gate_token_stride: i32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: The caller upholds the documented tensor and stream contract.
    let code = unsafe {
        cuda_ffi::tau_launch_gdn_prefill_norm_strided_z(
            input,
            gate,
            weight,
            output,
            rows,
            epsilon,
            weight_bf16,
            value_heads,
            gate_token_stride,
            stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "GDN prefill strided Z norm",
        })
    }
}

/// Launches BF16 strided-Z prefill gated norm with one warp per head row.
/// Prepared GDN records it between recurrence readout and output projection.
///
/// # Safety
/// Input is contiguous FP32 [rows,128] and output is disjoint BF16 [rows,128].
/// Z points to the first gate feature, with contiguous heads within each token
/// and `gate_token_stride` BF16 elements between tokens. The views fit in their
/// allocations. Rows and value heads are positive and rows is a multiple of
/// value heads. Epsilon is finite and positive. The 128-element gain is BF16
/// when `weight_bf16` is 1 and FP32 when it is 0. All storage belongs to the
/// stream's device and stays alive through execution.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_gdn_prefill_norm_strided_z_warp(
    input: *const f32,
    gate: *const c_void,
    weight: *const c_void,
    output: *mut c_void,
    rows: i32,
    epsilon: f32,
    weight_bf16: i32,
    value_heads: i32,
    gate_token_stride: i32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: The caller upholds the documented tensor and stream contract.
    let code = unsafe {
        cuda_ffi::tau_launch_gdn_prefill_norm_strided_z_warp(
            input,
            gate,
            weight,
            output,
            rows,
            epsilon,
            weight_bf16,
            value_heads,
            gate_token_stride,
            stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "GDN prefill strided Z warp norm",
        })
    }
}

/// Normalizes grouped Q/K and packs recurrence inputs on the caller's stream.
///
/// # Safety
/// Mixed is a bounded BF16 [1,tokens,(2*key_heads+value_heads)*128] view with
/// supplied nonnegative strides. Alpha is contiguous FP32 [1,tokens,value_heads],
/// beta is BF16 with that shape. Output is disjoint FP32 [tokens,value_heads,386].
/// Positive dimensions and products fit i32; value_heads is divisible by key_heads.
/// All storage belongs to stream's device and remains alive through execution.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_gdn_prefill_prepare(
    mixed: *const c_void,
    alpha: *const f32,
    beta: *const c_void,
    output: *mut f32,
    tokens: i32,
    key_heads: i32,
    value_heads: i32,
    token_stride: i64,
    channel_stride: i64,
    round_normalized: i32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: The caller upholds the documented tensor and stream contract.
    let code = unsafe {
        cuda_ffi::tau_launch_gdn_prefill_prepare(
            mixed,
            alpha,
            beta,
            output,
            tokens,
            key_heads,
            value_heads,
            token_stride,
            channel_stride,
            round_normalized,
            stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "GDN prefill preparation",
        })
    }
}

/// Enqueues sequential multi-token recurrence without allocation or synchronization.
///
/// # Safety
/// Input is contiguous FP32 [tokens, heads, 386], containing scaled Q, normalized
/// K, V (128 each), alpha and beta. Initial state is read-only FP32 [heads,128,128].
/// Output is disjoint FP32 [tokens*heads*128 + heads*128*128], with readout followed
/// by final state. tokens>1 and heads>0 fit i32. All buffers belong to the supplied
/// stream's device and remain alive until execution completes.
pub unsafe fn launch_gdn_prefill_recurrence(
    input: *const f32,
    initial: *const f32,
    output: *mut f32,
    tokens: i32,
    heads: i32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: The caller upholds the documented storage and stream contract.
    let code = unsafe {
        cuda_ffi::tau_launch_gdn_prefill_recurrence(
            input, initial, output, tokens, heads, stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "GDN prefill recurrence",
        })
    }
}

#[cfg(test)]
mod warp_tests {
    use super::GdnPrefillWarps;

    #[test]
    fn recurrence_warps_parse_exact_requests_and_auto() {
        for value in ["auto", "1", "2", "4", "8"] {
            assert_eq!(value.parse::<GdnPrefillWarps>().unwrap().to_string(), value);
        }
        assert_eq!(GdnPrefillWarps::default(), GdnPrefillWarps::Auto);
        for invalid in ["0", "3", "16", "AUTO", "4,32", ""] {
            assert!(invalid.parse::<GdnPrefillWarps>().is_err());
        }
    }
}

#[cfg(test)]
mod block_tests {
    use super::*;
    use core::ptr::null;

    #[test]
    fn block_workspace_is_aligned_and_rejects_invalid_destinations() {
        let words = gdn_block_output_words();
        assert!(words > (256 + 128) * 32 * 128 && (words * 4).is_multiple_of(32));
        // Each rejected combination exits before launching or dereferencing a pointer.
        let aligned = 32usize as *mut f32;
        let stream = 32usize as *mut c_void;
        for (dest, cap, logs, st) in [
            (aligned, words - 1, aligned as *const f32, stream),
            (aligned.wrapping_add(1), words, aligned, stream),
            (aligned, words, null(), stream),
            (aligned, words, aligned, core::ptr::null_mut()),
        ] {
            let status = unsafe {
                launch_gdn_block(
                    aligned,
                    aligned,
                    GdnBlockGates::Logs(logs),
                    dest,
                    cap,
                    st,
                )
            };
            assert!(status.is_err());
        }
    }
}

/// Fuses the complete-chunk GDN gated norm with the output GEMM's grouped FP8
/// quantizer, preserving the BF16 norm-output rounding before scale computation.
///
/// # Safety
/// Readout is compact FP32 [256,32,128]. Gate has 4096 BF16 columns with
/// token stride 12288. The 128-element gain is F32 or BF16 as indicated.
/// Provide disjoint U8 [256,4096] and FP32 [256,32] outputs on the same stream.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_gdn_prefill_strided_norm_quant(
    input: *const f32,
    gate: *const c_void,
    weight: *const c_void,
    encoded: *mut u8,
    scales: *mut f32,
    rows: i32,
    epsilon: f32,
    weight_bf16: i32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    let code = unsafe {
        cuda_ffi::tau_launch_gdn_prefill_strided_norm_quant(
            input,
            gate,
            weight,
            encoded,
            scales,
            rows,
            epsilon,
            weight_bf16,
            stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "GDN strided gated norm and FP8 activation quantization",
        })
    }
}
