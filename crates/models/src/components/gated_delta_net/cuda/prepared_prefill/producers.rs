//! Prepends convolution and gate production for retained prefill recurrence.

use super::super::{supports_mixed_prefill, supports_reference_convolution};
use crate::components::PreparedProgram;
use candle::{DType, Result, Tensor};

/// Borrowed gate sources during preparation. The recorder retains cloned tensor
/// handles before this value expires, keeping all inputs alive through replay.
#[derive(Clone, Copy)]
pub(super) enum GdnGates<'a> {
    Prepared([&'a Tensor; 2]),
    LegacyPrepared {
        gates: [&'a Tensor; 2],
        panel: Option<&'a Tensor>,
    },
    Projected([&'a Tensor; 3]),
}

/// Checked gate-source metadata retained by one prepared launch closure. It
/// selects the matching native ABI during warm-up/capture; replay runs GPU nodes
/// directly. Mutable data stays in caller-owned tensors, never in this selector.
#[derive(Clone, Copy)]
enum GdnGatePlan {
    Prepared,
    LegacyPrepared { aligned: bool },
    Projected { stride: i64, bias_bf16: i32 },
}

impl PreparedProgram {
    /// Convolves raw projected Q/K/V using the selected model precision.
    pub fn gdn_convolution(
        &mut self,
        input: &Tensor,
        history: &Tensor,
        weight: &Tensor,
        bf16_products: bool,
    ) -> Result<Tensor> {
        if !supports_reference_convolution(input, history, weight) {
            candle::bail!("unsupported prepared convolution storage")
        }
        let (_, channels, tokens) = input.dims3()?;
        let (xs, hs) = (input.stride().to_vec(), history.stride().to_vec());
        let mode = if bf16_products {
            tau_cuda_kernels::Bf16GdnConvolution::ReferenceSilu
        } else {
            tau_cuda_kernels::Bf16GdnConvolution::Silu
        };
        let output = self.buffer((1, tokens, channels))?;
        self.enqueue_into(
            output,
            &[input, history, weight],
            Box::new(move |p, out, device| {
                // SAFETY: Component construction checks four-tap history and views.
                unsafe {
                    tau_cuda_kernels::launch_bf16_gdn_prefill_convolution(
                        p[0] as *const _,
                        p[1] as *const _,
                        p[2] as *const _,
                        out as *mut _,
                        channels as i32,
                        tokens as i32,
                        xs[1] as i64,
                        xs[2] as i64,
                        hs[1] as i64,
                        hs[2] as i64,
                        device.cuda_stream().cu_stream().cast(),
                        mode,
                        true,
                    )
                }
                .map_err(candle::Error::wrap)
            }),
        )?
        .transpose(1, 2)
    }

    /// Filters projected rows and normalizes each key head once, consuming
    /// already prepared alpha/beta with either normalized-Q/K storage policy.
    /// gates contains [alpha, beta]; both remain immutable during execution.
    pub fn gdn_convolution_prepare(
        &mut self,
        input: &Tensor,
        history: &Tensor,
        weight: &Tensor,
        gates: [&Tensor; 2],
        heads: (usize, usize),
        round: bool,
    ) -> Result<Tensor> {
        self.projected_gdn(
            input,
            history,
            weight,
            GdnGates::Prepared(gates),
            heads,
            round,
        )
    }

    /// Preserves ordinary BF16 convolution and SiLU rounding while building the
    /// grouped FP32 recurrence input. The existing gates stay read-only.
    pub fn gdn_legacy_convolution_prepare(
        &mut self,
        input: &Tensor,
        history: &Tensor,
        weight: &Tensor,
        gates: [&Tensor; 2],
        heads: (usize, usize),
        round: bool,
    ) -> Result<Tensor> {
        self.projected_gdn(
            input,
            history,
            weight,
            GdnGates::LegacyPrepared { gates, panel: None },
            heads,
            round,
        )
    }

    /// Uses the reference FP32 gate expressions and BF16 beta round directly
    /// from a packed B/A projection, avoiding separate gate tensor operations.
    /// gates contains [ba, dt_bias, a_log], retained with the recorded operation.
    pub fn gdn_projected_gates(
        &mut self,
        input: &Tensor,
        history: &Tensor,
        weight: &Tensor,
        gates: [&Tensor; 3],
        heads: (usize, usize),
        round: bool,
    ) -> Result<Tensor> {
        self.projected_gdn(
            input,
            history,
            weight,
            GdnGates::Projected(gates),
            heads,
            round,
        )
    }

    /// Shares geometry validation and packed-output reservation for both gate
    /// sources. The recorded plan owns all input tensors through graph lifetime;
    /// native launch selection is fixed here and performs no device queries.
    pub(super) fn projected_gdn(
        &mut self,
        input: &Tensor,
        history: &Tensor,
        weight: &Tensor,
        gates: GdnGates<'_>,
        heads: (usize, usize),
        round: bool,
    ) -> Result<Tensor> {
        let (key_heads, value_heads) = heads;
        let mixed = input.transpose(1, 2)?;
        let tokens = mixed.dim(1)?;
        if !supports_reference_convolution(input, history, weight)
            || !supports_mixed_prefill(&mixed, key_heads, value_heads)
            || input.stride()[1] != 1
            || !history.is_contiguous()
            || !weight.is_contiguous()
        {
            candle::bail!("unsupported projected GDN prefill storage")
        }
        let mut inputs = vec![input, history, weight];
        let panel = match gates {
            GdnGates::LegacyPrepared { panel, .. } => panel,
            _ => None,
        };
        let plan = match gates {
            GdnGates::Prepared([alpha, beta])
            | GdnGates::LegacyPrepared {
                gates: [alpha, beta],
                ..
            } => {
                if alpha.dtype() != DType::F32
                    || beta.dtype() != DType::BF16
                    || alpha.dims() != [1, tokens, value_heads]
                    || beta.dims() != alpha.dims()
                    || !alpha.is_contiguous()
                    || !beta.is_contiguous()
                {
                    candle::bail!("unsupported prepared GDN gates")
                }
                inputs.extend([alpha, beta]);
                if matches!(gates, GdnGates::LegacyPrepared { .. }) {
                    GdnGatePlan::LegacyPrepared {
                        aligned: panel.is_some(),
                    }
                } else {
                    GdnGatePlan::Prepared
                }
            }
            GdnGates::Projected([ba, bias, a_log]) => {
                if ba.dtype() != DType::BF16
                    || ba.dims() != [1, tokens, value_heads * 2]
                    || ba.stride()[2] != 1
                    || ba.stride()[1] < value_heads * 2
                    || !matches!(bias.dtype(), DType::BF16 | DType::F32)
                    || bias.dims() != [value_heads]
                    || !bias.is_contiguous()
                    || a_log.dtype() != DType::F32
                    || a_log.dims() != [value_heads]
                    || !a_log.is_contiguous()
                {
                    candle::bail!("unsupported projected GDN gate weights/layout")
                }
                let stride =
                    i64::try_from(ba.stride()[1]).map_err(candle::Error::wrap)?;
                let bias_bf16 = i32::from(bias.dtype() == DType::BF16);
                inputs.extend([ba, bias, a_log]);
                GdnGatePlan::Projected { stride, bias_bf16 }
            }
        };
        if inputs
            .iter()
            .any(|value| !input.device().same_device(value.device()))
        {
            candle::bail!("projected GDN operands must share one CUDA device")
        }
        let stride = input.stride()[2] as i64;
        let output = match panel {
            Some(packed) => packed.clone(),
            None => self.buffer_dtype((1, tokens, value_heads, 386), DType::F32)?,
        };
        self.enqueue_into(
            output,
            &inputs,
            Box::new(move |p, out, device| {
                let stream = device.cuda_stream().cu_stream().cast();
                // SAFETY: Checked bounded BF16 projections/history/weights, typed
                // gate inputs, shared device and disjoint reserved FP32 output.
                unsafe {
                    match plan {
                        GdnGatePlan::Prepared => {
                            tau_cuda_kernels::launch_gdn_prefill_projected(
                                p[0] as *const _,
                                p[1] as *const _,
                                p[2] as *const _,
                                p[3] as *const f32,
                                p[4] as *const _,
                                out as *mut f32,
                                tokens as i32,
                                key_heads as i32,
                                value_heads as i32,
                                stride,
                                i32::from(round),
                                stream,
                            )
                        }
                        GdnGatePlan::LegacyPrepared { aligned } => {
                            tau_cuda_kernels::launch_gdn_prefill_legacy_projected(
                                p[0] as *const _,
                                p[1] as *const _,
                                p[2] as *const _,
                                p[3] as *const f32,
                                p[4] as *const _,
                                out as *mut f32,
                                tokens as i32,
                                key_heads as i32,
                                value_heads as i32,
                                stride,
                                i32::from(round),
                                aligned,
                                stream,
                            )
                        }
                        GdnGatePlan::Projected {
                            stride: gate_stride,
                            bias_bf16,
                        } => tau_cuda_kernels::launch_gdn_prefill_projected_gates(
                            p[0] as *const _,
                            p[1] as *const _,
                            p[2] as *const _,
                            p[3] as *const _,
                            p[4] as *const _,
                            p[5] as *const f32,
                            out as *mut f32,
                            tokens as i32,
                            key_heads as i32,
                            value_heads as i32,
                            stride,
                            gate_stride,
                            i32::from(round),
                            bias_bf16,
                            stream,
                        ),
                    }
                }
                .map_err(candle::Error::wrap)
            }),
        )
    }

    /// Prepares normalized Q/K/V and gates with the eager native grouping tree.
    pub fn gdn_prepare(
        &mut self,
        mixed: &Tensor,
        alpha: &Tensor,
        beta: &Tensor,
        key_heads: usize,
        value_heads: usize,
        round: bool,
    ) -> Result<Tensor> {
        let tokens = mixed.dim(1)?;
        if !supports_mixed_prefill(mixed, key_heads, value_heads)
            || alpha.dtype() != DType::F32
            || beta.dtype() != DType::BF16
            || alpha.dims() != [1, tokens, value_heads]
            || beta.dims() != alpha.dims()
            || !alpha.is_contiguous()
            || !beta.is_contiguous()
        {
            candle::bail!("unsupported prepared GDN preparation storage")
        }
        let strides = mixed.stride().to_vec();
        let output = self.buffer_dtype((1, tokens, value_heads, 386), DType::F32)?;
        self.enqueue_into(
            output,
            &[mixed, alpha, beta],
            Box::new(move |p, out, device| {
                // SAFETY: The component validates grouped 128-wide heads/gates.
                unsafe {
                    tau_cuda_kernels::launch_gdn_prefill_prepare(
                        p[0] as *const _,
                        p[1] as *const f32,
                        p[2] as *const _,
                        out as *mut f32,
                        tokens as i32,
                        key_heads as i32,
                        value_heads as i32,
                        strides[1] as i64,
                        strides[2] as i64,
                        i32::from(round),
                        device.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(candle::Error::wrap)
            }),
        )
    }
}
