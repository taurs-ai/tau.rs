//! Immutable gate/up projection layouts, packing policy and gated computation.
//!
//! Constructors accept tensors and execution policy explicitly. Forward uses only
//! the selected projection weights, input and activation; it has no Mlp or graph
//! dependency. The layer owns the final down projection and graph lifecycle.

use super::cuda;
use crate::components::Linear;
use crate::components::linear::{ScaleAccumulation, linear_bf16_fp32};
use candle::{DType, Module, Result as CandleResult, Tensor};
use candle_nn::Activation;

/// Gate/up projection layout selected when the MLP is constructed.
#[derive(Debug, Clone)]
pub(super) enum GateUpProjection {
    /// Independent checkpoint projections retained for portable reference execution.
    Separate { gate_proj: Linear, up_proj: Linear },
    /// Gate and up weights concatenated for one larger vendor-backed GEMM.
    Packed { gate_up_proj: Linear },
}

impl GateUpProjection {
    /// Selects one fused gate/up owner for native FP8 or the existing ordinary
    /// packing policy. FP8 keeps its scales and BF16 SwiGLU storage boundary.
    pub(super) fn from_projections(
        gate: Linear,
        up: Linear,
        activation: Activation,
        optimize_kernel: bool,
    ) -> CandleResult<Self> {
        if gate.is_fp8() || up.is_fp8() {
            if activation == Activation::Silu {
                return Ok(Self::Packed {
                    gate_up_proj: Linear::concatenate(&gate, &up)?,
                });
            }
            return Ok(Self::Separate {
                gate_proj: gate,
                up_proj: up,
            });
        }
        Self::from_separate(
            gate.weight().clone(),
            up.weight().clone(),
            activation,
            optimize_kernel,
        )
    }

    /// Adapts one packed expert-bank view without copying its native storage.
    /// Ordinary weights retain the existing packing policy and math boundaries.
    pub(super) fn from_packed_projection(
        projection: Linear,
        intermediate_size: usize,
        activation: Activation,
        optimize_kernel: bool,
    ) -> CandleResult<Self> {
        if projection.is_fp8() {
            if activation != Activation::Silu
                || projection.weight().dim(0)? != intermediate_size * 2
            {
                candle::bail!("native FP8 experts require packed SiLU gate/up")
            }
            return Ok(Self::Packed {
                gate_up_proj: projection,
            });
        }
        Self::from_packed(
            projection.weight().clone(),
            intermediate_size,
            activation,
            optimize_kernel,
        )
    }

    /// Propagates Mlp::for_routed_expert's scale order to both gate/up layouts.
    /// Packing must preserve this numerical policy for each projection, so layout
    /// selection cannot introduce another scale-rounding difference. The setter
    /// affects only FP8; ordinary projections have no dequantization scales.
    pub(super) fn use_routed_accumulation(&mut self) {
        let mode = ScaleAccumulation::Combined;
        match self {
            Self::Packed { gate_up_proj } => gate_up_proj.set_accumulation(mode),
            Self::Separate { gate_proj, up_proj } => {
                gate_proj.set_accumulation(mode);
                up_proj.set_accumulation(mode);
            }
        }
    }

    /// Reports native storage so graph eligibility cannot mistake BF16
    /// activations for a prepared BF16 weight implementation.
    pub(super) fn is_fp8(&self) -> bool {
        match self {
            Self::Separate { gate_proj, up_proj } => {
                gate_proj.is_fp8() || up_proj.is_fp8()
            }
            Self::Packed { gate_up_proj } => gate_up_proj.is_fp8(),
        }
    }

    /// Gives weighted expert execution an FP32 accumulator before BF16 storage.
    /// Dense forward keeps its original projection policy. Unpacked/reference
    /// layouts retain their independent activation implementation.
    pub(super) fn forward_fp32_accum(
        &self,
        xs: &Tensor,
        activation: &Activation,
    ) -> CandleResult<Tensor> {
        if let Self::Packed { gate_up_proj } = self
            && !gate_up_proj.is_fp8()
            && xs.dtype() == DType::BF16
            && xs.device().is_cuda()
        {
            let projected =
                linear_bf16_fp32(xs, gate_up_proj.weight())?.to_dtype(DType::BF16)?;
            #[cfg(test)]
            crate::test_support::tensor_capture::tensor("gate_up", &projected);
            return silu_and_mul(&projected, activation, None);
        }
        self.forward(xs, activation, None)
    }

    /// Packs separate gate/up weights once when the native SiLU contract permits;
    /// otherwise retains the two checkpoint projections for reference execution.
    pub(super) fn from_separate(
        gate_proj: Tensor,
        up_proj: Tensor,
        activation: Activation,
        optimize_kernel: bool,
    ) -> CandleResult<Self> {
        let gate_up_projection = if supports_packed_silu_weights(
            &gate_proj,
            &up_proj,
            activation,
            optimize_kernel,
        ) {
            let gate_up = Tensor::cat(&[&gate_proj, &up_proj], 0)?;
            GateUpProjection::Packed {
                gate_up_proj: Linear::new(gate_up, None),
            }
        } else {
            if optimize_kernel
                && gate_proj.device().is_cuda()
                && activation == Activation::Silu
            {
                candle::bail!(
                    "optimized CUDA MLP requires compatible gate/up weights for packed SwiGLU"
                );
            }
            GateUpProjection::Separate {
                gate_proj: Linear::new(gate_proj, None),
                up_proj: Linear::new(up_proj, None),
            }
        };
        Ok(gate_up_projection)
    }

    /// Uses an existing packed checkpoint view, or splits it into separate views
    /// when activation, device, dtype or kernel policy requires the reference path.
    pub(super) fn from_packed(
        gate_up_proj: Tensor,
        intermediate_size: usize,
        activation: Activation,
        optimize_kernel: bool,
    ) -> CandleResult<Self> {
        let use_packed = supports_packed_silu_tensor(
            &gate_up_proj,
            intermediate_size,
            activation,
            optimize_kernel,
        );
        let gate_up_projection = if use_packed {
            GateUpProjection::Packed {
                gate_up_proj: Linear::new(gate_up_proj, None),
            }
        } else {
            if optimize_kernel
                && gate_up_proj.device().is_cuda()
                && activation == Activation::Silu
            {
                candle::bail!(
                    "optimized CUDA MLP cannot use this packed gate/up layout"
                );
            }
            let gate_proj = gate_up_proj.narrow(0, 0, intermediate_size)?;
            let up_proj =
                gate_up_proj.narrow(0, intermediate_size, intermediate_size)?;
            GateUpProjection::Separate {
                gate_proj: Linear::new(gate_proj, None),
                up_proj: Linear::new(up_proj, None),
            }
        };
        Ok(gate_up_projection)
    }

    /// Records one packed gate/up projection followed by the SiLU product.
    /// Separate projections are rejected because this prepared path relies on
    /// the packed SiLU layout chosen during MLP construction.
    pub(super) fn prepare_decode_program(
        &self,
        program: &mut crate::components::PreparedProgram,
        input: &Tensor,
    ) -> CandleResult<Tensor> {
        let Self::Packed { gate_up_proj } = self else {
            candle::bail!("prepared MLP requires packed SiLU")
        };
        let projected = gate_up_proj.prepare(program, input)?;
        program.silu(&projected)
    }

    /// Reports the fixed layout selected during construction. Graph eligibility
    /// adds its own stricter dtype/device/input contract in the graph module.
    pub(super) fn is_packed(&self) -> bool {
        matches!(self, Self::Packed { .. })
    }

    /// Checks multi-token packed input without changing the decode contract.
    pub(super) fn supports_prepared_prefill(&self, input: &Tensor) -> bool {
        matches!(self, Self::Packed { gate_up_proj }
            if gate_up_proj.supports_prepared_prefill(input))
    }

    /// Registers the same packed projection and SiLU product used eagerly.
    pub(super) fn prepare_prefill_program(
        &self,
        program: &mut crate::components::PreparedProgram,
        input: &Tensor,
        prefill_swiglu: Option<tau_cuda_kernels::SiluAndMulBf16Prefill>,
    ) -> CandleResult<Tensor> {
        let projected = self.prepare_prefill_projection(program, input)?;
        program.silu_with_prefill_vector(&projected, prefill_swiglu)
    }

    /// Records the packed gate/up producer before activation. MLP prefill may
    /// give these BF16 rows directly to an accepted activation/quantization
    /// producer; other paths keep the separate SiLU operation above.
    pub(super) fn prepare_prefill_projection(
        &self,
        program: &mut crate::components::PreparedProgram,
        input: &Tensor,
    ) -> CandleResult<Tensor> {
        let Self::Packed { gate_up_proj } = self else {
            candle::bail!("prepared prefill requires packed gate/up")
        };
        gate_up_proj.prepare_prefill(program, input)
    }

    /// Checks the packed single-token projection independently of graph policy.
    /// FP8 can prepare fixed slots while its legacy layer capture stays disabled.
    pub(super) fn supports_prepared_input(&self, input: &Tensor) -> bool {
        matches!(self, Self::Packed { gate_up_proj }
            if gate_up_proj.supports_prepared_input(input))
    }

    /// Produces activated gate * up, ready for the layer's down projection.
    /// This performs ordinary tensor computation, including during graph capture.
    pub(super) fn forward(
        &self,
        xs: &Tensor,
        activation: &Activation,
        prefill_swiglu: Option<tau_cuda_kernels::SiluAndMulBf16Prefill>,
    ) -> CandleResult<Tensor> {
        let gated = match self {
            GateUpProjection::Separate { gate_proj, up_proj } => {
                let gate = gate_proj.forward(xs)?.apply(activation)?;
                let up = up_proj.forward(xs)?;
                (gate * up)?
            }
            GateUpProjection::Packed { gate_up_proj } => {
                let gate_up = gate_up_proj.forward(xs)?;
                #[cfg(test)]
                crate::test_support::tensor_capture::tensor("gate_up", &gate_up);
                silu_and_mul(&gate_up, activation, prefill_swiglu)?
            }
        };
        Ok(gated)
    }
}

/// Checks whether separate weights can enter the CUDA packed-SwiGLU path.
fn supports_packed_silu_weights(
    gate_proj: &Tensor,
    up_proj: &Tensor,
    activation: Activation,
    optimize_kernel: bool,
) -> bool {
    optimize_kernel
        && activation == Activation::Silu
        && gate_proj.device().is_cuda()
        && gate_proj.device().same_device(up_proj.device())
        && gate_proj.dtype() == up_proj.dtype()
        && matches!(gate_proj.dtype(), DType::F32 | DType::BF16)
        && gate_proj.dims() == up_proj.dims()
}

/// Checks whether an existing packed weight has the expected CUDA layout.
fn supports_packed_silu_tensor(
    gate_up_proj: &Tensor,
    intermediate_size: usize,
    activation: Activation,
    optimize_kernel: bool,
) -> bool {
    intermediate_size
        .checked_mul(2)
        .is_some_and(|packed_width| {
            optimize_kernel
                && activation == Activation::Silu
                && gate_up_proj.device().is_cuda()
                && matches!(gate_up_proj.dtype(), DType::F32 | DType::BF16)
                && gate_up_proj
                    .dims()
                    .first()
                    .is_some_and(|&width| width == packed_width)
        })
}

/// Runs the native activation for a selected CUDA packed projection.
fn silu_and_mul(
    gate_up: &Tensor,
    activation: &Activation,
    prefill_swiglu: Option<tau_cuda_kernels::SiluAndMulBf16Prefill>,
) -> CandleResult<Tensor> {
    if gate_up.device().is_cuda() {
        if *activation != Activation::Silu || !cuda::supports_silu_and_mul(gate_up) {
            candle::bail!(
                "packed CUDA SwiGLU requires the native activation input layout"
            );
        }
        return cuda::silu_and_mul_cuda(gate_up, prefill_swiglu);
    }

    silu_and_mul_reference(gate_up, activation)
}

/// Computes activation and gating from the two halves using Candle operations.
fn silu_and_mul_reference(
    gate_up: &Tensor,
    activation: &Activation,
) -> CandleResult<Tensor> {
    let last_dimension = gate_up.rank().checked_sub(1).ok_or_else(|| {
        candle::Error::Msg(
            "packed gate/up projection must have rank at least one".to_owned(),
        )
    })?;
    let packed_width = gate_up.dim(last_dimension)?;
    if packed_width == 0 || packed_width % 2 != 0 {
        candle::bail!(
            "packed gate/up projection width must be positive and even, got \
             {packed_width}"
        )
    }
    let intermediate_size = packed_width / 2;
    let gate = gate_up
        .narrow(last_dimension, 0, intermediate_size)?
        .apply(activation)?;
    let up = gate_up.narrow(last_dimension, intermediate_size, intermediate_size)?;
    gate * up
}
