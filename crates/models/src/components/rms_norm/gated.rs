//! RMSNorm with learned gain and a separate activation gate.

use super::normalize_in_f32;
use crate::components::gated_delta_net::cuda::{
    prefill_norm_cuda, supports_prefill_norm,
};
use candle::{DType, Result as CandleResult, Tensor};
use candle_nn::Activation;

/// RMSNorm whose output is modulated by a separately supplied learned gate.
#[derive(Debug, Clone)]
pub(crate) struct GatedRmsNorm {
    weight: Tensor,
    eps: f64,
}

impl GatedRmsNorm {
    /// Supplies immutable gains and epsilon to the prepared GDN norm kernel.
    pub(in crate::components) fn prefill_parameters(&self) -> (&Tensor, f64) {
        (&self.weight, self.eps)
    }
    /// Builds the layer from an already-loaded weight shared with a CUDA runner.
    pub(crate) fn from_weight(weight: Tensor, eps: f64) -> Self {
        Self { weight, eps }
    }

    /// Exposes the loaded scale to precision-preservation tests.
    #[cfg(test)]
    pub(crate) fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// Prefill readout stays FP32 until the required BF16 rounding inside norm.
    pub(crate) fn forward_prefill(
        &self,
        xs: &Tensor,
        gate: &Tensor,
        activation: &Activation,
        optimize: bool,
    ) -> CandleResult<Tensor> {
        if optimize
            && *activation == Activation::Silu
            && supports_prefill_norm(xs, gate, &self.weight, self.eps)
        {
            return prefill_norm_cuda(xs, gate, &self.weight, self.eps);
        }
        if optimize && xs.device().is_cuda() && *activation == Activation::Silu {
            candle::bail!(
                "optimized CUDA gated RMSNorm requires compatible prefill layout"
            );
        }
        self.forward(&xs.to_dtype(gate.dtype())?, gate, activation)
    }

    /// Normalizes the input and modulates it with an activated gate.
    pub(crate) fn forward(
        &self,
        xs: &Tensor,
        gate: &Tensor,
        activation: &Activation,
    ) -> CandleResult<Tensor> {
        let dtype = xs.dtype();
        let normalized = normalize_in_f32(xs, self.eps)?
            .broadcast_mul(&self.weight.to_dtype(DType::F32)?)?;
        let gate = gate.to_dtype(DType::F32)?.apply(activation)?;
        normalized.broadcast_mul(&gate)?.to_dtype(dtype)
    }
}
