//! Bias-free gated multilayer perceptron.
//!
//! The reference path uses independent gate and up projections. The optimized
//! CUDA path concatenates their weights once during construction, evaluates one
//! larger projection, and fuses SiLU with the gating multiply. A down projection
//! maps either result back to the input width.

pub(super) mod cuda;
mod graph;
mod projection;

use crate::components::Linear;
use candle::{DType, Device, Module, Result as CandleResult, Tensor};
use candle_nn::{Activation, VarBuilder};
use graph::MlpGraph;
use projection::GateUpProjection;
use tau_cuda_kernels::SiluAndMulBf16Prefill;

/// Chooses a dense prefill vector width once for the model's CUDA device.
/// Blackwell defaults to 8-wide. Hopper keeps its scalar default and accepts
/// an explicit width for calibration on the target device.
fn select_prefill_swiglu(
    capability: Option<(i32, i32)>,
    requested: Option<&str>,
) -> Option<SiluAndMulBf16Prefill> {
    let explicit = match requested {
        Some("8") => Some(SiluAndMulBf16Prefill::Vector8),
        Some("16") => Some(SiluAndMulBf16Prefill::Vector16),
        _ => None,
    };
    match capability {
        Some((9, 0)) => explicit,
        Some((10, 0 | 3) | (11, 0) | (12, 0 | 1)) => {
            explicit.or(Some(SiluAndMulBf16Prefill::Vector8))
        }
        _ => None,
    }
}

/// Gated feed-forward weights and separate retained prefill/decode graph slots.
/// forward evaluates the projections eagerly; GraphFeedForward can instead
/// prepare fixed-slot operations or replay an eligible layer graph. Clones share
/// weights but start with empty graph slots. Startup graph tracing controls only
/// optional observations, independently of projection math and graph eligibility.
#[derive(Debug)]
pub(crate) struct Mlp {
    trace_graphs: bool,
    decode_graph: Option<MlpGraph>,
    prefill_graph: Option<MlpGraph>,
    hidden_size: usize,
    device: Device,
    dtype: DType,
    prefill_swiglu: Option<SiluAndMulBf16Prefill>,
    gate_up_projection: GateUpProjection,
    down_proj: Linear,
    activation: Activation,
}

/// Clones share immutable weights, but never share graph buffers or observations.
impl Clone for Mlp {
    fn clone(&self) -> Self {
        Self {
            trace_graphs: self.trace_graphs,
            decode_graph: None,
            prefill_graph: None,
            hidden_size: self.hidden_size,
            device: self.device.clone(),
            dtype: self.dtype,
            prefill_swiglu: self.prefill_swiglu,
            gate_up_projection: self.gate_up_projection.clone(),
            down_proj: self.down_proj.clone(),
            activation: self.activation,
        }
    }
}

impl Mlp {
    /// Resolves the dense model's SwiGLU preference before constructing its
    /// layers. The calibration setting is read once for the shared policy.
    pub(crate) fn prefill_swiglu_preference(
        device: &Device,
    ) -> Option<SiluAndMulBf16Prefill> {
        let cuda = device.as_cuda_device().ok()?;
        let capability = cuda.cuda_stream().context().compute_capability().ok();
        // TODO: replace with a hidden commandline option if we support both width 8
        // and 16.
        let requested = std::env::var("TAU_EXPERIMENT_SWIGLU_WIDTH").ok();
        select_prefill_swiglu(capability, requested.as_deref())
    }

    /// Enables the dense model's prefill preference for packed BF16 weights.
    /// Eager and prepared prefill share it, and the launcher checks live views.
    pub(crate) fn with_vectorized_bf16_prefill(
        mut self,
        preference: Option<SiluAndMulBf16Prefill>,
    ) -> Self {
        let supported = self.activation == Activation::Silu
            && self.dtype == DType::BF16
            && self.gate_up_projection.is_packed()
            && !self.gate_up_projection.is_fp8()
            && !self.down_proj.is_fp8();
        if supported {
            self.prefill_swiglu = preference;
        }
        self
    }

    /// Selects projection scale order when MoE construction creates an expert.
    /// This is called for every precision, but only FP8 has dequantization scales.
    ///
    /// Matches SGLang's routed FP8 accumulation: round the activation/weight scale
    /// product before FMA, `acc = fma(dot, round(a * w), acc)`. Dense/shared MLPs
    /// instead use `acc = fma(round(dot * a), w, acc)`, where a and w are the
    /// activation and weight dequantization scales. Both implement the same math;
    /// their FP32 rounding can differ before the eventual BF16 storage round.
    /// Keeping these orders distinct preserves the kernel compatibility contract
    /// and separates rounding differences from projection implementation errors.
    /// The choice is a numerical policy, independent of expert-routing semantics.
    ///
    /// BF16/F32 projections have no such scales and are unchanged. Routing
    /// probabilities are separate from a/w and are applied by forward_weighted.
    pub(crate) fn for_routed_expert(mut self) -> Self {
        self.gate_up_projection.use_routed_accumulation();
        self.down_proj
            .set_accumulation(super::linear::ScaleAccumulation::Combined);
        self
    }

    /// Applies per-row FP32 routing probabilities before down-output storage.
    /// Routed experts use this explicitly; ordinary dense/shared MLP forward is
    /// unchanged. The result has the original activation dtype.
    pub(crate) fn forward_weighted(
        &self,
        xs: &Tensor,
        weights: &Tensor,
    ) -> CandleResult<Tensor> {
        let (rows, _) = xs.dims2()?;
        if weights.dims() != [rows, 1]
            || weights.dtype() != DType::F32
            || !weights.device().same_device(xs.device())
        {
            candle::bail!("weighted MLP requires one FP32 weight per input row")
        }
        let gated = self
            .gate_up_projection
            .forward_fp32_accum(xs, &self.activation)?;
        #[cfg(test)]
        crate::test_support::tensor_capture::tensor("activation", &gated);
        let projected = if self.down_proj.is_fp8() {
            self.down_proj.forward_fp32(&gated)?
        } else if gated.dtype() == DType::BF16 {
            if self.gate_up_projection.is_packed() && gated.device().is_cuda() {
                super::linear::linear_bf16_fp32(&gated, self.down_proj.weight())?
            } else {
                // Independent portable reference: convert only this expert's
                // weights, rather than constructing an FP32 copy of the bank.
                gated
                    .to_dtype(DType::F32)?
                    .matmul(&self.down_proj.weight().to_dtype(DType::F32)?.t()?)?
            }
        } else {
            self.down_proj.forward(&gated)?.to_dtype(DType::F32)?
        };
        #[cfg(test)]
        crate::test_support::tensor_capture::tensor("down", &projected);
        projected.broadcast_mul(weights)?.to_dtype(xs.dtype())
    }

    /// Prepares the packed gate/up projection, SiLU product and down projection
    /// in persistent slots, without creating a nested MLP graph.
    pub(crate) fn prepare_decode_program(
        &self,
        program: &mut super::PreparedProgram,
        input: &Tensor,
    ) -> CandleResult<Tensor> {
        if !self.gate_up_projection.supports_prepared_input(input)
            || !self.down_proj.supports_prepared_weights()
        {
            candle::bail!("unsupported prepared MLP projections")
        }
        let hidden = self
            .gate_up_projection
            .prepare_decode_program(program, input)?;
        self.down_proj.prepare(program, &hidden)
    }

    /// Loads a gated MLP from its bias-free gate, up, and down projections.
    pub(crate) fn new(
        hidden_size: usize,
        intermediate_size: usize,
        activation: Activation,
        options: crate::ModelLoadOptions,
        vb: VarBuilder,
    ) -> CandleResult<Self> {
        let optimize_kernel = options.optimize_kernel();
        let fp8_weights = options.fp8_weights();
        let gate = Linear::load(
            hidden_size,
            intermediate_size,
            false,
            fp8_weights,
            options.fp8_prefill_kernel(),
            options.fp8_decode_kernel(),
            vb.pp("gate_proj"),
        )?;
        let up = Linear::load(
            hidden_size,
            intermediate_size,
            false,
            fp8_weights,
            options.fp8_prefill_kernel(),
            options.fp8_decode_kernel(),
            vb.pp("up_proj"),
        )?;
        let down = Linear::load(
            intermediate_size,
            hidden_size,
            false,
            fp8_weights,
            options.fp8_prefill_kernel(),
            options.fp8_decode_kernel(),
            vb.pp("down_proj"),
        )?;
        let gate_up_projection =
            GateUpProjection::from_projections(gate, up, activation, optimize_kernel)?;
        Self::from_parts(gate_up_projection, down, activation)
    }

    /// Centralizes MLP ownership for dense, shared and expert construction.
    /// Layout adapters provide projections; graph state always starts empty.
    fn from_parts(
        gate_up_projection: GateUpProjection,
        down: Linear,
        activation: Activation,
    ) -> CandleResult<Self> {
        Ok(Self {
            trace_graphs: false,
            decode_graph: None,
            prefill_graph: None,
            hidden_size: down.weight().dim(0)?,
            device: down.weight().device().clone(),
            dtype: down.weight().dtype(),
            prefill_swiglu: None,
            gate_up_projection,
            down_proj: down,
            activation,
        })
    }

    /// Selects separate or packed execution for individually loaded weights.
    #[cfg(test)]
    fn from_separate_weights(
        gate_proj: Tensor,
        up_proj: Tensor,
        down_proj: Tensor,
        activation: Activation,
        optimize_kernel: bool,
    ) -> CandleResult<Self> {
        let gate_up_projection = GateUpProjection::from_separate(
            gate_proj,
            up_proj,
            activation,
            optimize_kernel,
        )?;
        Self::from_parts(gate_up_projection, Linear::new(down_proj, None), activation)
    }

    /// Builds an MLP from a checkpoint tensor that already packs gate and up.
    #[cfg(test)]
    pub(crate) fn from_packed_weights(
        gate_up_proj: Tensor,
        down_proj: Tensor,
        intermediate_size: usize,
        activation: Activation,
        optimize_kernel: bool,
    ) -> CandleResult<Self> {
        let gate_up_projection = GateUpProjection::from_packed(
            gate_up_proj,
            intermediate_size,
            activation,
            optimize_kernel,
        )?;
        Self::from_parts(gate_up_projection, Linear::new(down_proj, None), activation)
    }
    /// Builds packed experts from weight/scale views shared by their bank owner.
    /// Gate/up and down reuse the same projection implementation as dense MLPs;
    /// only routing/combine and FP32 weighting remain with the expert dispatcher.
    pub(crate) fn from_packed_projections(
        gate_up: Linear,
        down: Linear,
        intermediate_size: usize,
        activation: Activation,
        optimize_kernel: bool,
    ) -> CandleResult<Self> {
        let projection = GateUpProjection::from_packed_projection(
            gate_up,
            intermediate_size,
            activation,
            optimize_kernel,
        )?;
        Self::from_parts(projection, down, activation)
    }
}

impl Module for Mlp {
    /// Applies the gated activation and projects the result back to hidden size.
    fn forward(&self, xs: &Tensor) -> CandleResult<Tensor> {
        let gated = self.gate_up_projection.forward(
            xs,
            &self.activation,
            self.prefill_swiglu,
        )?;
        #[cfg(test)]
        {
            crate::test_support::tensor_capture::tensor("activation", &gated);
            let output = gated.apply(&self.down_proj)?;
            crate::test_support::tensor_capture::tensor("down", &output);
            Ok(output)
        }
        #[cfg(not(test))]
        gated.apply(&self.down_proj)
    }
}

#[cfg(test)]
mod tests;
