//! General-purpose recurrent Gated DeltaNet token mixer.
//!
//! The implementation combines depthwise causal convolution, learned decay and
//! update gates, and a recurrent delta-rule memory matrix. Its construction depends
//! only on [`GatedDeltaNetConfig`], not on a surrounding model-family config. The
//! expected checkpoint subtree contains the canonical GDN projections and state
//! parameters (`in_proj_*`, `conv1d`, `dt_bias`, `A_log`, `norm`, and `out_proj`).
//! `A_log` and recurrent state use FP32. Norm gains follow the architecture's
//! explicit FP32-master or BF16 storage policy; their reductions remain FP32.
//! Other weights and convolution state follow the primary runtime dtype. The
//! recurrence output rounds to the activation dtype before FP32 gated RMSNorm,
//! whose result returns to that dtype for the output projection.

// Keep layer construction and execution dispatch here. Private modules own
// composed math, convolution/history and preparation for decoder-owned graphs.
mod composed;
mod config;
mod convolution;
pub(super) mod cuda;
#[cfg(test)]
pub(in crate::components) mod golden;
mod prefill;
mod prepared;

use super::rms_norm::GatedRmsNorm;
use crate::components::Linear;
use candle::{DType, Module, Result as CandleResult, Tensor, Var};
use candle_nn::{Activation, VarBuilder};
pub(crate) use config::{GatedDeltaNetConfig, GdnPrecision};
use std::sync::Once;

/// Reports the first Gated DeltaNet backend selected during model construction.
static GDN_BACKEND_LOGGED: Once = Once::new();

/// Owns one layer's immutable projections/filter/norm weights, construction-time
/// execution policy and mutable convolution/recurrent sequence state. Construction
/// resolves native prefill layouts before allocation/capture. Forward advances
/// eager state; prepared builders retain weights and separate input/output state
/// slots, then publish successful execution through the model owner. The native
/// one-token decode workspace is independent of prefill scratch and warp policy.
#[derive(Debug)]
pub(crate) struct GatedDeltaNet {
    hidden_size: usize,
    precision: GdnPrecision,
    in_proj_qkv: Linear,
    in_proj_z: Linear,
    in_proj_b: Linear,
    in_proj_a: Linear,
    conv_weight: Tensor,
    dt_bias: Tensor,
    a_log: Tensor,
    norm: GatedRmsNorm,
    out_proj: Linear,
    conv_activation: Activation,
    gate_activation: Activation,
    num_key_heads: usize,
    num_value_heads: usize,
    key_head_dim: usize,
    value_head_dim: usize,
    key_width: usize,
    value_width: usize,
    conv_width: usize,
    conv_kernel_size: usize,
    conv_state: Option<Tensor>,
    recurrent_state: Option<Tensor>,
    // Independent of the stateful decode runner: prepared prefill clones retain
    // this policy while deliberately excluding mutable native decode workspace.
    optimize_prefill: bool,
    // Construction resolves the measured GPU/head geometry once. Prepared
    // builders retain this choice; replay performs no device queries or tuning.
    fuse_projected_prefill: bool,
    legacy_bf16_producer: bool,
    flashinfer_prefill: Option<&'static tau_cuda_kernels::FlashInferGdn>,
    trace_prefill: bool,
    inplace_prefill: bool,
    register_b64_prefill: bool,
    block_prefill: bool,
    prefill_warps: crate::GdnPrefillWarps,
    reference_precision: bool,
    #[cfg(test)]
    prefill_qk_rounding_override: Option<bool>,
    packed_projections: Option<PackedGdnProjections>,
    optimized_decode: Option<cuda::GatedDeltaNetRunner>,
    optimized_state_active: bool,
}

/// Reserved incoming/outgoing state for one GDN prefill layer. The convolution pair
/// holds raw history, while the recurrent pair holds FP32 memory; separate slots keep
/// incoming values authoritative during cold warmup and graph replay.
///
/// GatedDeltaNet::new_prefill_state allocates these handles at preparation.
/// seed_reserved_prefill copies or clears the incoming slots outside capture; the
/// recorded layer reads them and writes outgoing slots. Publication occurs only after
/// the real execution succeeds. PreparedPrefill and its layer programs retain these
/// handles across chunks and request resets. For bound BF16 prefill the output
/// slots hold the live state read and written by replay. The input pair saves
/// the pre-warm-up contents during cold capture.
#[derive(Debug, Clone)]
pub(crate) struct GdnPrefillState {
    conv_input: Var,
    recurrent_input: Var,
    conv_output: Var,
    recurrent_output: Var,
}

/// The immutable fused input projections used by eligible GDN execution. qkvz_proj
/// produces query/key/value/output-gate rows; ba_proj produces the smaller B/A gate
/// rows. project computes both projections for ordinary execution, while prepared
/// builders register the same weights in decode or prefill programs.
///
/// Keeping these projections together preserves their packed layout and storage
/// boundaries across paths. GatedDeltaNet and GdnPrefillState separately own the
/// mutable convolution/recurrent state.
#[derive(Debug, Clone)]
struct PackedGdnProjections {
    qkvz_proj: Linear,
    ba_proj: Linear,
}

impl PackedGdnProjections {
    /// Projects immutable fused input rows independently of recurrent state.
    /// FP8 prefill and decode share this layout; legacy prefill keeps its own
    /// separate views into the same backing parameters.
    fn project(&self, xs: &Tensor) -> CandleResult<(Tensor, Tensor)> {
        let qkvz = self.qkvz_proj.forward(xs)?;
        let ba = self.ba_proj.forward(xs)?;
        #[cfg(test)]
        {
            crate::test_support::tensor_capture::tensor("gdn-qkvz", &qkvz);
            crate::test_support::tensor_capture::tensor("gdn-ba", &ba);
        }
        Ok((qkvz, ba))
    }

    /// Feeds already projected BF16 inputs into the separately owned stateful
    /// core, then applies the common precision-aware output projection.
    fn forward(
        &self,
        xs: &Tensor,
        runner: &cuda::GatedDeltaNetRunner,
        out_proj: &Linear,
    ) -> CandleResult<Tensor> {
        let (qkvz, ba) = self.project(xs)?;
        let output = runner.forward(&qkvz, &ba)?;
        #[cfg(test)]
        crate::test_support::tensor_capture::tensor("gdn-core-output", &output);
        out_proj.forward(&output)
    }
}

impl GatedDeltaNet {
    /// Seeds independent same-input layer tests before execution. These tensors
    /// are copied so replay cannot mutate the oracle's initial-state storage.
    #[cfg(test)]
    pub(crate) fn seed_validation_state(&mut self, conv: &Tensor, state: &Tensor) {
        assert_eq!(conv.dims(), [1, self.conv_width, self.conv_kernel_size]);
        assert_eq!(
            state.dims(),
            [
                1,
                self.num_value_heads,
                self.key_head_dim,
                self.value_head_dim
            ]
        );
        self.clear_cache();
        self.conv_state = Some(conv.force_contiguous().unwrap());
        self.recurrent_state = Some(state.force_contiguous().unwrap());
    }
    /// Selects the tap-product rounding for an isolated same-cache decode replay.
    #[cfg(test)]
    pub(crate) fn set_validation_decode_products(&mut self, early_products: bool) {
        self.optimized_decode
            .as_mut()
            .expect("product rounding replay requires native GDN decode")
            .set_reference_convolution_products(early_products);
    }

    /// Keeps the shared runner while selecting the MoE reference reduction tree.
    pub(crate) fn with_reference_precision(mut self, enabled: bool) -> Self {
        self.reference_precision = enabled;
        if let Some(decode) = &mut self.optimized_decode {
            decode.set_reference_reduction(enabled);
        }
        self
    }

    /// Selects sigmoid arithmetic for the beta coefficient used by prefill.
    /// Both prefill builders compute BF16 beta in FP32, then round once when
    /// storing it for the recurrence.
    fn prefill_beta_uses_fp32(&self, dtype: DType) -> bool {
        dtype == DType::BF16 || self.reference_precision
    }

    /// Selects the existing prefill storage boundary. Component tests can vary
    /// this one boundary without changing gate arithmetic or the reduction tree.
    /// Production retains the model's reference-precision selection unchanged.
    fn round_prefill_normalized_qk(&self) -> bool {
        #[cfg(test)]
        if let Some(round) = self.prefill_qk_rounding_override {
            return round;
        }
        self.reference_precision
    }

    /// Chooses explicit operator-test controls. Small synthetic fixtures test
    /// native decode and convolution with a composed prefill recurrence and norm.
    #[cfg(test)]
    pub(crate) fn new(
        cfg: &GatedDeltaNetConfig,
        optimize_kernel: bool,
        vb: VarBuilder,
    ) -> CandleResult<Self> {
        let narrow = cfg.key_head_dim != 128 || cfg.value_head_dim != 128;
        let precision = GdnPrecision {
            gdn_prefill_warps: if optimize_kernel
                && vb.device().is_cuda()
                && vb.dtype() == DType::BF16
                && !narrow
            {
                crate::GdnPrefillWarps::One
            } else {
                crate::GdnPrefillWarps::Auto
            },
            narrow_prefill_fixture: narrow,
            ..GdnPrecision::default()
        };
        Self::new_with_precision(cfg, optimize_kernel, precision, vb)
    }

    /// Loads one GDN layer for both prefill and decode with explicit gain storage.
    /// The common decoder selects this from the validated model precision. FP8
    /// projections share the ordinary recurrence, convolution and cache owners.
    pub(crate) fn new_with_precision(
        cfg: &GatedDeltaNetConfig,
        optimize_kernel: bool,
        precision: GdnPrecision,
        vb: VarBuilder,
    ) -> CandleResult<Self> {
        if let Err(message) = cfg.validate() {
            candle::bail!("{message}")
        }
        let prefill = Self::resolve_prefill_policy(
            vb.device(),
            vb.dtype(),
            cfg,
            optimize_kernel,
            precision,
        )?;
        let key_width = cfg.num_key_heads * cfg.key_head_dim;
        let value_width = cfg.num_value_heads * cfg.value_head_dim;
        let conv_width = key_width * 2 + value_width;
        let fuse_projected_prefill = optimize_kernel
            && precision.fp8_weights
            && cfg.key_head_dim == 128
            && cfg.value_head_dim == 128
            && Self::qualified_projected_prefill(
                vb.device(),
                (cfg.num_key_heads, cfg.num_value_heads),
            )?;
        let mut in_proj_qkv = Linear::load(
            cfg.hidden_size,
            conv_width,
            false,
            precision.fp8_weights,
            precision.fp8_prefill_kernel,
            precision.fp8_decode_kernel,
            vb.pp("in_proj_qkv"),
        )?;
        let mut in_proj_z = Linear::load(
            cfg.hidden_size,
            value_width,
            false,
            precision.fp8_weights,
            precision.fp8_prefill_kernel,
            precision.fp8_decode_kernel,
            vb.pp("in_proj_z"),
        )?;
        let mut in_proj_b = Linear::load(
            cfg.hidden_size,
            cfg.num_value_heads,
            false,
            precision.fp8_weights,
            precision.fp8_prefill_kernel,
            precision.fp8_decode_kernel,
            vb.pp("in_proj_b"),
        )?;
        let mut in_proj_a = Linear::load(
            cfg.hidden_size,
            cfg.num_value_heads,
            false,
            precision.fp8_weights,
            precision.fp8_prefill_kernel,
            precision.fp8_decode_kernel,
            vb.pp("in_proj_a"),
        )?;
        let conv_weight =
            vb.get((conv_width, 1, cfg.conv_kernel_size), "conv1d.weight")?;
        let dt_bias = vb.get(cfg.num_value_heads, "dt_bias")?;
        // Request FP32 directly from storage: BF16 then FP32 would irreversibly
        // round the master parameters in mixed-precision checkpoints.
        let fp32_vb = vb.to_dtype(DType::F32);
        let a_log = fp32_vb.get(cfg.num_value_heads, "A_log")?;
        let norm_weight = vb
            .to_dtype(precision.norm_dtype)
            .pp("norm")
            .get(cfg.value_head_dim, "weight")?;
        let out_proj = Linear::load(
            value_width,
            cfg.hidden_size,
            false,
            precision.fp8_weights,
            precision.fp8_prefill_kernel,
            precision.fp8_decode_kernel,
            vb.pp("out_proj"),
        )?;
        let packed_projections = if (optimize_kernel || precision.packed_prefill)
            && in_proj_qkv.is_fp8() == in_proj_z.is_fp8()
            && cfg.conv_activation == Activation::Silu
            && cfg.gate_activation == Activation::Silu
            && vb.device().is_cuda()
            && vb.dtype() == DType::BF16
        {
            let qkvz_proj = Linear::concatenate(&in_proj_qkv, &in_proj_z)?;
            let ba_proj = Linear::concatenate(&in_proj_b, &in_proj_a)?;
            (in_proj_qkv, in_proj_z) = qkvz_proj.split_output(conv_width)?;
            (in_proj_b, in_proj_a) = ba_proj.split_output(cfg.num_value_heads)?;
            Some(PackedGdnProjections { qkvz_proj, ba_proj })
        } else {
            None
        };
        let optimized_decode = if optimize_kernel && packed_projections.is_some() {
            let negative_a = a_log.to_dtype(DType::F32)?.exp()?.neg()?.contiguous()?;
            cuda::GatedDeltaNetRunner::new(
                cfg.hidden_size,
                cfg.conv_kernel_size,
                cfg.key_head_dim,
                cfg.value_head_dim,
                cfg.num_key_heads,
                cfg.num_value_heads,
                cfg.norm_eps,
                conv_weight.clone(),
                dt_bias.clone(),
                negative_a,
                norm_weight.clone(),
            )?
            .map(|mut runner| {
                runner.set_reference_convolution_products(
                    precision.bf16_convolution_products,
                );
                runner
            })
        } else {
            None
        };
        GDN_BACKEND_LOGGED.call_once(|| {
            let backend = if optimized_decode.is_some() {
                "native BF16 decode + eligible prefill convolution/recurrence/norm"
            } else {
                "Candle reference"
            };
            eprintln!("tau-models Gated DeltaNet backend: {backend}");
        });
        Ok(Self {
            hidden_size: cfg.hidden_size,
            precision,
            in_proj_qkv,
            in_proj_z,
            in_proj_b,
            in_proj_a,
            conv_weight,
            dt_bias,
            a_log,
            norm: GatedRmsNorm::from_weight(norm_weight, cfg.norm_eps),
            out_proj,
            conv_activation: cfg.conv_activation,
            gate_activation: cfg.gate_activation,
            num_key_heads: cfg.num_key_heads,
            num_value_heads: cfg.num_value_heads,
            key_head_dim: cfg.key_head_dim,
            value_head_dim: cfg.value_head_dim,
            key_width,
            value_width,
            conv_width,
            conv_kernel_size: cfg.conv_kernel_size,
            conv_state: None,
            recurrent_state: None,
            optimize_prefill: optimize_kernel,
            fuse_projected_prefill,
            legacy_bf16_producer: prefill.legacy_bf16_producer,
            flashinfer_prefill: prefill.flashinfer_prefill,
            trace_prefill: false,
            inplace_prefill: false,
            register_b64_prefill: prefill::register_b64_profile(
                prefill.legacy_bf16_producer,
                cfg.hidden_size,
                precision.gdn_prefill_warps,
            ),
            block_prefill: prefill.block,
            prefill_warps: prefill.warps,
            reference_precision: false,
            #[cfg(test)]
            prefill_qk_rounding_override: None,
            packed_projections,
            optimized_decode,
            optimized_state_active: false,
        })
    }

    /// Calculates filtered Q/K/V and publishes raw history only after success.
    /// The convolution module receives explicit inputs and never mutates this layer.
    fn causal_convolution(&mut self, xs: &Tensor) -> CandleResult<Tensor> {
        let (output, next_history) = convolution::forward_with_precision(
            xs,
            &self.conv_weight,
            self.conv_state.as_ref(),
            self.conv_activation,
            self.optimize_prefill,
            self.precision.bf16_convolution_products,
            self.legacy_bf16_producer,
        )?;
        // Future chunks/decode consume raw projections, not activated outputs.
        self.conv_state = Some(next_history);
        Ok(output)
    }

    /// Selects native single-token decode or the portable stateful implementation.
    pub(crate) fn forward(&mut self, xs: &Tensor) -> CandleResult<Tensor> {
        if self
            .optimized_decode
            .as_ref()
            .is_some_and(|optimized| optimized.supports_input(xs))
        {
            self.prepare_optimized_decode()?;
            return self.forward_prepared_decode(xs);
        }
        if self.optimize_prefill
            && xs.device().is_cuda()
            && xs.dtype() == DType::BF16
            && xs.dim(1)? == 1
        {
            candle::bail!(
                "optimized CUDA GDN requires native single-token execution; select --optimize-kernel false for composed execution"
            );
        }

        self.materialize_optimized_state()?;
        self.forward_composed(xs)
    }

    /// Invalidates sequence state; the next eager call initializes a new sequence.
    ///
    /// Native buffers are retained and lazily reseeded. The graph owner must
    /// explicitly seed/zero them before replay, which bypasses this host bookkeeping.
    pub(crate) fn clear_cache(&mut self) {
        self.conv_state = None;
        self.recurrent_state = None;
        self.optimized_state_active = false;
    }
}

#[cfg(test)]
mod tests;
