//! Shared Qwen3.5 hybrid text backbone and causal-language-model projection.
//!
//! Checkpoint façades provide the feed-forward constructor and exact VarBuilder
//! prefixes. Embedding, token-mixer construction, normalization, causal masking,
//! decoder traversal, final-token projection, and cache lifecycle are common.

use super::config::HybridTextConfig;
use super::decoder::HybridDecoderLayer;
use crate::components::GraphFeedForward;
use crate::components::{CenteredRmsNorm, PartialRotaryEmbedding};
use crate::{CudaGraphMode, CudaGraphStats, GraphPhase};
use candle::{DType, Device, Module, Result as CandleResult, Tensor};
use candle_nn::VarBuilder;
use candle_nn::{Linear, linear_no_bias};
use std::num::NonZeroUsize;
use std::sync::Arc;
mod graph;
mod layered;
mod prefill;
use graph::FullDecodeGraph;
use layered::LayerDecode;
use prefill::{Bf16PrefillSlots, PreparedPrefill};

/// Qwen3.5 hybrid text decoder before the language-model head.
#[derive(Debug)]
pub(crate) struct HybridTextModel<F> {
    layered: Option<LayerDecode>,
    paged_prefill_pending: bool,
    fp8_weights: bool,
    linear_fused_prefill_attention: bool,
    embed_tokens: candle_nn::Embedding,
    layers: Vec<HybridDecoderLayer<F>>,
    bf16_prefill_eligible: bool,
    bf16_prefill_slots: Option<Bf16PrefillSlots>,
    norm: CenteredRmsNorm,
    device: Device,
    dtype: DType,
    residual_dtype: DType,
}

#[cfg(test)]
mod cache_budget_tests {
    use super::super::config::{HybridLayerType, RopeParameters};
    use super::*;
    use crate::components::Mlp;
    use candle_nn::Activation;

    #[test]
    fn failed_layer_reservation_releases_all_partial_allocations() {
        let config = HybridTextConfig {
            vocab_size: 16,
            hidden_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 8,
            attention_bias: false,
            attention_dropout: 0.0,
            hidden_act: Activation::Silu,
            max_position_embeddings: 32,
            rms_norm_eps: 1e-6,
            use_cache: true,
            tie_word_embeddings: true,
            rope_parameters: RopeParameters {
                rope_type: "default".to_owned(),
                rope_theta: 10000.0,
                partial_rotary_factor: 0.5,
            },
            linear_conv_kernel_dim: 4,
            linear_key_head_dim: 8,
            linear_value_head_dim: 8,
            linear_num_key_heads: 1,
            linear_num_value_heads: 1,
            layer_types: vec![HybridLayerType::FullAttention; 2],
        };
        let device = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &device);
        let mut model = HybridCausalLm::new(
            &config,
            "test",
            crate::ModelLoadOptions::new().with_optimize_kernel(false),
            vb.clone(),
            vb,
            |_, vb| {
                Mlp::new(
                    16,
                    32,
                    Activation::Silu,
                    crate::ModelLoadOptions::default().with_optimize_kernel(false),
                    vb,
                )
            },
        )
        .unwrap();
        model.model.layers[1].set_kv_cache_capacity(2).unwrap();
        // Layer zero allocates successfully; layer one then rejects the budget.
        assert!(model.reserve_kv_cache(4).is_err());
        // Reconfiguration is only legal with no allocated buffers, proving rollback.
        model.set_kv_cache_capacity(2).unwrap();
        model.reserve_kv_cache(2).unwrap();
        assert!(model.set_kv_cache_capacity(2).is_err());
        assert_eq!(model.kv_memory_per_token(4).unwrap().0, 2 * 2 * 8 * 4);
    }
}

impl<F: GraphFeedForward> HybridTextModel<F> {
    /// Loads the shared backbone with a family-provided feed-forward constructor.
    fn new(
        config: &HybridTextConfig,
        family: &str,
        options: crate::ModelLoadOptions,
        vb: VarBuilder,
        mut build_feed_forward: impl FnMut(usize, VarBuilder) -> CandleResult<F>,
    ) -> CandleResult<Self> {
        let optimize_kernel = options.optimize_kernel();
        if vb.dtype() == DType::F64 {
            candle::bail!("{family} does not support f64")
        }
        let embed_tokens = candle_nn::embedding(
            config.vocab_size,
            config.hidden_size,
            vb.pp("embed_tokens"),
        )?;
        let rotary = Arc::new(PartialRotaryEmbedding::new(
            &config.partial_rotary_config(),
            if options.reference_precision() {
                DType::F32
            } else {
                vb.dtype()
            },
            vb.device(),
        )?);
        let layers_vb = vb.pp("layers");
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for (layer_index, &layer_type) in config.layer_types.iter().enumerate() {
            let layer_vb = layers_vb.pp(layer_index);
            let feed_forward = build_feed_forward(layer_index, layer_vb.pp("mlp"))?;
            layers.push(HybridDecoderLayer::new(
                config,
                layer_type,
                rotary.clone(),
                feed_forward,
                options,
                layer_vb,
            )?);
        }
        Ok(Self {
            layered: None,
            paged_prefill_pending: false,
            fp8_weights: options.fp8_weights(),
            linear_fused_prefill_attention: options.fused_bf16_prefill_attention()
                && (!options.paged_dense_prefill_attention()
                    || (options.shared_prefill_tile()
                        && config.num_attention_heads == 16)),
            embed_tokens,
            layers,
            bf16_prefill_eligible: false,
            bf16_prefill_slots: None,
            norm: CenteredRmsNorm::new(
                config.hidden_size,
                config.rms_norm_eps,
                optimize_kernel,
                vb.pp("norm"),
            )?,
            device: vb.device().clone(),
            dtype: vb.dtype(),
            residual_dtype: if options.fp32_residual() {
                DType::F32
            } else {
                vb.dtype()
            },
        })
    }

    /// Builds an additive causal mask for a chunk following a cached prefix.
    fn causal_mask(
        &self,
        batch_size: usize,
        sequence_length: usize,
        offset: usize,
    ) -> CandleResult<Tensor> {
        let mut values = Vec::with_capacity(
            batch_size * sequence_length * (sequence_length + offset),
        );
        for _ in 0..batch_size {
            for query_index in 0..sequence_length {
                for key_index in 0..sequence_length + offset {
                    values.push(if key_index <= query_index + offset {
                        0.0
                    } else {
                        f32::NEG_INFINITY
                    });
                }
            }
        }
        Tensor::new(values, &self.device)?
            .reshape((batch_size, 1, sequence_length, sequence_length + offset))?
            .to_dtype(self.dtype)
    }

    /// EAGER MODE: every decoder layer executes without capture or replay.
    /// It implements the logic: Embeddings -> Layer 0 -> hidden -> Layer 1 ->
    /// hidden ... -> Last layer -> hidden -> Final norm
    fn forward_eager(
        &mut self,
        input: &Tensor,
        offset: usize,
        phase: GraphPhase,
    ) -> CandleResult<Tensor> {
        if phase == GraphPhase::Decode {
            self.handoff_for_decode(offset)?;
        }
        let (mut hidden, mask) = self.embed_and_mask(input, offset)?;
        for (index, layer) in self.layers.iter_mut().enumerate() {
            #[cfg(test)]
            let _scope = crate::test_support::tensor_capture::root_scope(format!(
                "layer-{index}-"
            ));
            hidden = match phase {
                GraphPhase::Prefill => {
                    layer.forward_eager(&hidden, mask.as_ref(), offset)
                }
                GraphPhase::Decode => {
                    layer.forward_eager_phase(&hidden, mask.as_ref(), offset, phase)
                }
            }
            .map_err(|error| {
                candle::Error::Msg(format!("decoder layer {index}: {error}"))
            })?;
            #[cfg(test)]
            crate::test_support::tensor_capture::tensor("hidden", &hidden);
        }
        self.normalize_residual(&hidden)
    }

    /// GRAPH MODE: layer dispatch requires the selected graph contract.
    fn forward_graph(
        &mut self,
        input: &Tensor,
        offset: usize,
        phase: GraphPhase,
    ) -> CandleResult<Tensor> {
        if phase == GraphPhase::Decode {
            self.handoff_for_decode(offset)?;
        }
        if self.fp8_weights {
            if phase != GraphPhase::Decode || input.dims2()? != (1, 1) {
                candle::bail!(
                    "the selected FP8 layer graph requires one decode token; use --cuda-graph none for eager execution"
                );
            }
            return self.forward_prepared_layers(input, offset, true, true);
        }
        let (mut hidden, mask) = self.embed_and_mask(input, offset)?;
        for (index, layer) in self.layers.iter_mut().enumerate() {
            #[cfg(test)]
            let _scope = crate::test_support::tensor_capture::root_scope(format!(
                "layer-{index}-"
            ));
            hidden = layer
                .forward_required_graph(&hidden, mask.as_ref(), offset, phase)
                .map_err(|error| {
                    candle::Error::Msg(format!("decoder layer {index}: {error}"))
                })?;
            // Observe completed BF16 graph outputs outside capture/replay. The
            // test owner copies them before another layer or request reuses slots.
            #[cfg(test)]
            crate::test_support::tensor_capture::tensor("hidden", &hidden);
        }
        self.normalize_residual(&hidden)
    }

    /// Widens embeddings once when this model carries its residual in FP32.
    fn embed_residual(&self, input: &Tensor) -> CandleResult<Tensor> {
        self.embed_tokens
            .forward(input)?
            .to_dtype(self.residual_dtype)
    }

    /// Produces model-dtype activations for the final vocabulary projection.
    fn normalize_residual(&self, residual: &Tensor) -> CandleResult<Tensor> {
        if self.dtype != self.residual_dtype {
            self.norm.normalize_fp32_residual(residual)
        } else {
            self.norm.forward(residual)
        }
    }

    /// Prepares embeddings and the causal mask shared by both execution modes.
    fn embed_and_mask(
        &self,
        input: &Tensor,
        offset: usize,
    ) -> CandleResult<(Tensor, Option<Tensor>)> {
        let (batch_size, sequence_length) = input.dims2()?;
        let hidden = self.embed_residual(input)?;
        let mask = if sequence_length > 1 {
            Some(self.causal_mask(batch_size, sequence_length, offset)?)
        } else {
            None
        };
        Ok((hidden, mask))
    }

    /// Checks the complete append before either dtype advances any decoder state.
    fn validate_prefill_offset(
        &self,
        batch: usize,
        tokens: usize,
        offset: usize,
    ) -> CandleResult<()> {
        // Validate every attention owner before preceding GDN layers can advance.
        // Both ordinary BF16 and reserved FP8 entry points share this preflight.
        for layer in &self.layers {
            layer.validate_prefill_offset(batch, tokens, offset)?;
        }
        Ok(())
    }

    /// Publishes the live paged prefixes before the first decoder dispatch.
    /// Validate positions before copying, and retain both graph-owned allocations.
    fn handoff_for_decode(&mut self, offset: usize) -> CandleResult<()> {
        if self.paged_prefill_pending {
            for layer in self.layers.iter().filter(|l| l.needs_decode_handoff()) {
                layer.validate_decode_offset(offset)?;
            }
            for layer in &mut self.layers {
                layer.handoff_for_decode()?;
            }
            self.paged_prefill_pending = false;
        }
        Ok(())
    }

    /// Clears sequence-dependent state from every hybrid decoder layer.
    fn clear_cache(&mut self) {
        self.paged_prefill_pending = false;
        for layer in &mut self.layers {
            layer.clear_cache();
        }
    }

    /// Exposes the primary runtime dtype to construction regressions.
    #[cfg(test)]
    fn dtype(&self) -> DType {
        self.dtype
    }

    /// Exposes the materialized device to construction regressions.
    #[cfg(test)]
    fn device(&self) -> &Device {
        &self.device
    }
}

/// Shared Qwen3.5 autoregressive text model with a vocabulary projection.
/// "Hybrid" refers to the mixture of Gated DeltaNet (GDN) and full attention layers.
/// It retains decoder state, prepared prefill/full-decode owners and the selected
/// graph mode; forward methods choose their established execution paths. The
/// engine configures optional graph tracing once before serving. That policy
/// gates clocks/logging/counters without changing capture, buffers or arithmetic.
#[derive(Debug)]
pub(crate) struct HybridCausalLm<F> {
    full_graph: Option<FullDecodeGraph>,
    prefill: Option<Box<PreparedPrefill>>,
    trace_graphs: bool,
    full_graph_stats: CudaGraphStats,
    prefill_graph_stats: CudaGraphStats,
    model: HybridTextModel<F>,
    lm_head: Linear,
    cuda_graph: CudaGraphMode,
    flashinfer_prefill: Option<&'static tau_cuda_kernels::FlashInferGdn>,
    requires_prepared_decode: bool,
    // FP8 shares prepared decode arithmetic across policies; this flag preserves
    // its dispatch and KV-layout policy independently of whether capture is used.
    fp8_weights: bool,
}

impl<F: GraphFeedForward> HybridCausalLm<F> {
    /// Complete live state, in layer order; snapshots own independent storage.
    #[cfg(test)]
    pub(crate) fn snapshot_current_state(&self) -> CandleResult<Vec<Tensor>> {
        let mut state = Vec::new();
        for layer in &self.model.layers {
            state.extend(layer.snapshot_current_state()?);
        }
        Ok(state)
    }

    /// Installs one complete observed cache state before a selected decode token.
    #[cfg(test)]
    pub(crate) fn seed_validation_state(
        &mut self,
        states: &[(Tensor, Tensor)],
        capacity: usize,
        early_products: Option<bool>,
    ) {
        assert_eq!(states.len(), self.model.layers.len());
        for (layer, (first, second)) in self.model.layers.iter_mut().zip(states) {
            layer.seed_validation_state(first, second, capacity, early_products);
        }
    }

    /// Loads the hybrid backbone and tied or independent language-model head.
    pub(crate) fn new(
        config: &HybridTextConfig,
        family: &str,
        options: crate::ModelLoadOptions,
        model_vb: VarBuilder,
        lm_head_vb: VarBuilder,
        build_feed_forward: impl FnMut(usize, VarBuilder) -> CandleResult<F>,
    ) -> CandleResult<Self> {
        let model = HybridTextModel::new(
            config,
            family,
            options,
            model_vb,
            build_feed_forward,
        )?;
        let lm_head = if config.tie_word_embeddings {
            Linear::new(model.embed_tokens.embeddings().clone(), None)
        } else {
            linear_no_bias(config.hidden_size, config.vocab_size, lm_head_vb)?
        };
        // All GDN layers use the same checkpoint geometry and immutable bundle.
        let flashinfer_prefill = model
            .layers
            .iter()
            .find_map(HybridDecoderLayer::flashinfer_prefill_backend);
        let requires_prepared_decode = model
            .layers
            .iter()
            .any(HybridDecoderLayer::requires_prepared_decode);
        Ok(Self {
            full_graph: None,
            prefill: None,
            trace_graphs: false,
            full_graph_stats: CudaGraphStats::default(),
            prefill_graph_stats: CudaGraphStats::default(),
            model,
            lm_head,
            cuda_graph: CudaGraphMode::None,
            flashinfer_prefill,
            requires_prepared_decode,
            fp8_weights: options.fp8_weights(),
        })
    }

    /// Plans and validates the live outer spans before request state is reserved.
    pub(crate) fn prefill_spans(
        &self,
        prompt_tokens: usize,
        chunk_size: NonZeroUsize,
    ) -> CandleResult<Vec<usize>> {
        let mut spans =
            crate::interface::prefill_span_lengths(prompt_tokens, chunk_size);
        if let Some(backend) = self.flashinfer_prefill {
            if spans.len() >= 2 && spans.last() == Some(&1) {
                let end = spans.len();
                spans[end - 2] -= 1;
                spans[end - 1] = 2;
            }
            for &span in &spans {
                backend.for_span(span).map_err(candle::Error::wrap)?;
            }
        }
        Ok(spans)
    }

    /// Uses the prepared BF16 layer arithmetic for the selected FlashInfer
    /// bundle, with scheduling and CUDA graph scope selected independently.
    pub(crate) fn uses_prepared_flashinfer_prefill(&self) -> bool {
        self.model.dtype == DType::BF16
            && !self.fp8_weights
            && self.flashinfer_prefill.is_some()
    }

    /// Enables shared BF16 prefill slots for the dense constructor. The
    /// token mixers have already resolved the measured device and head layout.
    /// Full-chunk dispatch also requires the full graph policy.
    pub(crate) fn with_shared_bf16_prefill(mut self, intermediate_size: usize) -> Self {
        let model = &mut self.model;
        model.bf16_prefill_eligible = intermediate_size == 9216
            && model.layers.len() == 32
            && model.dtype == DType::BF16
            && model.residual_dtype == DType::F32
            && !model.fp8_weights
            && model
                .layers
                .iter()
                .all(HybridDecoderLayer::supports_shared_bf16_prefill);
        self
    }

    /// Executes eagerly and returns vocabulary logits for the chunk's final token.
    pub(crate) fn forward_eager(
        &mut self,
        input: &Tensor,
        offset: usize,
    ) -> CandleResult<Tensor> {
        let (_, sequence_length) = input.dims2()?;
        // Eager execution can still use CUDA and optimized kernels.
        self.model
            .forward_eager(input, offset, GraphPhase::Prefill)?
            .narrow(1, sequence_length - 1, 1)?
            .apply(&self.lm_head)
    }

    /// Executes one prompt chunk using the requested graph policy. Graph slots
    /// require the configured chunk length. Only the final chunk projects logits.
    pub(crate) fn forward_prefill_chunk(
        &mut self,
        input: &Tensor,
        offset: usize,
        full_chunk: bool,
        last_chunk: bool,
    ) -> CandleResult<Option<Tensor>> {
        let (batch, length) = input.dims2()?;
        if self.uses_prepared_flashinfer_prefill() {
            return self.forward_reserved_prefill(
                input,
                offset,
                last_chunk,
                self.cuda_graph,
            );
        }
        if self.cuda_graph.is_enabled() && !full_chunk {
            candle::bail!(
                "--cuda-graph {} requires full prefill chunks; got a {length}-token partial chunk; select --cuda-graph none or change chunking",
                self.cuda_graph
            );
        }
        if self.fp8_weights && self.cuda_graph.is_enabled() {
            return self.forward_reserved_prefill(
                input,
                offset,
                last_chunk,
                self.cuda_graph,
            );
        }
        self.model.validate_prefill_offset(batch, length, offset)?;
        let use_bound = self.model.bf16_prefill_eligible
            && self.cuda_graph == CudaGraphMode::Full
            && full_chunk
            && (batch, length) == (1, 256);
        let hidden = if use_bound {
            self.model.forward_bound_prefill(input, offset)?
        } else if self.cuda_graph == CudaGraphMode::Full {
            candle::bail!(
                "--cuda-graph full requires shared BF16 prefill support for this model and chunk; select --cuda-graph layer or none"
            );
        } else if self.cuda_graph.is_enabled() {
            self.model
                .forward_graph(input, offset, GraphPhase::Prefill)?
        } else {
            self.model
                .forward_eager(input, offset, GraphPhase::Prefill)?
        };
        if last_chunk {
            Ok(Some(hidden.narrow(1, length - 1, 1)?.apply(&self.lm_head)?))
        } else {
            Ok(None)
        }
    }

    /// Enable only after the engine factory creates a private capture device.
    pub(crate) fn set_cuda_graph(&mut self, cuda_graph: CudaGraphMode) {
        let register_b64_allowed = cuda_graph != CudaGraphMode::Layer;
        if (self.cuda_graph != CudaGraphMode::Layer) != register_b64_allowed {
            for layer in &mut self.model.layers {
                layer.set_register_b64_prefill_allowed(register_b64_allowed);
            }
        }
        self.cuda_graph = cuda_graph;
    }

    pub(crate) fn cuda_graph_mode(&self) -> CudaGraphMode {
        self.cuda_graph
    }

    pub(crate) fn cuda_graph_enabled(&self) -> bool {
        self.cuda_graph_mode().is_enabled()
    }

    /// Explicit decode entry point, distinct from a same-shaped one-token prefill.
    /// Full policy requires a complete prepared forward for every decode step.
    pub(crate) fn forward_decode(
        &mut self,
        input: &Tensor,
        offset: usize,
    ) -> CandleResult<Tensor> {
        let singleton = input.dims2()? == (1, 1);
        let same_device = input.device().same_device(&self.model.device);
        if (self.cuda_graph.is_enabled() || self.requires_prepared_decode)
            && (!singleton || !same_device || input.dtype() != DType::U32)
        {
            candle::bail!("prepared decode requires one U32 token on the model device");
        }
        if self.fp8_weights && singleton && !same_device {
            candle::bail!("decode input is on another device")
        }
        if singleton
            && let Some(capture) = self.full_decode_capture()
            && (capture || same_device)
        {
            let token = input.to_vec2::<u32>()?[0][0];
            if let Some(logits) = self.try_full_decode(token, offset, capture, None)? {
                return Ok(logits);
            }
        }
        if self.uses_layer_decode() && singleton {
            let token = input.to_vec2::<u32>()?[0][0];
            return self.forward_layer_token(token, offset, self.cuda_graph_enabled());
        }

        self.forward_narrow_decode(input, offset)
    }

    /// Runs the explicitly selected layer-graph or uncaptured decode contract.
    fn forward_narrow_decode(
        &mut self,
        input: &Tensor,
        offset: usize,
    ) -> CandleResult<Tensor> {
        if !self.cuda_graph_enabled() {
            let (_, length) = input.dims2()?;
            return self
                .model
                .forward_eager(input, offset, GraphPhase::Decode)?
                .narrow(1, length - 1, 1)?
                .apply(&self.lm_head);
        }
        // GRAPH MODE: eligible GDN layers replay whole-layer graphs; attention
        // layers keep attention eager and replay only their MLP. The LM head
        // below remains eager; this does not capture the entire model.
        self.model
            .forward_graph(input, offset, GraphPhase::Decode)?
            .apply(&self.lm_head)
    }

    /// Selects graph timing/logging and counters before inference. The engine
    /// derives this from --tracing; validation tools opt in explicitly. Passing
    /// false leaves replay, capture validation, cache ownership and math intact.
    pub(crate) fn set_graph_tracing(&mut self, enabled: bool) {
        self.trace_graphs = enabled;
        for layer in &mut self.model.layers {
            layer.set_graph_tracing(enabled);
        }
    }

    /// Snapshots observed graph activity across the model. Start with complete
    /// forward captures/replays, then add each layer's GDN and MLP counters for
    /// both prefill and decode. Generation compares snapshots before and after
    /// a step to report actual graph use rather than infer it from the policy.
    pub(crate) fn cuda_graph_counts(&self) -> CudaGraphStats {
        if !self.trace_graphs {
            return CudaGraphStats::default();
        }
        self.model
            .layers
            .iter()
            .map(|layer| layer.cuda_graph_counts())
            .fold(
                self.full_graph_stats.merge(self.prefill_graph_stats),
                CudaGraphStats::merge,
            )
    }

    /// Host token boundary avoids creating an input tensor for prepared decode.
    /// The complete program reads the token through retained metadata. Explicit
    /// layer and eager modes use their own program or tensor input.
    pub(crate) fn forward_decode_token(
        &mut self,
        token: u32,
        offset: usize,
    ) -> CandleResult<Tensor> {
        if let Some(capture) = self.full_decode_capture()
            && let Some(logits) = self.try_full_decode(token, offset, capture, None)?
        {
            return Ok(logits);
        }
        if self.uses_layer_decode() {
            return self.forward_layer_token(token, offset, self.cuda_graph_enabled());
        }
        let input = Tensor::new(&[[token]], &self.model.device)?;
        self.forward_narrow_decode(&input, offset)
    }

    /// Clears full-attention and DeltaNet state before an unrelated request.
    pub(crate) fn clear_cache(&mut self) {
        self.model.clear_cache();
    }

    /// Reserve per-layer KV storage before prefill, outside all captured regions.
    /// Eligible full decode uses capacity buckets and its preferred K layout.
    /// Drop the old graph before any address/layout change, then reserve every
    /// layer; on failure release partial reservations rather than retaining them.
    pub(crate) fn reserve_kv_cache(&mut self, capacity: usize) -> CandleResult<()> {
        // Keep the same reservation for captured and uncaptured prepared
        // decode, including the physical K layout used by attention.
        let prepared =
            if self.full_decode_capture().is_some() || self.uses_layer_decode() {
                let hidden = self.model.embed_tokens.embeddings().dim(1)?;
                let probe = self
                    .model
                    .embed_tokens
                    .embeddings()
                    .narrow(0, 0, 1)?
                    .reshape((1, 1, hidden))?;
                self.model
                    .layers
                    .iter()
                    .all(|layer| layer.supports_prepared_operators(&probe))
            } else {
                false
            };
        // Prefill launch lists also retain KV views. Release them before their
        // storage/layout changes, while leaving ordinary BF16 ownership intact.
        if self.prefill.as_ref().is_some_and(|p| {
            self.model.layers.iter().zip(&p.keys).any(|(layer, key)| {
                layer.prefill_cache_key(Some((capacity, prepared))) != *key
                    || layer.decode_reservation_changes(capacity, prepared)
            })
        }) {
            self.prefill = None;
        }
        // Drop graph-owned KV views before a request can grow/reinterpret storage.
        if self.full_graph.as_ref().is_some_and(|g| {
            self.model.layers.iter().zip(&g.keys).any(|(layer, key)| {
                layer.decode_cache_key() != *key
                    || layer.decode_reservation_changes(capacity, prepared)
            })
        }) {
            self.full_graph = None;
        }
        let result = self.model.layers.iter_mut().try_for_each(|layer| {
            if prepared {
                layer.reserve_decode_cache(capacity)
            } else {
                layer.reserve_kv_cache(capacity)
            }
        });
        self.model.paged_prefill_pending = result.is_ok()
            && self
                .model
                .layers
                .iter()
                .any(HybridDecoderLayer::needs_decode_handoff);
        if result.is_err() {
            self.full_graph = None;
            // A failure in a later layer must not leave earlier, large reservations
            // resident. Any graph retaining the old buffers has already been dropped.
            for layer in &mut self.model.layers {
                layer.release_kv_cache();
            }
        }
        result
    }

    pub(crate) fn set_kv_cache_capacity(
        &mut self,
        capacity: usize,
    ) -> CandleResult<()> {
        for layer in &mut self.model.layers {
            layer.set_kv_cache_capacity(capacity)?;
        }
        Ok(())
    }

    /// Aggregates the selected attention layers' context bounds and retained
    /// decode scratch. Each prepared decode program owns its layer's storage.
    pub(crate) fn prepared_attention_capacity(
        &self,
        chunk_size: usize,
        context: usize,
    ) -> CandleResult<Option<crate::PreparedAttentionCapacity>> {
        if !self.model.device.is_cuda() || self.model.dtype != DType::BF16 {
            return Ok(None);
        }
        let prefill_rows = self.prepared_prefill_rows(chunk_size, context);
        let mut combined: Option<crate::PreparedAttentionCapacity> = None;
        for layer in &self.model.layers {
            let Some(layer) =
                layer.prepared_attention_capacity(prefill_rows, context)?
            else {
                continue;
            };
            let plan = combined.get_or_insert(crate::PreparedAttentionCapacity {
                max_context: layer.max_context,
                prefill_rows,
                decode_workspace_bytes: 0,
            });
            plan.max_context = plan.max_context.min(layer.max_context);
            plan.decode_workspace_bytes = plan
                .decode_workspace_bytes
                .checked_add(layer.decode_workspace_bytes)
                .ok_or_else(|| {
                    candle::Error::Msg(
                        "model decode workspace size overflow".to_owned(),
                    )
                })?;
        }
        Ok(combined)
    }

    /// Estimates `(KV bytes, peak prefill-workspace bytes)` per context token
    /// for batch-one cache sizing at the supplied prefill chunk size. Sum KV
    /// across layers because every layer retains its history; take the largest
    /// workspace estimate because attention layers execute sequentially.
    /// Fixed GDN/graph/projection costs are covered by separate budget headroom.
    /// This only computes a sizing heuristic; it allocates no memory.
    pub(crate) fn kv_memory_per_token(
        &self,
        chunk_size: usize,
    ) -> CandleResult<(usize, usize)> {
        let mut total_kv = 0usize;
        let mut peak_workspace = 0usize;
        let in_place_probabilities =
            self.uses_prepared_flashinfer_prefill() || self.fp8_weights;
        for layer in &self.model.layers {
            let (kv, workspace) =
                layer.kv_memory_per_token(chunk_size, in_place_probabilities)?;
            total_kv = total_kv.checked_add(kv).ok_or_else(|| {
                candle::Error::Msg("model KV memory estimate overflow".to_owned())
            })?;
            // Attention layers execute sequentially; their temporary storage is
            // reusable, whereas all layers' persistent K/V must fit simultaneously.
            peak_workspace = peak_workspace.max(workspace);
        }
        Ok((total_kv, peak_workspace))
    }

    /// Exposes the backbone's primary runtime dtype to construction regressions.
    #[cfg(test)]
    pub(crate) fn dtype(&self) -> DType {
        self.model.dtype()
    }

    /// Exposes the backbone device to family construction regressions.
    #[cfg(test)]
    pub(crate) fn device(&self) -> &Device {
        self.model.device()
    }
}
