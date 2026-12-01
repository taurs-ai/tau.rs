//! Shared Qwen3.5 hybrid decoder-layer orchestration.
//!
//! Dense and MoE variants use the same token mixers, normalization order,
//! residual connections, and cache lifecycle. The feed-forward module is the
//! only family-specific part of a decoder layer.

mod graph;
mod prefill;
mod prepared;
use prepared::PreparedLayer;

use super::config::{HybridLayerType, HybridTextConfig};
use crate::GraphPhase;
use crate::components::{
    CenteredRmsNorm, GatedAttention, GatedAttentionConfig, GatedDeltaNet,
    GatedDeltaNetConfig, GraphFeedForward, PartialRotaryEmbedding,
};
use candle::{Module, Result as CandleResult, Tensor, Var};
use candle_nn::VarBuilder;
use graph::{GdnLayerGraph, PrefillPostGraph};
use std::{rc::Rc, sync::Arc};

/// Token-mixing implementation selected by the serialized layer schedule.
#[derive(Debug)]
enum TokenMixer {
    Linear(Box<GatedDeltaNet>),
    Full(Box<GatedAttention>),
}

impl TokenMixer {
    /// Loads either Gated DeltaNet or gated full attention for one decoder layer.
    fn new(
        gated_attention_config: &GatedAttentionConfig,
        gated_delta_net_config: &GatedDeltaNetConfig,
        layer_type: HybridLayerType,
        rotary: Arc<PartialRotaryEmbedding>,
        options: crate::ModelLoadOptions,
        vb: &VarBuilder,
    ) -> CandleResult<Self> {
        let optimize_kernel = options.optimize_kernel();
        match layer_type {
            HybridLayerType::LinearAttention => Ok(Self::Linear(Box::new(
                GatedDeltaNet::new_with_precision(
                    gated_delta_net_config,
                    optimize_kernel,
                    options.gdn_precision(),
                    vb.pp("linear_attn"),
                )?
                .with_reference_precision(options.reference_precision()),
            ))),
            HybridLayerType::FullAttention => {
                Ok(Self::Full(Box::new(GatedAttention::new(
                    gated_attention_config,
                    rotary,
                    options,
                    vb.pp("self_attn"),
                )?)))
            }
        }
    }

    /// Executes the token mixer eagerly; whole GDN graphs are owned by the decoder.
    fn forward(
        &mut self,
        xs: &Tensor,
        attention_mask: Option<&Tensor>,
        offset: usize,
        phase: GraphPhase,
    ) -> CandleResult<Tensor> {
        match self {
            Self::Linear(layer) => {
                if phase == GraphPhase::Prefill && xs.dim(1)? == 1 {
                    layer.flashinfer_prefill_for_span(1)?;
                }
                layer.forward(xs)
            }
            Self::Full(layer) => layer.forward(xs, attention_mask, offset),
        }
    }

    /// Clears sequence state owned by the selected token mixer.
    fn clear_cache(&mut self) {
        match self {
            Self::Linear(layer) => layer.clear_cache(),
            Self::Full(layer) => layer.clear_cache(),
        }
    }
}

/// Pre-normalized hybrid token mixer followed by a family-specific feed-forward.
/// <F> is MLP for dense model, and a SparseMoeBlock for MoE model.
#[derive(Debug)]
pub(crate) struct HybridDecoderLayer<F> {
    prepared_decode: Option<PreparedLayer>,
    // Monotonic across graph invalidation so request deltas never decrease.
    prepared_stats: crate::CudaGraphStats,
    trace_graphs: bool,
    // Support per-layer cuda graph
    decode_graph: Option<GdnLayerGraph>,
    prefill_graph: Option<GdnLayerGraph>,
    prefill_post_graph: Option<PrefillPostGraph>,

    token_mixer: TokenMixer,
    feed_forward: F,
    input_layernorm: CenteredRmsNorm,
    post_attention_layernorm: CenteredRmsNorm,
}

/// The layer's math, shared by eager execution and graph capture. Only the two
/// supplied operations vary; no execution policy or graph lifecycle lives here.
///
/// Input tensor (xs) is a chunk of token embeddings (1st layer), or hidden states
/// produced by previous layer.
fn forward_block(
    xs: &Tensor,
    input_norm: &CenteredRmsNorm,
    post_norm: &CenteredRmsNorm,
    mut mix_tokens: impl FnMut(&Tensor) -> CandleResult<Tensor>,
    feed_forward: impl FnMut(&Tensor) -> CandleResult<Tensor>,
) -> CandleResult<Tensor> {
    forward_block_output(
        xs,
        input_norm,
        post_norm,
        &mut mix_tokens,
        feed_forward,
        None,
    )
}

fn forward_block_output(
    xs: &Tensor,
    input_norm: &CenteredRmsNorm,
    post_norm: &CenteredRmsNorm,
    mut mix_tokens: impl FnMut(&Tensor) -> CandleResult<Tensor>,
    feed_forward: impl FnMut(&Tensor) -> CandleResult<Tensor>,
    output: Option<&Tensor>,
) -> CandleResult<Tensor> {
    #[cfg(test)]
    crate::test_support::tensor_capture::tensor("decoder-input", xs);
    let fp32_residual = xs.dtype() != input_norm.residual_normalized_dtype(xs);
    let normalized = if fp32_residual {
        input_norm.normalize_fp32_residual(xs)?
    } else {
        input_norm.forward(xs)?
    };
    #[cfg(test)]
    crate::test_support::tensor_capture::tensor("input-normalized", &normalized);
    let branch = mix_tokens(&normalized)?;
    #[cfg(test)]
    crate::test_support::tensor_capture::tensor("mixer", &branch);
    finish_block(xs, post_norm, &branch, feed_forward, output, fp32_residual)
}

/// Shares all post-mixer rounding with the captured attention tail.
fn finish_block(
    xs: &Tensor,
    post_norm: &CenteredRmsNorm,
    branch: &Tensor,
    mut feed_forward: impl FnMut(&Tensor) -> CandleResult<Tensor>,
    output: Option<&Tensor>,
    fp32_residual: bool,
) -> CandleResult<Tensor> {
    let (residual_sum, normalized) = if fp32_residual {
        post_norm.add_fp32_residual_and_normalize(xs, branch)?
    } else {
        post_norm.add_residual_and_normalize(xs, branch)?
    };
    #[cfg(test)]
    crate::test_support::tensor_capture::tensor(
        "post-attention-residual",
        &residual_sum,
    );
    #[cfg(test)]
    crate::test_support::tensor_capture::tensor("ff-normalized", &normalized);
    let branch = feed_forward(&normalized)?;
    #[cfg(test)]
    crate::test_support::tensor_capture::tensor("ff-output", &branch);
    if let Some(output) = output {
        let resources =
            crate::components::ProgramResources::for_execution(xs.device())?;
        let mut program = crate::components::PreparedProgram::with_resources(resources);
        program.fp32_residual_add_into(&residual_sum, &branch, output)?;
        program.run()?;
        Ok(output.clone())
    } else if fp32_residual {
        post_norm.add_fp32_residual(&residual_sum, &branch)
    } else {
        &residual_sum + branch
    }
}

impl<F: GraphFeedForward> HybridDecoderLayer<F> {
    /// Reports whether an attention or expert backend requires prepared decode.
    pub(super) fn requires_prepared_decode(&self) -> bool {
        matches!(&self.token_mixer, TokenMixer::Full(layer) if layer.uses_flashinfer_generation())
            || self.feed_forward.requires_prepared_decode()
    }

    /// Identifies the common GDN binding when this layer uses FlashInfer prefill.
    pub(super) fn flashinfer_prefill_backend(
        &self,
    ) -> Option<&'static tau_cuda_kernels::FlashInferGdn> {
        match &self.token_mixer {
            TokenMixer::Linear(gdn) => gdn.flashinfer_prefill_backend(),
            TokenMixer::Full(_) => None,
        }
    }

    /// Propagates startup graph diagnostics to independently captured MLPs.
    /// Owners keep their graphs/state unchanged; only diagnostic work is gated.
    pub(super) fn set_graph_tracing(&mut self, enabled: bool) {
        self.trace_graphs = enabled;
        self.feed_forward.set_graph_tracing(enabled);
        if let TokenMixer::Linear(gdn) = &mut self.token_mixer {
            gdn.set_prefill_tracing(enabled);
        }
    }

    /// Checks the layer's arithmetic support before KV storage has been reserved.
    /// Attention cache size/layout is checked later, after choosing a reservation.
    pub(super) fn supports_prepared_operators(&self, input: &Tensor) -> bool {
        self.feed_forward.supports_prepared_decode(input)
            && match &self.token_mixer {
                TokenMixer::Linear(gdn) => gdn.supports_prepared_decode(input),
                TokenMixer::Full(attention) => attention.supports_prepared_operators(),
            }
    }
    /// Reserves prepared KV storage for attention layers. GDN owns fixed-size
    /// state and needs no context-length-dependent KV allocation here.
    pub(super) fn reserve_decode_cache(&mut self, capacity: usize) -> CandleResult<()> {
        self.invalidate_prepared_reservation(capacity, true);
        if let TokenMixer::Full(a) = &mut self.token_mixer {
            a.reserve_decode_cache(capacity)?;
        }
        Ok(())
    }
    /// Reports attention storage/layout changes that invalidate a captured graph;
    /// a GDN layer has no KV reservation to reinterpret.
    pub(super) fn decode_reservation_changes(
        &self,
        capacity: usize,
        graph: bool,
    ) -> bool {
        match &self.token_mixer {
            TokenMixer::Full(a) => a.decode_reservation_changes(capacity, graph),
            _ => false,
        }
    }
    /// Returns the attention allocation/layout identity used to guard graph reuse.
    /// GDN's retained runner state is handled through its separate state handoff.
    pub(super) fn decode_cache_key(
        &self,
    ) -> Option<(candle::TensorId, candle::TensorId, usize, bool)> {
        match &self.token_mixer {
            TokenMixer::Full(a) => a.decode_cache_key(),
            _ => None,
        }
    }

    /// Describes the page or linear storage retained by the prefill graph.
    pub(super) fn prefill_cache_key(
        &self,
        reservation: Option<(usize, bool)>,
    ) -> Option<(candle::TensorId, candle::TensorId, usize, bool)> {
        match &self.token_mixer {
            TokenMixer::Full(attention) => attention.prefill_cache_key(reservation),
            TokenMixer::Linear(_) => None,
        }
    }

    /// Only attention layers with a paged reservation have a KV handoff.
    pub(super) fn needs_decode_handoff(&self) -> bool {
        matches!(&self.token_mixer, TokenMixer::Full(attention) if attention.needs_decode_handoff())
    }

    /// Publishes an attention layer's prefix to its retained decode storage.
    pub(super) fn handoff_for_decode(&mut self) -> CandleResult<()> {
        if let TokenMixer::Full(attention) = &mut self.token_mixer {
            attention.handoff_for_decode()?;
        }
        Ok(())
    }

    /// Checks the complete layer contract, including attention's current request
    /// reservation, before any operations are prepared or state is advanced.
    pub(super) fn supports_prepared_decode(&self, input: &Tensor) -> bool {
        self.feed_forward.supports_prepared_decode(input)
            && match &self.token_mixer {
                TokenMixer::Linear(gdn) => gdn.supports_prepared_decode(input),
                TokenMixer::Full(attention) => attention.supports_prepared_decode(),
            }
    }

    /// Validates the next KV position and reports attention's prepared
    /// reservation. GDN has no context-length reservation to validate.
    pub(super) fn validate_prepared_decode(&self, offset: usize) -> CandleResult<bool> {
        match &self.token_mixer {
            TokenMixer::Full(attention) => attention.validate_prepared_decode(offset),
            TokenMixer::Linear(_) => Ok(true),
        }
    }

    /// Seeds a state pair already normalized to Tau's layout for a causal replay.
    #[cfg(test)]
    pub(super) fn seed_validation_state(
        &mut self,
        first: &Tensor,
        second: &Tensor,
        capacity: usize,
        early_products: Option<bool>,
    ) {
        match &mut self.token_mixer {
            TokenMixer::Linear(gdn) => {
                gdn.seed_validation_state(first, second);
                if let Some(early) = early_products {
                    gdn.set_validation_decode_products(early);
                }
            }
            TokenMixer::Full(attention) => {
                attention.seed_validation_cache(first, second, capacity);
            }
        }
    }

    /// Seeds the native GDN runner from the authoritative state and snapshots it
    /// for restoration after warm-up. Attention only writes the unused next KV
    /// slot while warming and therefore needs no full-prefix snapshot here.
    pub(super) fn snapshot_decode_state(
        &mut self,
    ) -> CandleResult<Option<(Tensor, Tensor)>> {
        if let TokenMixer::Linear(gdn) = &mut self.token_mixer {
            gdn.prepare_optimized_decode()?;
            return gdn.snapshot_optimized_state().map(Some);
        }
        Ok(None)
    }

    /// Reseeds retained GDN buffers after prefill/reset when necessary, without
    /// replacing the addresses already captured by the graph.
    pub(super) fn seed_decode_state(&mut self) -> CandleResult<()> {
        if let TokenMixer::Linear(gdn) = &mut self.token_mixer {
            gdn.prepare_optimized_decode()?;
        }
        Ok(())
    }

    /// Restores the GDN snapshot after warm-up so the first real replay starts
    /// from the same convolution and recurrent state as an eager decode step.
    pub(super) fn restore_decode_state(
        &mut self,
        state: Option<&(Tensor, Tensor)>,
    ) -> CandleResult<()> {
        if let (TokenMixer::Linear(gdn), Some((conv, recurrent))) =
            (&mut self.token_mixer, state)
        {
            gdn.seed_optimized_state(Some(conv), Some(recurrent))?;
        }
        Ok(())
    }

    /// Advances attention's host-visible KV length after the prepared launch.
    /// GDN state was already advanced in place by its queued native operation.
    pub(super) fn publish_decode_position(&mut self, offset: usize) {
        if let TokenMixer::Full(a) = &mut self.token_mixer {
            a.publish_prepared_decode(offset);
        }
    }

    /// Adds this layer's normalization, token mixer, residuals and feed-forward
    /// operations to the model's one decode program. Fixed output slots connect
    /// the operations directly, without a nested layer graph or replay-time walk.
    pub(super) fn prepare_decode_program(
        &mut self,
        program: &mut crate::components::PreparedProgram,
        input: &Tensor,
        metadata: &Tensor,
    ) -> CandleResult<Tensor> {
        #[cfg(test)]
        crate::test_support::tensor_capture::tensor("decoder-input", input);
        let fp32_residual =
            input.dtype() != self.input_layernorm.residual_normalized_dtype(input);
        let normalized = if fp32_residual {
            self.input_layernorm
                .prepare_fp32_residual_norm(program, input, None)?
                .1
        } else {
            self.input_layernorm
                .prepare_decode_program(program, input)?
        };
        #[cfg(test)]
        crate::test_support::tensor_capture::tensor("input-normalized", &normalized);
        let branch = match &mut self.token_mixer {
            TokenMixer::Linear(gdn) => {
                gdn.prepare_decode_program(program, &normalized)?
            }
            TokenMixer::Full(attention) => {
                attention.prepare_decode_program(program, &normalized, metadata)?
            }
        };
        #[cfg(test)]
        crate::test_support::tensor_capture::tensor("mixer", &branch);
        #[cfg(test)]
        let residual_control = std::env::var_os("TAU_CORRECTNESS_BF16_RESIDUAL");
        #[cfg(test)]
        let rounded_input = if fp32_residual
            && residual_control
                .as_deref()
                .is_some_and(|value| value == "both")
        {
            // Reproduce the BF16 store at decoder entry after input RMSNorm
            // consumes the FP32 sum. Post-mixer arithmetic uses the stored value.
            let stored = program.cast(input, candle::DType::BF16)?;
            Some(program.cast(&stored, candle::DType::F32)?)
        } else {
            None
        };
        #[cfg(test)]
        let input = rounded_input.as_ref().unwrap_or(input);
        let (residual, normalized) = if fp32_residual {
            self.post_attention_layernorm.prepare_fp32_residual_norm(
                program,
                input,
                Some(&branch),
            )?
        } else {
            let residual = program.add(input, &branch)?;
            let normalized = self
                .post_attention_layernorm
                .prepare_decode_program(program, &residual)?;
            (residual, normalized)
        };
        #[cfg(test)]
        let round_residual = fp32_residual && residual_control.is_some();
        #[cfg(test)]
        let (residual, normalized) = if round_residual {
            // Model the BF16 store of the post-mixer residual after RMSNorm
            // has consumed the FP32 sum. Keep the next add in an FP32 slot.
            let rounded = program.cast(&residual, candle::DType::BF16)?;
            (program.cast(&rounded, candle::DType::F32)?, normalized)
        } else {
            (residual, normalized)
        };
        #[cfg(test)]
        crate::test_support::tensor_capture::tensor(
            "post-attention-residual",
            &residual,
        );

        #[cfg(test)]
        crate::test_support::tensor_capture::tensor("ff-normalized", &normalized);
        #[cfg(test)]
        crate::test_support::tensor_capture::tensor("ff-input", &normalized);
        let branch = self
            .feed_forward
            .prepare_decode_program(program, &normalized)?;
        #[cfg(test)]
        crate::test_support::tensor_capture::tensor("ff-output", &branch);
        if fp32_residual {
            self.post_attention_layernorm
                .prepare_fp32_residual_add(program, &residual, &branch)
        } else {
            program.add(&residual, &branch)
        }
    }

    #[cfg(test)]
    pub(super) fn snapshot_current_state(&self) -> CandleResult<Vec<Tensor>> {
        match &self.token_mixer {
            TokenMixer::Linear(gdn) => {
                let (conv, recurrent) = gdn.snapshot_current_state()?;
                Ok(vec![conv, recurrent])
            }
            TokenMixer::Full(attention) => attention.snapshot_current_state(),
        }
    }

    /// Loads the shared layer structure around an already-constructed feed-forward.
    pub(crate) fn new(
        config: &HybridTextConfig,
        layer_type: HybridLayerType,
        rotary: Arc<PartialRotaryEmbedding>,
        feed_forward: F,
        options: crate::ModelLoadOptions,
        vb: VarBuilder,
    ) -> CandleResult<Self> {
        let optimize_kernel = options.optimize_kernel();
        let gated_attention_config = config.gated_attention_config();
        let gated_delta_net_config = config.gated_delta_net_config();
        Ok(Self {
            prepared_decode: None,
            prepared_stats: crate::CudaGraphStats::default(),
            trace_graphs: false,
            decode_graph: None,
            prefill_graph: None,
            prefill_post_graph: None,
            token_mixer: TokenMixer::new(
                &gated_attention_config,
                &gated_delta_net_config,
                layer_type,
                rotary,
                options,
                &vb,
            )?,
            feed_forward,
            input_layernorm: CenteredRmsNorm::new(
                config.hidden_size,
                config.rms_norm_eps,
                optimize_kernel,
                vb.pp("input_layernorm"),
            )?,
            post_attention_layernorm: CenteredRmsNorm::new(
                config.hidden_size,
                config.rms_norm_eps,
                optimize_kernel,
                vb.pp("post_attention_layernorm"),
            )?,
        })
    }

    /// EAGER MODE: ordinary token mixing and MLP computation, even when this
    /// layer already retains graphs from a previous chunk or request.
    pub(crate) fn forward_eager(
        &mut self,
        xs: &Tensor,
        attention_mask: Option<&Tensor>,
        offset: usize,
    ) -> CandleResult<Tensor> {
        self.forward_eager_phase(xs, attention_mask, offset, GraphPhase::Prefill)
    }

    /// Shares token mixing/norms/residuals while preserving the feed-forward
    /// phase contract, especially for one-token MoE prefill versus decode.
    pub(super) fn forward_eager_phase(
        &mut self,
        xs: &Tensor,
        attention_mask: Option<&Tensor>,
        offset: usize,
        phase: GraphPhase,
    ) -> CandleResult<Tensor> {
        forward_block(
            xs,
            &self.input_layernorm,
            &self.post_attention_layernorm,
            |hidden| {
                self.token_mixer
                    .forward(hidden, attention_mask, offset, phase)
            },
            |hidden| match phase {
                GraphPhase::Prefill => self.feed_forward.forward(hidden),
                GraphPhase::Decode => self.feed_forward.forward_decode(hidden),
            },
        )
    }

    /// Requires a whole-layer graph for GDN and an MLP graph for full attention.
    /// Attention, its norms and residuals execute outside the defined MLP graph.
    pub(crate) fn forward_required_graph(
        &mut self,
        xs: &Tensor,
        attention_mask: Option<&Tensor>,
        offset: usize,
        phase: GraphPhase,
    ) -> CandleResult<Tensor> {
        match &self.token_mixer {
            TokenMixer::Linear(_) => self.forward_gdn_graph(xs, phase),
            TokenMixer::Full(_) => {
                // GRAPH MODE, ATTENTION: attention/norms/residuals stay eager.
                // Check MLP eligibility on its actual normalized input, just as
                // in the original path (normalization may change contiguity).
                forward_block(
                    xs,
                    &self.input_layernorm,
                    &self.post_attention_layernorm,
                    |hidden| {
                        self.token_mixer
                            .forward(hidden, attention_mask, offset, phase)
                    },
                    |hidden| {
                        if !self.feed_forward.supports_layer_graph(hidden) {
                            candle::bail!(
                                "requested layer CUDA graph requires a compatible feed-forward input and kernel"
                            );
                        }
                        self.feed_forward.forward_graph(hidden, phase)
                    },
                )
            }
        }
    }

    /// Checks the construction-time mixer policy before the model enables
    /// shared BF16 slots. Layer-only graph selection is handled separately.
    pub(super) fn supports_shared_bf16_prefill(&self) -> bool {
        match &self.token_mixer {
            TokenMixer::Linear(gdn) => gdn.supports_inplace_prefill(),
            TokenMixer::Full(attention) => attention.supports_shared_bf16_prefill(),
        }
    }

    /// Binds complete BF16 prefill layers to the model's stable residual slot.
    pub(super) fn forward_bound_prefill(
        &mut self,
        activation: &Var,
        attention_branch: &Tensor,
        mask: &Tensor,
        offset: usize,
        resources: &Rc<crate::components::ProgramResources>,
    ) -> CandleResult<()> {
        match &mut self.token_mixer {
            TokenMixer::Linear(_) => self.forward_bound_gdn(activation),
            TokenMixer::Full(attention) => {
                let input = self.input_layernorm.normalize_fp32_residual(activation)?;
                attention.forward_with_output(
                    &input,
                    Some(mask),
                    offset,
                    Some((attention_branch, resources)),
                )?;
                self.replay_bound_attention(activation, attention_branch)
            }
        }
    }

    /// Clears stateful token-mixing caches; feed-forward modules are stateless.
    pub(crate) fn clear_cache(&mut self) {
        self.token_mixer.clear_cache();
    }

    /// Only full attention grows with context; DeltaNet already owns fixed state.
    pub(crate) fn reserve_kv_cache(&mut self, capacity: usize) -> CandleResult<()> {
        self.invalidate_prepared_reservation(capacity, false);
        if let TokenMixer::Full(layer) = &mut self.token_mixer {
            layer.reserve_kv_cache(capacity)?;
        }
        Ok(())
    }

    pub(crate) fn release_kv_cache(&mut self) {
        self.prepared_decode = None;
        if let TokenMixer::Full(layer) = &mut self.token_mixer {
            layer.release_kv_cache();
        }
    }

    pub(crate) fn set_kv_cache_capacity(
        &mut self,
        capacity: usize,
    ) -> CandleResult<()> {
        self.prepared_decode = None;
        if let TokenMixer::Full(layer) = &mut self.token_mixer {
            layer.set_kv_cache_capacity(capacity)?;
        }
        Ok(())
    }

    /// Returns this layer's `(KV bytes, prefill-workspace bytes)` per context
    /// token, using `chunk_size` query tokens for the workspace estimate. Full
    /// attention delegates to its head/dtype calculation. GDN contributes zero
    /// here because its fixed-size state is charged through separate headroom.
    pub(crate) fn kv_memory_per_token(
        &self,
        chunk_size: usize,
        variable_length: bool,
    ) -> CandleResult<(usize, usize)> {
        match &self.token_mixer {
            TokenMixer::Full(layer) => {
                layer.kv_memory_per_token(chunk_size, variable_length)
            }
            TokenMixer::Linear(_) => Ok((0, 0)),
        }
    }

    /// Supplies prepared attention requirements. Recurrent state is fixed size.
    pub(crate) fn prepared_attention_capacity(
        &self,
        prefill_rows: usize,
        context: usize,
    ) -> CandleResult<Option<crate::PreparedAttentionCapacity>> {
        match &self.token_mixer {
            TokenMixer::Full(layer) => {
                layer.prepared_attention_capacity(prefill_rows, context)
            }
            TokenMixer::Linear(_) => Ok(None),
        }
    }
}

#[cfg(test)]
mod test_support;
#[cfg(test)]
mod tests;
