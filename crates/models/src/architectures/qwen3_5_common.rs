//! Configuration and composition shared by dense and MoE Qwen3.5 models.
//!
//! The family façades retain exact checkpoint dispatch, wrapper layouts, and
//! feed-forward choices. This module owns the hybrid text-decoder contract common
//! to both variants.

mod config;
mod decoder;
pub(crate) mod facade;
mod model;
mod tensors;

pub(crate) use config::{HybridLayerType, HybridTextConfig};
pub(crate) use model::HybridCausalLm;
pub(crate) use tensors::hybrid_text_tensor_specs;

use crate::{CausalLanguageModel, CudaGraphStats, PreparedAttentionCapacity};
use candle::Tensor;
use tau_metrics::timing::DecodeTimer;

impl<F> CausalLanguageModel for HybridCausalLm<F>
where
    F: crate::components::GraphFeedForward,
{
    /// Supplies the existing family geometry to the runtime's budget policy.
    fn kv_memory_per_token(&self, chunk: usize) -> candle::Result<(usize, usize)> {
        HybridCausalLm::kv_memory_per_token(self, chunk)
    }

    /// Supplies startup requirements from the active prepared kernels.
    fn prepared_attention_capacity(
        &self,
        chunk_size: usize,
        context: usize,
    ) -> candle::Result<Option<PreparedAttentionCapacity>> {
        HybridCausalLm::prepared_attention_capacity(self, chunk_size, context)
    }

    /// Preserves the model's pre-allocation capacity validation.
    fn set_kv_cache_capacity(&mut self, capacity: usize) -> candle::Result<()> {
        HybridCausalLm::set_kv_cache_capacity(self, capacity)
    }

    /// Retains the current model-owned graph invalidation and selection rules.
    fn set_cuda_graph(&mut self, mode: crate::CudaGraphMode) {
        HybridCausalLm::set_cuda_graph(self, mode);
    }

    /// Delegates the exact replay boundary to the hybrid model's graph owner.
    fn forward_decode_token_timed(
        &mut self,
        token: u32,
        offset: usize,
        _device: &candle::Device,
        timing: &mut DecodeTimer,
    ) -> candle::Result<Tensor> {
        HybridCausalLm::forward_decode_token_timed(self, token, offset, timing)
    }

    /// Preserves the host-token entry point so eligible hybrid models update
    /// retained metadata and replay without first allocating an input tensor.
    fn forward_decode_token(
        &mut self,
        token: u32,
        offset: usize,
        _device: &candle::Device,
    ) -> candle::Result<Tensor> {
        HybridCausalLm::forward_decode_token(self, token, offset)
    }
    fn prefill_spans(
        &self,
        prompt_tokens: usize,
        chunk_size: std::num::NonZeroUsize,
    ) -> candle::Result<Vec<usize>> {
        HybridCausalLm::prefill_spans(self, prompt_tokens, chunk_size)
    }

    fn supports_graph_prefill_tail(&self) -> bool {
        self.uses_prepared_flashinfer_prefill()
    }

    fn reserve_kv_cache(&mut self, capacity: usize) -> candle::Result<()> {
        HybridCausalLm::reserve_kv_cache(self, capacity)
    }

    /// Delegates eager evaluation to tau.rs's shared Qwen3.5 hybrid model.
    fn forward(&mut self, input: &Tensor, offset: usize) -> candle::Result<Tensor> {
        HybridCausalLm::forward_eager(self, input, offset)
    }

    /// Clears attention and DeltaNet state in the hybrid model.
    fn clear_kv_cache(&mut self) {
        HybridCausalLm::clear_cache(self);
    }

    fn forward_prefill_chunk(
        &mut self,
        input: &Tensor,
        offset: usize,
        full_chunk: bool,
        last_chunk: bool,
    ) -> candle::Result<Option<Tensor>> {
        HybridCausalLm::forward_prefill_chunk(
            self, input, offset, full_chunk, last_chunk,
        )
    }

    fn forward_decode(
        &mut self,
        input: &Tensor,
        offset: usize,
    ) -> candle::Result<Tensor> {
        // Delegate to HybridCausalLm's decode dispatch.
        HybridCausalLm::forward_decode(self, input, offset)
    }

    fn cuda_graph_enabled(&self) -> bool {
        HybridCausalLm::cuda_graph_enabled(self)
    }

    fn set_graph_tracing(&mut self, enabled: bool) {
        HybridCausalLm::set_graph_tracing(self, enabled);
    }

    /// Exposes the hybrid model's combined complete-forward and per-layer graph
    /// counters to the shared generation loop without changing their scope.
    fn cuda_graph_counts(&self) -> CudaGraphStats {
        HybridCausalLm::cuda_graph_counts(self)
    }
}
