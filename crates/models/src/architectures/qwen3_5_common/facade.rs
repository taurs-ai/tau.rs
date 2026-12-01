//! Opaque family façades keep decoder/components private across the crate boundary.
//! TODO: evaluate whether generics is a better solution than macros.

use crate::{CausalLanguageModel, CudaGraphMode, CudaGraphStats};
use candle::{Device, Result, Tensor};
use tau_metrics::timing::DecodeTimer;

// Both wrappers contain exactly the existing model. Delegation is static: no
// boxing, per-token dispatch, extra buffers or changes to graph/state ownership.
macro_rules! hybrid_facade {
    ($name:ident, $inner:ty) => {
        /// Loaded family model with private architecture/component implementation.
        pub struct $name {
            inner: $inner,
        }

        impl $name {
            /// Numerical regression tests compare every retained KV/GDN tensor
            /// after prefill, chunk handoff and decode without exposing runtime
            /// internals in the public model interface.
            #[cfg(test)]
            pub(crate) fn snapshot_current_state(&self) -> Result<Vec<Tensor>> {
                self.inner.snapshot_current_state()
            }

            /// Installs aligned external state for an isolated decode replay.
            #[cfg(test)]
            pub(crate) fn seed_validation_state(
                &mut self,
                states: &[(Tensor, Tensor)],
                capacity: usize,
                early_products: Option<bool>,
            ) {
                self.inner
                    .seed_validation_state(states, capacity, early_products);
            }

            /// Wraps existing ownership after validated construction.
            pub(crate) fn from_inner(inner: $inner) -> Self {
                Self { inner }
            }
        }

        impl CausalLanguageModel for $name {
            fn prefill_spans(
                &self,
                prompt_tokens: usize,
                chunk_size: std::num::NonZeroUsize,
            ) -> Result<Vec<usize>> {
                self.inner.prefill_spans(prompt_tokens, chunk_size)
            }

            fn supports_graph_prefill_tail(&self) -> bool {
                self.inner.uses_prepared_flashinfer_prefill()
            }

            /// Reserves state using the model's existing capacity/lifetime rules.
            fn reserve_kv_cache(&mut self, capacity: usize) -> Result<()> {
                self.inner.reserve_kv_cache(capacity)
            }
            /// Preserves ordinary eager arithmetic for the supplied token chunk.
            fn forward(&mut self, input: &Tensor, offset: usize) -> Result<Tensor> {
                CausalLanguageModel::forward(&mut self.inner, input, offset)
            }
            /// Preserves chunk/tail dispatch and final-chunk logit selection.
            fn forward_prefill_chunk(
                &mut self,
                input: &Tensor,
                offset: usize,
                full_chunk: bool,
                last_chunk: bool,
            ) -> Result<Option<Tensor>> {
                CausalLanguageModel::forward_prefill_chunk(
                    &mut self.inner,
                    input,
                    offset,
                    full_chunk,
                    last_chunk,
                )
            }
            /// Delegates decode without treating one-token prefill as decode.
            fn forward_decode(
                &mut self,
                input: &Tensor,
                offset: usize,
            ) -> Result<Tensor> {
                CausalLanguageModel::forward_decode(&mut self.inner, input, offset)
            }
            /// Retains the allocation-free host-token graph replay entry point.
            fn forward_decode_token(
                &mut self,
                token: u32,
                offset: usize,
                device: &Device,
            ) -> Result<Tensor> {
                CausalLanguageModel::forward_decode_token(
                    &mut self.inner,
                    token,
                    offset,
                    device,
                )
            }
            /// Keeps event placement outside capture and after metadata preparation.
            fn forward_decode_token_timed(
                &mut self,
                token: u32,
                offset: usize,
                device: &Device,
                timing: &mut DecodeTimer,
            ) -> Result<Tensor> {
                CausalLanguageModel::forward_decode_token_timed(
                    &mut self.inner,
                    token,
                    offset,
                    device,
                    timing,
                )
            }
            /// Reports the model's actual graph enablement.
            fn cuda_graph_enabled(&self) -> bool {
                self.inner.cuda_graph_enabled()
            }
            /// Enables graph diagnostics before serving without changing execution.
            fn set_graph_tracing(&mut self, enabled: bool) {
                self.inner.set_graph_tracing(enabled);
            }
            /// Returns cumulative tracing counters without changing them.
            fn cuda_graph_counts(&self) -> CudaGraphStats {
                self.inner.cuda_graph_counts()
            }
            /// Clears sequence state while preserving existing graph/storage lifetimes.
            fn clear_kv_cache(&mut self) {
                self.inner.clear_cache();
            }
            /// Reports family geometry used by engine-level memory budgeting.
            fn kv_memory_per_token(&self, chunk: usize) -> Result<(usize, usize)> {
                self.inner.kv_memory_per_token(chunk)
            }
            /// Reports the startup requirements of the selected attention kernels.
            fn prepared_attention_capacity(
                &self,
                chunk_size: usize,
                context: usize,
            ) -> Result<Option<crate::PreparedAttentionCapacity>> {
                self.inner.prepared_attention_capacity(chunk_size, context)
            }
            /// Applies a validated engine budget before request storage is reserved.
            fn set_kv_cache_capacity(&mut self, capacity: usize) -> Result<()> {
                self.inner.set_kv_cache_capacity(capacity)
            }
            /// Selects requested coverage; model dispatch retains capability checks.
            fn set_cuda_graph(&mut self, mode: CudaGraphMode) {
                self.inner.set_cuda_graph(mode);
            }
        }
    };
}

// Use the defined macro (above) to generate implementations for dense and MoE models.
// E.g. other modules can access tau_models::Qwen3_5Model, which is backed by the internal
// model type crate::architectures::qwen3_5::Qwen3_5Model.
hybrid_facade!(Qwen3_5Model, crate::architectures::qwen3_5::Qwen3_5Model);
hybrid_facade!(
    Qwen3_5MoeModel,
    crate::architectures::qwen3_5_moe::Qwen3_5MoeModel
);
