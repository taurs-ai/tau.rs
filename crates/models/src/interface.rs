//! Shared contract for executing a loaded model.
//!
//! The engine uses this interface to run prefill and decode, set cache capacity,
//! reserve and reset sequence state, and request or observe graph execution.
//! Architecture and component implementations own the underlying state.

mod graph;

pub use graph::CudaGraphStats;
pub(crate) use graph::GraphPhase;

use candle::Tensor as CandleTensor;
use tau_metrics::timing::DecodeTimer;

/// Splits a request into positive outer span lengths before model-specific checks.
pub(crate) fn prefill_span_lengths(
    tokens: usize,
    limit: std::num::NonZeroUsize,
) -> Vec<usize> {
    let span = limit.get();
    let full = tokens / span;
    let tail = tokens % span;
    let mut lengths = vec![span; full];
    if tail != 0 {
        lengths.push(tail);
    }
    lengths
}

/// Minimal model operations required by the shared autoregressive runtime.
///
/// The trait is local to tau.rs, so Candle's family-specific model types can
/// implement it without wrappers. Chat formatting and model loading remain outside
/// this interface because those behaviors differ by model family.
pub trait CausalLanguageModel {
    /// Indicates whether the configured graph prefill accepts partial chunks.
    fn supports_graph_prefill_tail(&self) -> bool {
        false
    }

    /// Returns the validated prefill spans before the request advances cache state.
    fn prefill_spans(
        &self,
        prompt_tokens: usize,
        chunk_size: std::num::NonZeroUsize,
    ) -> candle::Result<Vec<usize>> {
        Ok(prefill_span_lengths(prompt_tokens, chunk_size))
    }

    /// Reserve the request's prompt/output budget where the model supports it.
    /// Candle-owned model families keep their existing allocation policy.
    fn reserve_kv_cache(&mut self, _capacity: usize) -> candle::Result<()> {
        Ok(())
    }

    /// Evaluates one token chunk at the supplied cache offset.
    fn forward(
        &mut self,
        input: &CandleTensor,
        offset: usize,
    ) -> candle::Result<CandleTensor>;

    /// Evaluates a prompt chunk, retaining its state and returning logits only
    /// for the last chunk. Families without prefill graphs use ordinary forward.
    fn forward_prefill_chunk(
        &mut self,
        input: &CandleTensor,
        offset: usize,
        _full_chunk: bool,
        last_chunk: bool,
    ) -> candle::Result<Option<CandleTensor>> {
        let logits = self.forward(input, offset)?;
        Ok(last_chunk.then_some(logits))
    }

    /// Decode is explicit: shape alone cannot distinguish a one-token prompt.
    fn forward_decode(
        &mut self,
        input: &CandleTensor,
        offset: usize,
    ) -> candle::Result<CandleTensor> {
        self.forward(input, offset)
    }

    /// Accepts a host token at the generation boundary. The default builds the
    /// ordinary one-token input; models with retained graph metadata can override
    /// it to avoid that per-step device allocation.
    fn forward_decode_token(
        &mut self,
        token: u32,
        offset: usize,
        device: &candle::Device,
    ) -> candle::Result<CandleTensor> {
        let input = CandleTensor::new(&[[token]], device)?;
        self.forward_decode(&input, offset)
    }

    /// Times an ordinary decode with input allocation outside the GPU interval.
    /// Models with retained metadata override this to place events after their
    /// state preparation and any complete-graph capture.
    fn forward_decode_token_timed(
        &mut self,
        token: u32,
        offset: usize,
        device: &candle::Device,
        timing: &mut DecodeTimer,
    ) -> candle::Result<CandleTensor> {
        let input = CandleTensor::new(&[[token]], device)?;
        timing.begin_forward("model_forward")?;
        let logits = self.forward_decode(&input, offset)?;
        timing.end_forward()?;
        Ok(logits)
    }

    fn cuda_graph_enabled(&self) -> bool {
        false
    }

    /// Configures optional graph diagnostics before inference begins. The engine
    /// calls this once from --tracing; direct model validation may opt in too.
    /// This changes observation only, never graph coverage, buffers or arithmetic.
    fn set_graph_tracing(&mut self, _enabled: bool) {}

    /// Snapshots capture/replay counters for traced per-step activity checks. Models
    /// without graph support return zero; generation subtracts the before-step
    /// snapshot from the after-step snapshot to identify actual graph execution.
    fn cuda_graph_counts(&self) -> CudaGraphStats {
        CudaGraphStats::default()
    }

    /// Clears sequence state before processing an unrelated request.
    fn clear_kv_cache(&mut self);

    /// Returns per-token KV/workspace bytes; legacy families retain their policy.
    fn kv_memory_per_token(
        &self,
        _prefill_chunk: usize,
    ) -> candle::Result<(usize, usize)> {
        Ok((0, 0))
    }

    /// Plans context validation and retained decode scratch for prepared attention.
    /// Families without prepared attention leave this to their own execution path.
    fn prepared_attention_capacity(
        &self,
        _chunk_size: usize,
        _context: usize,
    ) -> candle::Result<Option<PreparedAttentionCapacity>> {
        Ok(None)
    }

    /// Applies a capacity budget where supported, before request reservation.
    fn set_kv_cache_capacity(&mut self, _capacity: usize) -> candle::Result<()> {
        Ok(())
    }

    /// Selects requested graph coverage; unsupported families stay eager.
    fn set_cuda_graph(&mut self, _mode: crate::CudaGraphMode) {}
}

/// Startup requirements for the prepared attention kernels selected by a model.
/// The server validates the requested context against `max_context`, charges
/// decode scratch alongside retained prefill buffers, then reserves cache on demand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreparedAttentionCapacity {
    pub max_context: usize,
    pub prefill_rows: usize,
    pub decode_workspace_bytes: usize,
}
