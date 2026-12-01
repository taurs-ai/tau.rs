//! General-purpose gated grouped-query full attention.
//!
//! The implementation uses a doubled query projection for query values and an
//! output gate, centered per-head Q/K normalization, partial RoPE, grouped-query
//! attention, and an incremental KV cache. Single-token CUDA/BF16 decode consumes
//! grouped KV directly. Qualified prefill geometries also use shared KV
//! heads. The caller supplies the causal mask and selects the layer schedule.

mod capacity;
mod context;
mod cuda;
mod decode;
mod eager;
mod kv_cache;
mod prefill;

use self::kv_cache::KvCache;
use super::rms_norm::CenteredRmsNorm;
use super::rope::PartialRotaryEmbedding;
use crate::components::Linear;
#[cfg(test)]
use candle::{D, Module, Tensor};
use candle::{DType, Result as CandleResult};
use candle_nn::VarBuilder;
pub(crate) use capacity::fused_bf16_prefill_geometry;
#[cfg(test)]
pub(crate) use cuda::decode_storage::AttentionControlScope;
#[cfg(test)]
pub(in crate::components) use cuda::{
    linearize_prefill_pages, prefill_attention_probabilities, sigmoid_mul_fp32,
};
use std::sync::Arc;

/// Multiple one-row GEMV groups are reserved for contexts where history copies
/// dominate their launch overhead. Short decode retains the reference calculation.
const GROUPED_DECODE_MIN_CONTEXT: usize = 256;

/// Dimensions and numerical choices needed to construct gated full attention.
#[derive(Debug, Clone)]
pub(crate) struct GatedAttentionConfig {
    pub(crate) hidden_size: usize,
    pub(crate) num_query_heads: usize,
    pub(crate) num_key_value_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) projection_bias: bool,
    pub(crate) norm_eps: f64,
}

impl GatedAttentionConfig {
    /// Checks dimensions required by projections and grouped-query expansion.
    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.hidden_size == 0
            || self.num_query_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
        {
            return Err(
                "gated attention dimensions and head counts must be non-zero"
                    .to_owned(),
            );
        }
        if !self
            .num_query_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(
                "gated attention query heads must be divisible by key/value heads"
                    .to_owned(),
            );
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err(
                "gated attention normalization epsilon must be positive".to_owned()
            );
        }
        Ok(())
    }
}

/// Gated grouped-query attention with exclusively owned mutable cache state.
/// Deliberately not Clone: tensor clones would share the writable KV allocation.
/// The layer retains Q/K/V/output projections, per-head norms, shared rotary
/// tables, numerical policies and its request-local cache. forward handles eager
/// prefill/decode; preparation methods register the same stages into retained
/// programs for layer/full graphs. Cache reservation, validation and publication
/// methods let the model coordinate those programs without sharing writable state.
#[derive(Debug)]
pub(crate) struct GatedAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: CenteredRmsNorm,
    k_norm: CenteredRmsNorm,
    rotary: Arc<PartialRotaryEmbedding>,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    query_width: usize,
    optimize_kernel: bool,
    direct_bf16_prefill: bool,
    fused_bf16_prefill_attention: bool,
    flashinfer_attention: Option<tau_cuda_kernels::FlashInferAttention>,
    paged_attention: Option<tau_cuda_kernels::FlashInferAttention>,
    generation: Option<tau_cuda_kernels::FlashInferGeneration>,
    shared_prefill_tile: bool,
    attention_block_size: crate::AttentionBlockSize,
    fp8_decode_attention: crate::Fp8DecodeAttentionConfig,
    fused_decode_limit: Option<usize>,
    fp32_gate: bool,
    bf16_context_weights: bool,
    kv_cache: KvCache,
}

impl GatedAttention {
    /// Restores explicit normalized/rotated KV for an isolated layer comparison.
    /// Validation inputs use the same positions and history in both engines.
    #[cfg(test)]
    pub(crate) fn seed_validation_cache(
        &mut self,
        key: &Tensor,
        value: &Tensor,
        capacity: usize,
    ) {
        self.clear_cache();
        self.reserve_kv_cache(capacity).unwrap();
        if key.dim(2).unwrap() > 0 && self.kv_cache.paged {
            self.kv_cache.seed_validation_pages(key, value).unwrap();
        } else if key.dim(2).unwrap() > 0 {
            self.kv_cache
                .append(
                    &key.to_dtype(self.kv_cache.dtype).unwrap(),
                    &value.to_dtype(self.kv_cache.dtype).unwrap(),
                    0,
                )
                .unwrap();
        }
    }
    /// Reserves bucketed KV storage for prepared decode before any graph captures
    /// its addresses. The request's visible token limit remains exact.
    pub(crate) fn reserve_decode_cache(&mut self, capacity: usize) -> CandleResult<()> {
        self.validate_fused_cache_capacity(capacity)?;
        self.kv_cache.reserve_decode(capacity, true)
    }

    /// Predicts whether a reservation changes captured storage or its K layout.
    /// The model must drop the graph before growing or reinterpreting those buffers.
    pub(crate) fn decode_reservation_changes(
        &self,
        capacity: usize,
        graph: bool,
    ) -> bool {
        let allocation = self.kv_cache.reservation_capacity(capacity, graph);
        let paged = self.kv_cache.prefer_paged;
        allocation > self.kv_cache.capacity()
            || self.kv_cache.transposed_keys
                != (self.kv_cache.prefer_transposed_keys
                    && !paged
                    && !graph
                    && allocation >= 256)
    }
    /// Describes the KV allocation identities, capacity and K layout captured by
    /// a graph, so reuse can be rejected even when only the layout changes.
    pub(crate) fn decode_cache_key(
        &self,
    ) -> Option<(candle::TensorId, candle::TensorId, usize, bool)> {
        self.kv_cache.decode_buffers().map(|(k, v)| {
            (
                k.id(),
                v.id(),
                self.kv_cache.capacity(),
                self.kv_cache.transposed_keys,
            )
        })
    }

    /// Resolves the captured prefill storage, either for the active request or
    /// the next reservation. Decode captures always retain the linear buffers.
    pub(crate) fn prefill_cache_key(
        &self,
        reservation: Option<(usize, bool)>,
    ) -> Option<(candle::TensorId, candle::TensorId, usize, bool)> {
        let paged =
            reservation.map_or(self.kv_cache.paged, |_| self.kv_cache.prefer_paged);
        if paged {
            let (key, value) = self.kv_cache.prefill_pages.as_ref()?;
            let capacity = value.dims()[2];
            if reservation.is_some_and(|(needed, graph)| {
                capacity < self.kv_cache.page_reservation_capacity(needed, graph)
            }) {
                return None;
            }
            Some((key.id(), value.id(), capacity, false))
        } else {
            self.kv_cache.buffers.as_ref().map(|(k, v)| {
                (
                    k.id(),
                    v.id(),
                    self.kv_cache.capacity(),
                    self.kv_cache.transposed_keys,
                )
            })
        }
    }

    /// Reports whether CUDA decode requires a prepared FlashInfer launch.
    pub(crate) fn uses_flashinfer_generation(&self) -> bool {
        self.generation.is_some()
    }

    /// Reports whether this request will need to publish its prefix to decode.
    pub(crate) fn needs_decode_handoff(&self) -> bool {
        self.kv_cache.paged
            || (self.kv_cache.generation_paged && !self.kv_cache.decode_pages_active)
    }

    /// Publishes the live KV prefix before any prepared or eager decode reads.
    pub(crate) fn handoff_for_decode(&mut self) -> CandleResult<()> {
        self.kv_cache.publish_decode_prefix()
    }

    /// Test-only independent snapshots of the complete live KV prefix.
    #[cfg(test)]
    pub(crate) fn snapshot_current_state(&self) -> CandleResult<Vec<Tensor>> {
        let (key, value) = self.kv_cache.prefix()?;
        Ok(vec![key.copy()?, value.copy()?])
    }

    /// Loads a gated grouped-query attention layer and starts with an empty cache.
    pub(crate) fn new(
        cfg: &GatedAttentionConfig,
        rotary: Arc<PartialRotaryEmbedding>,
        options: crate::ModelLoadOptions,
        vb: VarBuilder,
    ) -> CandleResult<Self> {
        let optimize_kernel = options.optimize_kernel();
        if let Err(message) = cfg.validate() {
            candle::bail!("{message}")
        }
        if options.fp8_decode_attention().is_explicit() && cfg.head_dim > 256 {
            candle::bail!("FP8 attention tile override supports head widths up to 256")
        }
        let query_width = cfg.num_query_heads * cfg.head_dim;
        let kv_width = cfg.num_key_value_heads * cfg.head_dim;
        let eligible_dense_fused = options.fused_bf16_prefill_attention()
            && optimize_kernel
            && !options.fp8_weights()
            && vb.dtype() == DType::BF16
            && vb.device().is_cuda()
            && cfg.head_dim == 256
            && cfg.num_key_value_heads == 4
            && matches!(cfg.num_query_heads, 16 | 24);
        let shared_prefill_tile =
            options.shared_prefill_tile() && cfg.num_query_heads == 16;
        let fused_bf16_prefill_attention = eligible_dense_fused
            && (!options.paged_dense_prefill_attention() || shared_prefill_tile);
        let paged_dense_prefill_attention =
            eligible_dense_fused && !fused_bf16_prefill_attention;
        let paged_moe_prefill_attention = options.paged_moe_prefill_attention()
            && optimize_kernel
            && options.reference_precision()
            && !options.fp8_weights()
            && vb.dtype() == DType::BF16
            && vb.device().is_cuda()
            && cfg.num_query_heads == 16
            && cfg.num_key_value_heads == 2
            && cfg.head_dim == 256;
        let paged_prefill_attention =
            paged_dense_prefill_attention || paged_moe_prefill_attention;
        // Paged preparation writes Q and KV into the context kernel's layouts.
        let direct_bf16_prefill = !paged_prefill_attention
            && optimize_kernel
            && !options.fp8_weights()
            && !options.reference_precision()
            && vb.dtype() == DType::BF16
            && rotary.prepared_parameters().0.dtype() == DType::BF16
            && Self::qualified_bf16_prefill_layout(vb.device(), cfg);
        let mut flashinfer_attention = None;
        let mut paged_attention = None;
        if fused_bf16_prefill_attention || paged_prefill_attention {
            let stream = vb.device().as_cuda_device()?.cuda_stream();
            let context = stream.context();
            context.bind_to_thread().map_err(candle::Error::wrap)?;
            let (major, minor) =
                context.compute_capability().map_err(candle::Error::wrap)?;
            let arch = (10 * major + minor) as u32;
            if paged_prefill_attention {
                paged_attention = Some(
                    tau_cuda_kernels::FlashInferAttention::required_for_paged(arch)
                        .map_err(candle::Error::wrap)?,
                );
            } else {
                flashinfer_attention = Some(
                    tau_cuda_kernels::FlashInferAttention::required_for(arch)
                        .map_err(candle::Error::wrap)?,
                );
            }
        }
        let generation = if vb.device().is_cuda() && !options.native_decode_attention()
        {
            if options.fp8_weights() {
                candle::bail!(
                    "FlashInfer decode attention is not qualified for FP8 model weights; select --native-decode-attention"
                );
            }
            if vb.dtype() != DType::BF16 || !optimize_kernel || cfg.projection_bias {
                candle::bail!(
                    "FlashInfer decode attention requires optimized CUDA BF16 activations and bias-free projections; select --native-decode-attention for the reference"
                );
            }
            if options.fp8_decode_attention().is_explicit()
                || options.attention_block_size_override().is_some()
            {
                candle::bail!(
                    "native decode attention tuning requires --native-decode-attention"
                );
            }
            let stream = vb.device().as_cuda_device()?.cuda_stream();
            let context = stream.context();
            context.bind_to_thread().map_err(candle::Error::wrap)?;
            let (major, minor) =
                context.compute_capability().map_err(candle::Error::wrap)?;
            let sms = context.attribute(
                candle::cuda_backend::cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            ).map_err(candle::Error::wrap)?;
            Some(
                tau_cuda_kernels::FlashInferGeneration::required(
                    (10 * major + minor) as u32,
                    cfg.head_dim,
                    cfg.num_query_heads,
                    cfg.num_key_value_heads,
                    sms,
                )
                .map_err(candle::Error::wrap)?,
            )
        } else {
            None
        };
        let fused_decode_limit = options
            .fp8_decode_attention()
            .is_fused()
            .then(|| capacity::fused_decode_context_limit(vb.device(), false))
            .transpose()?;
        let model_context = rotary.max_sequence_length();
        let kv_cache = KvCache {
            prefer_paged: paged_attention.is_some(),
            generation_aligned: generation.is_some(),
            generation_paged: generation.is_some_and(
                tau_cuda_kernels::FlashInferGeneration::requires_paged_cache,
            ),
            decode_pages_active: false,
            decode_pages: None,
            paged: false,
            prefill_pages: None,
            buffers: None,
            transposed_keys: false,
            prefer_transposed_keys: generation.is_none()
                && optimize_kernel
                && vb.device().is_cuda()
                && vb.dtype() == DType::BF16,
            len: 0,
            request_limit: None,
            num_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            // Graph buckets may round odd requests up to the next power of two.
            // Their physical cache must fit the fused launch even for direct model callers.
            max_len: if generation.is_some() {
                model_context.min(tau_cuda_kernels::FlashInferGeneration::MAX_CONTEXT)
            } else {
                fused_decode_limit
                    .map_or(model_context, |limit| model_context.min(limit))
            },
            dtype: vb.dtype(),
            device: vb.device().clone(),
        };
        Ok(Self {
            q_proj: Linear::load(
                cfg.hidden_size,
                query_width * 2,
                cfg.projection_bias,
                options.fp8_weights(),
                options.fp8_prefill_kernel(),
                options.fp8_decode_kernel(),
                vb.pp("q_proj"),
            )?,
            k_proj: Linear::load(
                cfg.hidden_size,
                kv_width,
                cfg.projection_bias,
                options.fp8_weights(),
                options.fp8_prefill_kernel(),
                options.fp8_decode_kernel(),
                vb.pp("k_proj"),
            )?,
            v_proj: Linear::load(
                cfg.hidden_size,
                kv_width,
                cfg.projection_bias,
                options.fp8_weights(),
                options.fp8_prefill_kernel(),
                options.fp8_decode_kernel(),
                vb.pp("v_proj"),
            )?,
            o_proj: Linear::load(
                query_width,
                cfg.hidden_size,
                cfg.projection_bias,
                options.fp8_weights(),
                options.fp8_prefill_kernel(),
                options.fp8_decode_kernel(),
                vb.pp("o_proj"),
            )?,
            q_norm: CenteredRmsNorm::new(
                cfg.head_dim,
                cfg.norm_eps,
                optimize_kernel,
                vb.pp("q_norm"),
            )?,
            k_norm: CenteredRmsNorm::new(
                cfg.head_dim,
                cfg.norm_eps,
                optimize_kernel,
                vb.pp("k_norm"),
            )?,
            rotary,
            num_heads: cfg.num_query_heads,
            num_kv_heads: cfg.num_key_value_heads,
            num_kv_groups: cfg.num_query_heads / cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            query_width,
            optimize_kernel,
            direct_bf16_prefill,
            fused_bf16_prefill_attention,
            flashinfer_attention,
            paged_attention,
            generation,
            shared_prefill_tile,
            attention_block_size: options.attention_block_size(),
            fp8_decode_attention: options.fp8_decode_attention(),
            fused_decode_limit,
            fp32_gate: options.reference_precision(),
            bf16_context_weights: options.reference_precision()
                && cfg.num_query_heads / cfg.num_key_value_heads >= 4,
            kv_cache,
        })
    }

    /// Reserves the validated serving budget before any prompt tokens are processed.
    pub(crate) fn reserve_kv_cache(&mut self, capacity: usize) -> CandleResult<()> {
        self.validate_fused_cache_capacity(capacity)?;
        self.kv_cache.reserve(capacity)
    }

    /// Invalidates cached values while retaining storage for the next request.
    pub(crate) fn clear_cache(&mut self) {
        self.kv_cache.reset();
    }

    pub(crate) fn release_kv_cache(&mut self) {
        self.kv_cache.release();
    }

    pub(crate) fn set_kv_cache_capacity(
        &mut self,
        capacity: usize,
    ) -> CandleResult<()> {
        self.validate_fused_cache_capacity(capacity)?;
        self.kv_cache.set_capacity_limit(capacity)
    }
}

#[cfg(test)]
#[path = "gated_attention/tests.rs"]
mod tests;
