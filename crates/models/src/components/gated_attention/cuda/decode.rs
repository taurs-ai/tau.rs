//! Prepared full-attention decode launches and their operand contracts.

use super::super::capacity::{
    fused_decode_context_limit, split_decode_context_limit,
    split_decode_workspace_shape,
};
use super::decode_storage;
use crate::components::cuda::program::{NativeOpKind, PreparedProgram, error};
use candle::{DType, Result, Tensor};

impl PreparedProgram {
    /// Prepares grouped-query attention over retained KV without expanding heads.
    /// Fixed FP32 scratch holds each selected tile's maximum, softmax sum and
    /// context; a combine kernel merges tiles when capacity exceeds one tile.
    /// Metadata limits reads to the live prefix even when storage is larger.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &mut self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        metadata: &Tensor,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        capacity: usize,
        transposed: bool,
        block_size: crate::AttentionBlockSize,
        bf16_products: bool,
    ) -> Result<Tensor> {
        validate_geometry(query, key, value, heads, kv_heads, dim, capacity)?;
        let limit =
            split_decode_context_limit(self.device(), block_size, bf16_products)?;
        if capacity > limit {
            candle::bail!(
                "split decode attention capacity {capacity} exceeds the {limit}-token launch limit for {}-token tiles",
                block_size.tokens()
            );
        }
        let output = self.buffer((1, 1, heads * dim))?;
        let workspace = Tensor::zeros(
            &split_decode_workspace_shape(heads, dim, capacity, block_size)[..],
            DType::F32,
            self.device(),
        )?;
        self.operation(
            output,
            &[query, key, value, &workspace, metadata],
            NativeOpKind::Attention {
                heads: heads as i32,
                kv_heads: kv_heads as i32,
                dim: dim as i32,
                capacity: capacity as i32,
                transposed: i32::from(transposed),
                block_size: block_size.tokens() as i32,
                bf16_products: i32::from(bf16_products),
            },
        )
    }

    /// Exercises the explicit fused attention control in numerical tests. Production callers pass their layer's immutable request to the
    /// configurable builder below; both use the same storage and dispatch logic.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn attention_fused_with_bf16_stores(
        &mut self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        metadata: &Tensor,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        capacity: usize,
        transposed: bool,
    ) -> Result<Tensor> {
        self.attention_with_bf16_stores_config(
            query,
            key,
            value,
            metadata,
            heads,
            kv_heads,
            dim,
            capacity,
            transposed,
            crate::Fp8DecodeAttentionConfig::parse("fused", "auto").unwrap(),
        )
    }

    /// Reserves attention's output and records the native-FP8 model policy.
    /// Q/K/V stay BF16, including QK/scaling/probability storage boundaries.
    /// Dynamic position metadata limits reads to live KV. This keeps subsequent
    /// FP8 quantizers on the eager arithmetic policy; it does not select graphs.
    /// Cold preparation requires a measured automatic profile, exact tile
    /// overrides, or the explicit fused control before capture or execution.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_with_bf16_stores_config(
        &mut self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        metadata: &Tensor,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        capacity: usize,
        transposed: bool,
        request: crate::Fp8DecodeAttentionConfig,
    ) -> Result<Tensor> {
        #[cfg(test)]
        if let Some(mode) = decode_storage::selected() {
            let control = decode_storage::PreparedDecodeAttention::with_profile(
                self,
                query,
                key,
                value,
                metadata,
                heads,
                kv_heads,
                dim,
                capacity,
                transposed,
                mode,
                false,
                decode_storage::selected_profile(),
            )?;
            return Ok(control.context);
        }
        if let Some(profile) = decode_storage::resolve_profile(
            self.device(),
            heads,
            kv_heads,
            dim,
            capacity,
            request,
        )? {
            if request.is_explicit() {
                eprintln!(
                    "tau-models FP8 decode attention: QK={} context tokens, PV={} output features, eight-partial PV accumulation",
                    profile.context_tile(),
                    profile.feature_tile()
                );
            }
            return Ok(decode_storage::PreparedDecodeAttention::with_profile(
                self,
                query,
                key,
                value,
                metadata,
                heads,
                kv_heads,
                dim,
                capacity,
                transposed,
                tau_cuda_kernels::DecodeAttentionExecution::PartialThreePass,
                false,
                profile,
            )?
            .context);
        }
        self.attention_fused_bf16_stores(
            query, key, value, metadata, heads, kv_heads, dim, capacity, transposed,
        )
    }

    /// Runs the explicit fused decode control. It owns no stage buffers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_fused_bf16_stores(
        &mut self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        metadata: &Tensor,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        capacity: usize,
        transposed: bool,
    ) -> Result<Tensor> {
        validate_geometry(query, key, value, heads, kv_heads, dim, capacity)?;
        let limit = fused_decode_context_limit(self.device(), false)?;
        if capacity > limit {
            candle::bail!(
                "fused FP8 decode attention capacity {capacity} exceeds the {limit}-token launch limit"
            );
        }
        let output = self.buffer((1, 1, heads * dim))?;
        self.operation(
            output,
            &[query, key, value, metadata],
            NativeOpKind::AttentionBf16Storage {
                heads: i32::try_from(heads).map_err(error)?,
                kv_heads: i32::try_from(kv_heads).map_err(error)?,
                dim: dim as i32,
                capacity: capacity as i32,
                transposed: i32::from(transposed),
            },
        )
    }
    /// Fuses Q extraction, Q/K norm, partial RoPE and KV append into one launch.
    /// All outputs are retained before capture; metadata supplies the live position.
    /// Cache buffers remain exclusively owned and serialized by the model.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_prepare(
        &mut self,
        query_gate: &Tensor,
        key: &Tensor,
        value: &Tensor,
        query_norm: (&Tensor, f64),
        key_norm: (&Tensor, f64),
        rotary: (&Tensor, &Tensor, usize),
        cache: (&Tensor, &Tensor),
        metadata: &Tensor,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        capacity: usize,
        layout: tau_cuda_kernels::DecodeKvLayout,
    ) -> Result<Tensor> {
        let (query_weight, query_epsilon) = query_norm;
        let (key_weight, key_epsilon) = key_norm;
        let (cos, sin, rotary_dim) = rotary;
        let (cached_key, cached_value) = cache;
        let query_width = heads
            .checked_mul(dim)
            .ok_or_else(|| error("Q size overflow"))?;
        let kv_width = kv_heads
            .checked_mul(dim)
            .ok_or_else(|| error("KV size overflow"))?;
        if heads == 0
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || dim == 0
            || dim > 256
            || capacity == 0
            || i32::try_from(capacity).is_err()
            || query_width.checked_mul(2) != Some(query_gate.elem_count())
            || kv_width != key.elem_count()
            || kv_width != value.elem_count()
            || query_weight.elem_count() != dim
            || key_weight.elem_count() != dim
            || kv_width.checked_mul(capacity) != Some(cached_key.elem_count())
            || cached_key.elem_count() != cached_value.elem_count()
            || rotary_dim == 0
            || rotary_dim > dim
            || !rotary_dim.is_multiple_of(2)
            || cos.dims() != sin.dims()
            || cos.dims().len() != 2
            || cos.dims()[0] == 0
            || cos.dims()[1] != rotary_dim / 2
            || [query_epsilon, key_epsilon].iter().any(|e| {
                !e.is_finite()
                    || *e <= 0.0
                    || *e > f64::from(f32::MAX)
                    || (*e as f32) == 0.0
            })
        {
            candle::bail!("invalid prepared attention preparation contract")
        }
        let output = self.buffer((1, 1, query_width))?;
        self.operation(
            output,
            &[
                query_gate,
                key,
                value,
                query_weight,
                key_weight,
                cos,
                sin,
                cached_key,
                cached_value,
                metadata,
            ],
            NativeOpKind::AttentionPrepare {
                heads: i32::try_from(heads).map_err(error)?,
                kv_heads: i32::try_from(kv_heads).map_err(error)?,
                dim: dim as i32,
                capacity: capacity as i32,
                rotary: rotary_dim as i32,
                layout,
                fp32_rope: i32::from(cos.dtype() == DType::F32),
                query_epsilon: query_epsilon as f32,
                key_epsilon: key_epsilon as f32,
            },
        )
    }
}

impl PreparedProgram {
    /// Dispatches the selected FlashInfer image over its retained KV addresses.
    /// Only live length changes on replay. XQA views linear buffers as pages;
    /// TRT-LLM GEN reads physically page-major buffers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn flashinfer_generation(
        &mut self,
        generation: tau_cuda_kernels::FlashInferGeneration,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        metadata: &Tensor,
        heads: usize,
        kv_heads: usize,
        transposed: bool,
    ) -> Result<Tensor> {
        use tau_cuda_kernels::FlashInferGeneration;
        let capacity = value.dim(2)?;
        let page = FlashInferGeneration::PAGE_TOKENS;
        validate_geometry(query, key, value, heads, kv_heads, 256, capacity)?;
        if transposed
            || capacity == 0
            || !capacity.is_multiple_of(page)
            || capacity > FlashInferGeneration::MAX_CONTEXT
            || metadata.dims() != [3]
            || metadata.dtype() != DType::U32
            || !metadata.is_contiguous()
            || [query, key, value].iter().any(|actual| {
                !actual.is_contiguous()
                    || actual.dtype() != DType::BF16
                    || !actual.device().same_device(self.device())
            })
            || !metadata.device().same_device(self.device())
        {
            candle::bail!(
                "FlashInfer decode requires a page-aligned BF16 cache and three-word decode metadata"
            );
        }
        let page_ids = Tensor::from_vec(
            (0..u32::try_from(capacity / page).map_err(error)?).collect::<Vec<_>>(),
            capacity / page,
            self.device(),
        )?;
        let semaphores = Tensor::zeros(
            generation.counter_words(kv_heads),
            DType::U32,
            self.device(),
        )?;
        let scratch = Tensor::zeros(
            FlashInferGeneration::SCRATCH_BYTES,
            DType::U8,
            self.device(),
        )?;
        let output = self.buffer((1, 1, heads * 256))?;
        self.enqueue_into(
            output,
            &[
                query,
                key,
                value,
                &page_ids,
                metadata,
                &semaphores,
                &scratch,
            ],
            Box::new(move |p, out, d| {
                // SAFETY: All views are contiguous and retained in the plan. The
                // metadata owner updates the live length before each replay.
                unsafe {
                    generation.launch(
                        p[0] as *const _,
                        p[1] as *const _,
                        p[2] as *const _,
                        p[3] as *const _,
                        (p[4] as *const u32).add(2),
                        out as *mut _,
                        p[5] as *mut _,
                        p[6] as *mut _,
                        heads as i32,
                        kv_heads as i32,
                        capacity as i32,
                        d.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(error)
            }),
        )
    }
}

/// Rejects unsupported dimensions before either attention policy reserves slots.
/// Device/dtype/layout checks remain with PreparedProgram's operation registrar.
pub(super) fn validate_geometry(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    capacity: usize,
) -> Result<()> {
    if heads == 0
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
        || dim == 0
        || dim > 256
        || capacity == 0
        || i32::try_from(capacity).is_err()
        || heads.checked_mul(dim) != Some(query.elem_count())
        || kv_heads
            .checked_mul(dim)
            .and_then(|n| n.checked_mul(capacity))
            != Some(key.elem_count())
        || key.elem_count() != value.elem_count()
    {
        candle::bail!("unsupported prepared attention dimensions")
    }
    Ok(())
}
