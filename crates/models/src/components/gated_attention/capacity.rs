//! Attention capacity and workspace calculations shared by loading and launch planning.

use super::{GatedAttention, context, cuda::decode_storage};
use crate::components::cuda::program::error;
use candle::{DType, Result as CandleResult};

#[cfg(test)]
#[test]
fn prefill_context_limit_uses_the_score_matrix_rows_and_heads() {
    assert_eq!(prefill_score_context_limit(24, 2048), 43_690);
    assert_eq!(prefill_score_context_limit(16, 1024), 131_071);
    assert_eq!(prefill_score_context_limit(0, 2048), 0);
    assert_eq!(prefill_score_context_limit(16, usize::MAX), 0);
}

/// Selects the aligned prefill geometries qualified against grouped BF16 GEMM.
/// Irregular live prefixes keep their original reduction and workspace policy.
pub(crate) fn fused_bf16_prefill_geometry(rows: usize, live: usize) -> bool {
    (512..=2048).contains(&rows)
        && rows.is_multiple_of(64)
        && live <= 4096
        && live.is_multiple_of(64)
}

/// The materialized prefill score and probability kernels index signed i32
/// elements. Their capacity depends on the actual query tile and head count.
pub(crate) fn prefill_score_context_limit(heads: usize, rows: usize) -> usize {
    heads
        .checked_mul(rows)
        .and_then(|q| (i32::MAX as usize).checked_div(q))
        .unwrap_or(0)
}

/// Resolves the split decoder's capacity using the compiled combiner's
/// dynamic shared-memory limit and the producer's grid-Y limit.
pub(crate) fn split_decode_context_limit(
    device: &candle::Device,
    block_size: crate::AttentionBlockSize,
    bf16_products: bool,
) -> CandleResult<usize> {
    let stream = device.as_cuda_device()?.cuda_stream();
    stream.context().bind_to_thread().map_err(error)?;
    let splits =
        tau_cuda_kernels::decode_attention_max_splits(bf16_products).map_err(error)?;
    Ok(splits
        .saturating_mul(block_size.tokens())
        .min(i32::MAX as usize))
}

/// Shared by decode registration and startup memory accounting. Each tile
/// stores a maximum, a softmax sum and one FP32 partial vector per head.
pub(crate) fn split_decode_workspace_shape(
    heads: usize,
    dim: usize,
    capacity: usize,
    block_size: crate::AttentionBlockSize,
) -> [usize; 3] {
    [heads, capacity.div_ceil(block_size.tokens()), dim + 2]
}

/// Resolves the context supported by the loaded fused decoder on this device.
/// The observed test variant uses its own function attributes.
pub(crate) fn fused_decode_context_limit(
    device: &candle::Device,
    observed: bool,
) -> CandleResult<usize> {
    let stream = device.as_cuda_device()?.cuda_stream();
    stream.context().bind_to_thread().map_err(error)?;
    tau_cuda_kernels::fused_attention_context_limit(observed).map_err(error)
}

impl GatedAttention {
    /// Rejects oversized direct model reservations before growing cache storage.
    pub(super) fn validate_fused_cache_capacity(
        &self,
        capacity: usize,
    ) -> CandleResult<()> {
        if let Some(limit) = self.fused_decode_limit
            && capacity > limit
        {
            candle::bail!(
                "fused FP8 decode attention capacity {capacity} exceeds the {limit}-token launch limit"
            );
        }
        Ok(())
    }

    /// Returns `(persistent KV bytes, estimated prefill-workspace bytes)` charged
    /// for each context token in a batch-one request. Multiplying each value by
    /// the context length estimates its storage cost; `chunk_size` is the number
    /// of query tokens processed together during prefill.
    ///
    /// Prepared grouped attention reuses each BF16 score slot for probability
    /// storage. Qualified eager grouped attention uses separate BF16 slots.
    /// Both share one causal mask. Fixed graph, GDN and projection workspace
    /// is charged through the engine's separate headroom.
    pub(crate) fn kv_memory_per_token(
        &self,
        chunk_size: usize,
        in_place_probabilities: bool,
    ) -> CandleResult<(usize, usize)> {
        let bytes = self.kv_cache.dtype.size_in_bytes();
        // Charge both retained layouts when paged prefill is available.
        let kv = self
            .num_kv_heads
            .checked_mul(self.head_dim)
            .and_then(|n| n.checked_mul(bytes))
            .and_then(|n| {
                n.checked_mul(
                    if self.kv_cache.prefer_paged || self.kv_cache.generation_paged {
                        4
                    } else {
                        2
                    },
                )
            });
        let eager_grouped = self.optimize_kernel
            && self.rotary.prepared_parameters().0.device().is_cuda()
            && self.kv_cache.dtype == DType::BF16
            && self.head_dim == 256
            && matches!(self.num_heads, 16 | 24)
            && matches!(self.num_kv_heads, 2 | 4)
            && chunk_size <= context::BF16_GROUPED_PREFILL_CHUNK;
        let workspace = if in_place_probabilities || eager_grouped {
            let slots = if in_place_probabilities { 1 } else { 2 };
            self.num_heads
                .checked_mul(slots)
                .and_then(|n| n.checked_add(1))
                .and_then(|n| n.checked_mul(chunk_size))
                .and_then(|n| n.checked_mul(bytes))
        } else {
            self.legacy_prefill_workspace_per_token(chunk_size, bytes)
        };
        match (kv, workspace) {
            (Some(kv), Some(workspace)) => Ok((kv, workspace)),
            _ => candle::bail!("KV memory estimate overflow"),
        }
    }

    /// Resolves startup limits from the same tile sizes and buffer sizes used
    /// by the prepared attention builders. Recurrent layers do not call this.
    pub(crate) fn prepared_attention_capacity(
        &self,
        prefill_rows: usize,
        context: usize,
    ) -> CandleResult<Option<crate::PreparedAttentionCapacity>> {
        if !self.supports_prepared_operators() {
            return Ok(None);
        }
        let device = self.q_proj.weight().device();
        let prefill_limit = prefill_score_context_limit(self.num_heads, prefill_rows);
        let actual_context = context.min(prefill_limit);
        if let Some(generation) = self.generation {
            use tau_cuda_kernels::FlashInferGeneration as Generation;
            return Ok(Some(crate::PreparedAttentionCapacity {
                max_context: prefill_limit.min(Generation::MAX_CONTEXT),
                prefill_rows,
                decode_workspace_bytes: Generation::SCRATCH_BYTES
                    + actual_context.div_ceil(Generation::PAGE_TOKENS)
                        * size_of::<u32>()
                    + generation.counter_words(self.num_kv_heads) * size_of::<u32>(),
            }));
        }
        let (decode_limit, workspace_elements) = if self.q_proj.is_fp8() {
            let profile = decode_storage::resolve_profile(
                device,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                actual_context,
                self.fp8_decode_attention,
            )?;
            if let Some(profile) = profile {
                let limit =
                    decode_storage::staged_decode_context_limit(device, profile)?;
                // Two BF16 matrices occupy the same bytes as this many FP32 elements.
                (limit, self.num_heads.checked_mul(actual_context.min(limit)))
            } else {
                let limit = self.fused_decode_limit.ok_or_else(|| {
                    candle::Error::Msg(
                        "missing fused FP8 decode launch limit".to_owned(),
                    )
                })?;
                (limit, Some(0))
            }
        } else {
            let limit = split_decode_context_limit(
                device,
                self.attention_block_size,
                self.bf16_context_weights,
            )?;
            let shape = split_decode_workspace_shape(
                self.num_heads,
                self.head_dim,
                actual_context.min(limit),
                self.attention_block_size,
            );
            (
                limit,
                shape.into_iter().try_fold(1usize, usize::checked_mul),
            )
        };
        let decode_workspace_bytes = workspace_elements
            .and_then(|n| n.checked_mul(DType::F32.size_in_bytes()))
            .ok_or_else(|| {
                candle::Error::Msg("prepared decode workspace size overflow".to_owned())
            })?;
        Ok(Some(crate::PreparedAttentionCapacity {
            max_context: prefill_limit.min(decode_limit),
            prefill_rows,
            decode_workspace_bytes,
        }))
    }

    /// Charges expanded KV and the materialized score/cast intermediates used
    /// by reference attention. FP8 keeps this budget until separately qualified.
    fn legacy_prefill_workspace_per_token(
        &self,
        chunk_size: usize,
        bytes: usize,
    ) -> Option<usize> {
        // Twice the three expanded K/V/transposed-K outputs, allowing copy overlap.
        let copies = self
            .num_heads
            .checked_mul(self.head_dim)?
            .checked_mul(bytes)?
            .checked_mul(6)?;
        // Allow four model-dtype and four FP32 score-sized buffers, plus the mask.
        let score_bytes = bytes.checked_mul(4)?.checked_add(16)?;
        let scores = self
            .num_heads
            .checked_mul(chunk_size)?
            .checked_mul(score_bytes)?;
        let mask = chunk_size.checked_mul(bytes + 4)?;
        copies.checked_add(scores)?.checked_add(mask)
    }
}
