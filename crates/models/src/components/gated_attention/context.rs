//! Eager attention dispatch over normalized queries and live retained KV.
//! Eligible prefill maps shared KV heads directly. BF16 retains its established
//! score rounding and softmax. Projection, RoPE and cache append stay
//! with the layer; prepared prefill registration lives in the sibling module.

use super::capacity::prefill_score_context_limit;
use super::cuda::{
    cached_qk, prefill_attention_probabilities, prefill_pv::grouped_prefill_pv_eager,
};
use super::{GROUPED_DECODE_MIN_CONTEXT, GatedAttention};
use crate::components::cuda;
use candle::{DType, Result as CandleResult, Tensor};

pub(super) const BF16_GROUPED_PREFILL_CHUNK: usize = 256;

impl GatedAttention {
    /// Computes attention from already normalized/rotated Q and live cached K/V.
    /// Kept separate so tests can exercise head mapping and capacity strides directly.
    pub(super) fn attention_context(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> CandleResult<Tensor> {
        let grouped_decode =
            self.supports_grouped_decode(query, key, value, attention_mask);
        #[cfg(test)]
        crate::test_support::tensor_capture::host(
            "attention-grouped",
            vec![1],
            vec![f32::from(u8::from(grouped_decode))],
        );
        if grouped_decode {
            let query = query.contiguous()?.reshape((
                1,
                self.num_kv_heads,
                self.num_kv_groups,
                self.head_dim,
            ))?;
            let key_transposed = key.transpose(2, 3)?;
            let scale = 1.0 / (self.head_dim as f64).sqrt();
            let mut contexts = Vec::with_capacity(self.num_kv_groups);
            for group in 0..self.num_kv_groups {
                // Preserve one matrix row per query so cuBLAS retains the GEMV
                // reduction contract. KV head batches read the retained strides.
                let query = query.narrow(2, group, 1)?;
                let scores = (cached_qk(&query, &key_transposed)? * scale)?;
                let probabilities =
                    candle_nn::ops::softmax_last_dim(&scores.to_dtype(DType::F32)?)?
                        .to_dtype(value.dtype())?;
                contexts.push(probabilities.matmul(value)?);
            }
            // Pack only this token's output, never the complete K/V history.
            return Tensor::cat(&contexts, 2)?.reshape((1, 1, self.query_width));
        }
        let (batch_size, _, sequence_length, _) = query.dims4()?;
        self.attention_context_heads(query, key, value, attention_mask)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch_size, sequence_length, self.query_width))
    }

    /// Computes the ordinary grouped or expanded-head attention path and leaves
    /// the context head-major for the direct prefill gate or the standard pack.
    pub(super) fn attention_context_heads(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> CandleResult<Tensor> {
        let (batch_size, _, sequence_length, _) = query.dims4()?;
        let fp8_grouped = self.q_proj.is_fp8()
            && self.optimize_kernel
            && query.device().is_cuda()
            && query.dtype() == DType::BF16
            && batch_size == 1
            && sequence_length > 1;
        let bf16_grouped = !self.q_proj.is_fp8()
            && self.supports_grouped_bf16_prefill(
                query,
                key,
                value,
                BF16_GROUPED_PREFILL_CHUNK,
            );
        let grouped = fp8_grouped || bf16_grouped;
        if grouped
            && key.dim(2)?
                > prefill_score_context_limit(self.num_heads, sequence_length)
        {
            candle::bail!(
                "grouped prefill score matrix exceeds its signed 32-bit index range"
            );
        }
        if self.optimize_kernel
            && query.device().is_cuda()
            && query.dtype() == DType::BF16
            && sequence_length > 1
            && !grouped
        {
            candle::bail!(
                "optimized CUDA prefill attention requires compatible grouped Q/K/V; select --optimize-kernel false for tensor attention"
            );
        }
        let bf16_full_chunk =
            bf16_grouped && sequence_length == BF16_GROUPED_PREFILL_CHUNK;
        let (key, value) = if grouped {
            (key.clone(), value.clone())
        } else {
            (
                candle_transformers::utils::repeat_kv(key.clone(), self.num_kv_groups)?
                    .contiguous()?,
                candle_transformers::utils::repeat_kv(
                    value.clone(),
                    self.num_kv_groups,
                )?
                .contiguous()?,
            )
        };
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        // RoPE can return a non-contiguous view for single-token cached decode
        // even when its input was contiguous. Enforce Candle's CUDA matmul
        // contract at the operator boundary, after every layout-changing step.
        let query = query.contiguous()?;
        let key_transposed = key.transpose(2, 3)?;
        let scores = if grouped {
            cuda::program::grouped_prefill_matmul(&query, &key_transposed)?
        } else {
            query.matmul(&key_transposed.contiguous()?)?
        };
        let length = scores.dim(3)?;
        let fused_mask = attention_mask.filter(|mask| {
            grouped
                && length
                    <= prefill_score_context_limit(self.num_heads, sequence_length)
                && mask.dims() == [1, 1, sequence_length, length]
                && mask.dtype() == DType::BF16
                && mask.is_contiguous()
        });
        if grouped && fused_mask.is_none() {
            candle::bail!(
                "selected fused prefill softmax requires a contiguous BF16 causal mask and supported prefix length"
            );
        }
        let probabilities = if let Some(mask) = fused_mask {
            #[cfg(test)]
            if crate::test_support::tensor_capture::active() {
                // Diagnostics observe the established score boundary without
                // replacing the actual fused probability computation below.
                materialized_scores(&scores, scale, attention_mask)?;
            }
            prefill_attention_probabilities(&scores, mask, scale)?
        } else {
            let scores = materialized_scores(&scores, scale, attention_mask)?;
            candle_nn::ops::softmax_last_dim(&scores.to_dtype(DType::F32)?)?
                .to_dtype(value.dtype())?
        };
        #[cfg(test)]
        crate::test_support::tensor_capture::tensor(
            "attention-probabilities",
            &probabilities,
        );
        if bf16_full_chunk {
            grouped_prefill_pv_eager(&probabilities, &value)
        } else if grouped {
            cuda::program::grouped_prefill_matmul(&probabilities, &value)
        } else {
            probabilities.matmul(&value)
        }
    }

    /// Checks direct K/V views for BF16 dense and MoE geometry. The caller's
    /// prefill policy sets the outer span limit for grouped QK and PV.
    pub(super) fn supports_grouped_bf16_prefill(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        max_rows: usize,
    ) -> bool {
        const DIM: usize = 256;
        let Ok((1, query_heads @ (16 | 24), rows, DIM)) = query.dims4() else {
            return false;
        };

        if !self.optimize_kernel
            || !query.device().is_cuda()
            || query.dtype() != DType::BF16
            || !(2..=max_rows).contains(&rows)
        {
            return false;
        }
        let Ok((1, kv_heads @ (2 | 4), live, DIM)) = key.dims4() else {
            return false;
        };
        if !(rows..=prefill_score_context_limit(query_heads, rows)).contains(&live)
            || query_heads != self.num_heads
            || !query_heads.is_multiple_of(kv_heads)
            || kv_heads != self.num_kv_heads
            || value.shape() != key.shape()
            || [key, value].iter().any(|tensor| {
                tensor.dtype() != DType::BF16
                    || !tensor.device().same_device(query.device())
            })
        {
            return false;
        }

        // The normal V layout and either retained K layout expose each head
        // without materializing a replicated prefix or reading its spare rows.
        let k = key.stride();
        let v = value.stride();
        let normal_k = k[3] == 1 && k[2] == DIM && k[1] >= live * DIM;
        let transposed_k = k[2] == 1
            && k[3] >= live
            && k[3] <= i32::MAX as usize
            && k[3].checked_mul(DIM).is_some_and(|size| k[1] >= size);
        (normal_k || transposed_k) && v[3] == 1 && v[2] == DIM && v[1] >= live * DIM
    }

    /// Long-context decode reads transposed K and ordinary V directly. Keep short
    /// contexts on the existing path to avoid multiple small GEMV launch groups.
    /// The CUDA bridge supplies K's capacity leading dimension to cuBLAS.
    pub(super) fn supports_grouped_decode(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> bool {
        if !self.optimize_kernel
            || attention_mask.is_some()
            || !query.device().is_cuda()
            || query.dtype() != DType::BF16
            || query.dims() != [1, self.num_heads, 1, self.head_dim]
        {
            return false;
        }
        let Ok((batch, heads, length, dim)) = key.dims4() else {
            return false;
        };
        batch == 1
            && heads == self.num_kv_heads
            && length >= GROUPED_DECODE_MIN_CONTEXT
            && dim == self.head_dim
            && value.shape() == key.shape()
            && [key, value].iter().all(|t| {
                t.dtype() == query.dtype() && t.device().same_device(query.device())
            })
            && key.stride()[2] == 1
            && key.stride()[3] >= length
            && self
                .head_dim
                .checked_mul(key.stride()[3])
                .is_some_and(|n| key.stride()[1] >= n)
            && value.stride()[3] == 1
            && value.stride()[2] == self.head_dim
            && length
                .checked_mul(self.head_dim)
                .is_some_and(|n| value.stride()[1] >= n)
    }
}

/// Produces ordinary scaled/masked scores for the existing BF16/reference path.
/// Test-only observations also use this boundary while fused FP8 probability
/// execution stays authoritative. Scaling and mask addition retain separate
/// model-dtype rounds before the later FP32 softmax.
fn materialized_scores(
    raw: &Tensor,
    scale: f64,
    mask: Option<&Tensor>,
) -> CandleResult<Tensor> {
    let mut scores = (raw * scale)?;
    if let Some(mask) = mask {
        scores = scores.broadcast_add(mask)?;
    }
    #[cfg(test)]
    crate::test_support::tensor_capture::tensor("attention-scores", &scores);
    Ok(scores)
}
