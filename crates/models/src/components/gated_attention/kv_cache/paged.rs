//! Page reservation, views and publication of the live decode prefix.

use super::KvCache;
use crate::components::gated_attention::{
    GROUPED_DECODE_MIN_CONTEXT, cuda::linearize_prefill_pages,
};
use candle::{Result as CandleResult, Tensor};
use tau_cuda_kernels::{FlashInferAttention, FlashInferGeneration};

impl KvCache {
    /// Packs an observed linear prefix into the existing HND prefill pages.
    #[cfg(test)]
    pub(in crate::components::gated_attention) fn seed_validation_pages(
        &mut self,
        key: &Tensor,
        value: &Tensor,
    ) -> CandleResult<()> {
        let (batch, heads, live, dim) = key.dims4()?;
        let end = self.validate_append(batch, live, 0)?;
        assert_eq!((batch, heads, dim), (1, self.num_heads, self.head_dim));
        assert_eq!(key.dims(), value.dims());
        let (keys, values) = self.prefill_pages.as_ref().unwrap();
        let page = FlashInferAttention::PAGED_PAGE_TOKENS;
        let pages = live.div_ceil(page);
        for (source, destination) in [(key, keys), (value, values)] {
            let padded =
                Tensor::zeros((heads, pages * page, dim), self.dtype, &self.device)?;
            padded.slice_set(
                &source.squeeze(0)?.to_dtype(self.dtype)?.contiguous()?,
                1,
                0,
            )?;
            let packed = padded
                .reshape((heads, pages, page, dim))?
                .transpose(0, 1)?
                .contiguous()?;
            destination
                .reshape((destination.dim(2)? / page, heads, page, dim))?
                .slice_set(&packed, 0, 0)?;
        }
        self.len = end;
        Ok(())
    }

    /// Gives the decode program its dedicated KV addresses. A paged generation
    /// image reserves a second allocation only when prefill writes linear KV.
    pub(in crate::components::gated_attention) fn decode_buffers(
        &self,
    ) -> Option<&(Tensor, Tensor)> {
        if self.generation_paged && !self.prefer_paged {
            self.decode_pages.as_ref()
        } else {
            self.buffers.as_ref()
        }
    }

    /// Aligns the physical decode cache while preserving the exact request limit.
    pub(super) fn generation_capacity(&self, capacity: usize) -> usize {
        if self.generation_aligned {
            capacity.div_ceil(FlashInferGeneration::PAGE_TOKENS)
                * FlashInferGeneration::PAGE_TOKENS
        } else {
            capacity
        }
    }

    /// Bounds the paged allocation independently of the linear decode cache.
    pub(in crate::components::gated_attention) fn page_reservation_capacity(
        &self,
        capacity: usize,
        graph: bool,
    ) -> usize {
        let page = FlashInferAttention::PAGED_PAGE_TOKENS;
        self.reservation_capacity(capacity, graph).div_ceil(page) * page
    }

    /// Graph workspace buckets stabilize addresses across small request-length
    /// differences. The visible request limit stays exact and the allocation
    /// remains bounded by the already configured model/VRAM capacity limit.
    /// Choose the K layout only while the cache is empty, reusing large enough
    /// buffers; the graph owner must invalidate captured views before this call.
    pub(in crate::components::gated_attention) fn reserve_decode(
        &mut self,
        capacity: usize,
        graph: bool,
    ) -> CandleResult<()> {
        if self.len != 0 || capacity == 0 || capacity > self.max_len {
            candle::bail!("KV reservation requires an empty cache and a valid capacity")
        }
        // Empty storage can be reinterpreted without reallocating or copying it.
        let allocation = self.reservation_capacity(capacity, graph);
        self.paged = self.prefer_paged;
        self.transposed_keys = self.prefer_transposed_keys
            && !self.paged
            && !graph
            && allocation >= GROUPED_DECODE_MIN_CONTEXT;
        self.ensure_capacity(1, allocation, true)?;
        if self.generation_paged
            && !self.prefer_paged
            && self
                .decode_pages
                .as_ref()
                .is_none_or(|(_, value)| value.dims()[2] != self.capacity())
        {
            let shape = (1, self.num_heads, self.capacity(), self.head_dim);
            self.decode_pages = Some((
                Tensor::zeros(shape, self.dtype, &self.device)?,
                Tensor::zeros(shape, self.dtype, &self.device)?,
            ));
        }
        if self.paged {
            let capacity = self.page_reservation_capacity(capacity, graph);
            if self
                .prefill_pages
                .as_ref()
                .is_none_or(|(_, v)| v.dims()[2] < capacity)
            {
                let shape = (1, self.num_heads, capacity, self.head_dim);
                self.prefill_pages = Some((
                    Tensor::zeros(shape, self.dtype, &self.device)?,
                    Tensor::zeros(shape, self.dtype, &self.device)?,
                ));
            }
        } else {
            self.prefill_pages = None;
        }
        // Limit visibility to this request's budget even if retained storage is larger.
        self.request_limit = Some(capacity);
        Ok(())
    }

    /// Materializes the logical BF16 KV prefix for diagnostic and reference readers.
    pub(in crate::components::gated_attention) fn unpack_pages(
        tensor: &Tensor,
        len: usize,
    ) -> CandleResult<Tensor> {
        let (batch, heads, capacity, dim) = tensor.dims4()?;
        let page = FlashInferGeneration::PAGE_TOKENS;
        tensor
            .reshape((batch, capacity / page, heads, page, dim))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, heads, capacity, dim))?
            .narrow(2, 0, len)
    }

    /// Copies the live prefill prefix to the generation layout exactly once.
    /// Paged context and decode own distinct allocations and capture addresses.
    /// The native test control and XQA use the existing linear handoff.
    pub(in crate::components::gated_attention) fn publish_decode_prefix(
        &mut self,
    ) -> CandleResult<()> {
        if self.generation_paged {
            if !self.decode_pages_active && self.len != 0 {
                self.copy_prefix_to_decode_pages()?;
            }
            self.paged = false;
            self.decode_pages_active = true;
            return Ok(());
        }
        if !self.paged {
            return Ok(());
        }
        if self.len != 0 {
            let (key, value) = self.prefill_pages.as_ref().ok_or_else(|| {
                candle::Error::Msg("missing KV pages at decode handoff".to_owned())
            })?;
            let (k, v) = self.buffers.as_ref().ok_or_else(|| {
                candle::Error::Msg("missing linear KV at decode handoff".to_owned())
            })?;
            linearize_prefill_pages((key, value), (k, v), self.len)?;
        }
        self.paged = false;
        Ok(())
    }

    /// Reuses the HND page order when context produced pages. Linear reference
    /// prefill is transposed once at this boundary, outside of graph capture.
    fn copy_prefix_to_decode_pages(&self) -> CandleResult<()> {
        let (key, value) = self.decode_buffers().ok_or_else(|| {
            candle::Error::Msg("missing TRT-LLM decode cache at handoff".to_owned())
        })?;
        let page = FlashInferGeneration::PAGE_TOKENS;
        let pages = self.len.div_ceil(page);
        let destination = |tensor: &Tensor| {
            tensor.reshape((
                tensor.dims()[2] / page,
                self.num_heads,
                page,
                self.head_dim,
            ))
        };
        if self.paged {
            let (source_key, source_value) =
                self.prefill_pages.as_ref().ok_or_else(|| {
                    candle::Error::Msg("missing KV pages at decode handoff".to_owned())
                })?;
            return destination(key)?
                .slice_set(&destination(source_key)?.narrow(0, 0, pages)?, 0, 0)
                .and_then(|_| {
                    destination(value)?.slice_set(
                        &destination(source_value)?.narrow(0, 0, pages)?,
                        0,
                        0,
                    )
                });
        }
        let (source_key, source_value) = self.buffers.as_ref().ok_or_else(|| {
            candle::Error::Msg("missing linear KV at decode handoff".to_owned())
        })?;
        let pack = |tensor: &Tensor| {
            tensor
                .reshape((
                    self.num_heads,
                    tensor.dims()[2] / page,
                    page,
                    self.head_dim,
                ))?
                .narrow(1, 0, pages)?
                .transpose(0, 1)?
                .contiguous()
        };
        destination(key)?.slice_set(&pack(source_key)?, 0, 0)?;
        destination(value)?.slice_set(&pack(source_value)?, 0, 0)
    }
}
