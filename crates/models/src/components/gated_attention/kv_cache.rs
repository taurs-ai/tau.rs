//! Retained key/value storage for gated attention, including request limits and reuse.

mod paged;

use super::GROUPED_DECODE_MIN_CONTEXT;
use candle::{DType, Device, Result as CandleResult, Tensor};

/// Capacity is physical storage; `len` is the initialized prefix visible to attention.
/// V is contiguous [batch, KV heads, capacity, head dimension]. Optimized BF16
/// layer/eager decode may store K as [batch, KV heads, head dimension, capacity]
/// to consume its transpose without rebuilding history. Prepared full decode
/// prefers K in V's layout for coalesced reads. `prefix` always exposes logical
/// [batch, KV heads, length, dim] regardless of the selected physical layout.
/// Paged prefill uses HND pages and separate linear buffers
/// for decode. `paged` identifies the authoritative data for the current request.
/// The pages and linear buffers keep their identities through cache handoff and
/// reset because prefill and decode graphs capture each address independently.
#[derive(Debug)]
pub(super) struct KvCache {
    pub(super) prefer_paged: bool,
    pub(super) generation_aligned: bool,
    pub(super) generation_paged: bool,
    pub(super) decode_pages_active: bool,
    pub(super) decode_pages: Option<(Tensor, Tensor)>,
    pub(super) paged: bool,
    pub(super) prefill_pages: Option<(Tensor, Tensor)>,
    pub(super) buffers: Option<(Tensor, Tensor)>,
    pub(super) transposed_keys: bool,
    pub(super) prefer_transposed_keys: bool,
    pub(super) len: usize,
    pub(super) request_limit: Option<usize>,
    pub(super) num_heads: usize,
    pub(super) head_dim: usize,
    pub(super) max_len: usize,
    pub(super) dtype: DType,
    pub(super) device: Device,
}

impl KvCache {
    /// Returns the number of token slots in the allocated buffers, or zero if absent.
    /// This includes unused slots; `len` counts only tokens available to attention.
    pub(super) fn capacity(&self) -> usize {
        self.buffers
            .as_ref()
            .map_or(0, |(_, value)| value.dims()[2])
    }

    /// Checks that the pending chunk can use retained slots without growth.
    /// Callers validate the request offset and compute its end before selecting
    /// direct prefill. Unreserved requests use the standard append path.
    pub(super) fn has_reserved_slots(&self, end: usize) -> bool {
        self.request_limit.is_some_and(|limit| end <= limit) && end <= self.capacity()
    }

    /// Prepares room for one request's prompt and output tokens while the cache is
    /// empty.
    /// Reuses large enough buffers, chooses the key layout, and sets the request's
    /// token limit even if the buffers have more space. Serving uses batch size one.
    /// This runs outside CUDA graphs; never resize storage inside future capture.
    pub(super) fn reserve(&mut self, capacity: usize) -> CandleResult<()> {
        self.reserve_decode(capacity, false)
    }

    /// Chooses physical storage for a request. Prepared graphs round to a power
    /// of two for reuse, capped by the configured budget; ordinary reservations
    /// use the requested size. This calculation does not change logical limits.
    pub(super) fn reservation_capacity(&self, capacity: usize, graph: bool) -> usize {
        let capacity = if graph {
            capacity
                .checked_next_power_of_two()
                .unwrap_or(self.max_len)
                .min(self.max_len)
        } else {
            capacity
        };
        self.generation_capacity(capacity)
    }

    /// Checks that new tokens start at the current end and fit within the token limit.
    /// Rejects empty input and batch changes within a request. Returns the new length
    /// without changing the cache or allocating storage.
    pub(super) fn validate_append(
        &self,
        batch: usize,
        tokens: usize,
        offset: usize,
    ) -> CandleResult<usize> {
        if offset != self.len || batch == 0 || tokens == 0 {
            candle::bail!(
                "KV append requires offset == cache length and nonempty input"
            )
        }
        let end = offset
            .checked_add(tokens)
            .ok_or_else(|| candle::Error::Msg("KV cache length overflow".to_owned()))?;
        if end > self.request_limit.unwrap_or(self.max_len) {
            candle::bail!(
                "KV append exceeds reserved request or model context capacity"
            )
        }
        if let Some((key, _)) = &self.buffers
            && key.dims()[0] != batch
            && (self.len != 0 || self.request_limit.is_some())
        {
            candle::bail!("KV cache batch size changed within a sequence")
        }
        Ok(end)
    }

    /// Invokes the direct prefill writer on the next reserved K and V ranges.
    /// The writer validates both views and queues all writes on the cache stream
    /// before returning success. Only a successful write publishes the new live
    /// length. A caller aborts or resets the request if a write fails.
    pub(super) fn append_reserved<T>(
        &mut self,
        tokens: usize,
        offset: usize,
        write: impl FnOnce(Tensor, Tensor) -> CandleResult<T>,
    ) -> CandleResult<T> {
        let end = self.validate_append(1, tokens, offset)?;
        if !self.has_reserved_slots(end) {
            candle::bail!("direct KV append requires reserved cache slots");
        }
        let (key, value) = self.buffers.as_ref().ok_or_else(|| {
            candle::Error::Msg("missing reserved KV storage".to_owned())
        })?;
        let key = if self.transposed_keys {
            key.reshape((1, self.num_heads, self.head_dim, self.capacity()))?
                .narrow(3, offset, tokens)?
                .transpose(2, 3)?
        } else {
            key.narrow(2, offset, tokens)?
        };
        let result = write(key, value.narrow(2, offset, tokens)?)?;
        self.len = end;
        Ok(result)
    }

    /// Reuses compatible buffers or allocates enough space for `needed` tokens.
    /// New allocations use exactly `needed` slots when `exact` is true; otherwise
    /// they round up to a power of two, capped by the token limit. Existing tokens
    /// are copied into replacement buffers so an active sequence can continue.
    fn ensure_capacity(
        &mut self,
        batch: usize,
        needed: usize,
        exact: bool,
    ) -> CandleResult<()> {
        let compatible = self
            .buffers
            .as_ref()
            .is_some_and(|(key, _)| key.dims()[0] == batch);
        if compatible && needed <= self.capacity() {
            return Ok(());
        }
        // Serving reserves the known request budget exactly. Direct model calls
        // have no output budget, so double capacity at boundaries (capped by RoPE's
        // context limit). Old tokens are copied only on growth, not on every token.
        let capacity = if exact {
            needed
        } else {
            needed
                .checked_next_power_of_two()
                .unwrap_or(self.max_len)
                .min(self.max_len)
        };
        let capacity = self.generation_capacity(capacity);
        let elements = batch
            .checked_mul(self.num_heads)
            .and_then(|n| n.checked_mul(capacity))
            .and_then(|n| n.checked_mul(self.head_dim));
        // Candle's CUDA copy2d uses u32 dimensions/strides and an element-count grid.
        if capacity < needed || elements.is_none_or(|n| n > u32::MAX as usize) {
            candle::bail!("KV allocation exceeds supported copy dimensions")
        }
        // At a request boundary the old contents are invalid. Release the smaller
        // allocation before replacing it so growth does not temporarily retain two
        // complete caches. Active, unreserved sequences still copy their live prefix.
        if self.len == 0 {
            self.buffers = None;
        }
        let shape = (batch, self.num_heads, capacity, self.head_dim);
        // Zero only on allocation. Resetting a request changes `len`, not these bytes.
        let key = Tensor::zeros(shape, self.dtype, &self.device)?;
        let value = Tensor::zeros(shape, self.dtype, &self.device)?;
        if self.len != 0 {
            let (old_key, old_value) = self.prefix()?;
            if self.transposed_keys {
                key.reshape((batch, self.num_heads, self.head_dim, capacity))?
                    .slice_set(&old_key.transpose(2, 3)?.contiguous()?, 3, 0)?;
            } else {
                key.slice_set(&old_key.contiguous()?, 2, 0)?;
            }
            value.slice_set(&old_value.contiguous()?, 2, 0)?;
        }
        self.buffers = Some((key, value));
        Ok(())
    }

    /// Adds new keys and values immediately after the tokens already in the cache.
    /// Checks their shape, dtype, device and position, then copies them into retained
    /// storage, growing it if needed. The new length is published only after both
    /// copies succeed; callers must reset the request if an append fails.
    pub(super) fn append(
        &mut self,
        key: &Tensor,
        value: &Tensor,
        offset: usize,
    ) -> CandleResult<()> {
        let (batch, heads, tokens, dim) = key.dims4()?;
        let end = self.validate_append(batch, tokens, offset)?;
        if heads != self.num_heads
            || dim != self.head_dim
            || value.shape() != key.shape()
            || key.dtype() != self.dtype
            || value.dtype() != self.dtype
            || !key.device().same_device(&self.device)
            || !value.device().same_device(&self.device)
        {
            candle::bail!("KV append shape, dtype or device mismatch")
        }
        // Direct callers without a reservation choose once at sequence start.
        // Growing an active sequence retains its chosen layout.
        if self.len == 0 && self.request_limit.is_none() {
            self.paged = false;
            self.transposed_keys =
                self.prefer_transposed_keys && end >= GROUPED_DECODE_MIN_CONTEXT;
        }
        if self.paged {
            candle::bail!("paged KV requires the direct writer");
        }
        // Pack only incoming tokens in the retained layout. In transposed K,
        // append writes their columns; it never transposes the complete history.
        let key = if self.transposed_keys {
            key.transpose(2, 3)?.contiguous()?
        } else {
            key.contiguous()?
        };
        let value = value.contiguous()?;
        self.ensure_capacity(batch, end, self.request_limit.is_some())?;
        let (cached_key, cached_value) = self.buffers.as_ref().unwrap();
        if self.transposed_keys {
            cached_key
                .reshape((batch, self.num_heads, self.head_dim, self.capacity()))?
                .slice_set(&key, 3, offset)?;
        } else {
            cached_key.slice_set(&key, 2, offset)?;
        }
        cached_value.slice_set(&value, 2, offset)?;
        // Publish both copies together. A failed append must abort/reset the request.
        self.len = end;
        Ok(())
    }

    /// Returns views of the stored tokens, excluding all unused buffer capacity.
    /// Linear storage yields views. A diagnostic snapshot before the handoff
    /// unpacks live pages to the same logical [batch, heads, length, dim] shape.
    pub(super) fn prefix(&self) -> CandleResult<(Tensor, Tensor)> {
        let (key, value) = self
            .buffers
            .as_ref()
            .ok_or_else(|| candle::Error::Msg("KV cache has no storage".to_owned()))?;
        if self.paged {
            let (key, value) = self.prefill_pages.as_ref().ok_or_else(|| {
                candle::Error::Msg("missing paged prefill storage".to_owned())
            })?;
            return Ok((
                Self::unpack_pages(key, self.len)?,
                Self::unpack_pages(value, self.len)?,
            ));
        }
        if self.decode_pages_active {
            let (key, value) = self.decode_buffers().ok_or_else(|| {
                candle::Error::Msg("missing paged generation storage".to_owned())
            })?;
            return Ok((
                Self::unpack_pages(key, self.len)?,
                Self::unpack_pages(value, self.len)?,
            ));
        }
        let key = if self.transposed_keys {
            key.reshape((
                key.dims()[0],
                self.num_heads,
                self.head_dim,
                self.capacity(),
            ))?
            .narrow(3, 0, self.len)?
            .transpose(2, 3)?
        } else {
            key.narrow(2, 0, self.len)?
        };
        Ok((key, value.narrow(2, 0, self.len)?))
    }

    /// Starts an empty request while keeping allocated buffers for reuse.
    /// Clears the visible length and request limit without erasing old token data.
    pub(super) fn reset(&mut self) {
        // Stale tail values, even NaNs, are harmless: only [0, len) is ever exposed.
        // Graphs reuse these reserved allocations until the model is dropped.
        self.len = 0;
        self.paged = false;
        self.decode_pages_active = false;
        self.request_limit = None;
    }

    /// Clears request state and drops the retained key and value buffers.
    /// The next reservation or append must allocate storage again.
    pub(super) fn release(&mut self) {
        self.reset();
        self.buffers = None;
        self.prefill_pages = None;
        self.decode_pages = None;
    }

    /// Lowers the maximum token capacity before any cache buffers are allocated.
    /// The positive limit bounds both request reservations and later buffer growth;
    /// it can never raise the existing model or memory limit.
    pub(super) fn set_capacity_limit(&mut self, capacity: usize) -> CandleResult<()> {
        if capacity == 0 || self.buffers.is_some() {
            candle::bail!(
                "KV capacity limit must be set before allocating cache storage"
            )
        }
        self.max_len = self.max_len.min(capacity);
        Ok(())
    }
}

#[cfg(test)]
pub(super) mod tests;
