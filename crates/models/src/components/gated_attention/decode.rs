//! Single-token prepared attention and its cache publication contract.

use super::GatedAttention;
use crate::components::PreparedProgram;
use candle::{DType, Result as CandleResult, Tensor};

impl GatedAttention {
    /// Requires supported operators plus an allocated, request-bounded cache
    /// small enough for the prepared attention workspace and combine kernel.
    pub(crate) fn supports_prepared_decode(&self) -> bool {
        self.supports_prepared_operators()
            && self.kv_cache.request_limit.is_some()
            && self.kv_cache.capacity() > 0
            && i32::try_from(self.kv_cache.capacity()).is_ok()
    }

    /// Checks head shape, BF16 activation/cache storage and prepared projections
    /// (ordinary BF16 or native FP8) without needing
    /// a cache reservation. This lets the model choose a layout before allocating.
    pub(crate) fn supports_prepared_operators(&self) -> bool {
        self.optimize_kernel
            && self.q_proj.supports_prepared_weights()
            && self.k_proj.supports_prepared_weights()
            && self.v_proj.supports_prepared_weights()
            && self.o_proj.supports_prepared_weights()
            && matches!(self.head_dim, 64 | 128 | 256)
            && self.kv_cache.dtype == DType::BF16
            && self.q_proj.bias().is_none()
            && self.k_proj.bias().is_none()
            && self.v_proj.bias().is_none()
            && self.o_proj.bias().is_none()
    }

    /// Validates the next ordinary or captured decode position without requiring
    /// graph eligibility. Model-wide preflight uses this before advancing GDN.
    pub(crate) fn validate_decode_offset(&self, offset: usize) -> CandleResult<()> {
        self.kv_cache.validate_append(1, 1, offset).map(|_| ())
    }

    /// Checks the next-token offset and reports whether this request has a
    /// compatible prepared reservation. A reset can keep buffers without a limit.
    pub(crate) fn validate_prepared_decode(&self, offset: usize) -> CandleResult<bool> {
        self.kv_cache.validate_append(1, 1, offset)?;
        Ok(self.supports_prepared_decode())
    }

    /// Publishes logical length only; the prepared kernels already wrote live KV.
    pub(crate) fn publish_prepared_decode(&mut self, offset: usize) {
        self.kv_cache.len = offset + 1;
    }

    /// Builds attention's fixed operation sequence: project Q/K/V, unpack and
    /// normalize Q/K, apply position-dependent RoPE, append KV, attend and gate.
    /// The returned output is produced in retained slots; live position and cache
    /// length come from device metadata rather than changing captured shapes.
    pub(crate) fn prepare_decode_program(
        &self,
        program: &mut PreparedProgram,
        input: &Tensor,
        metadata: &Tensor,
    ) -> CandleResult<Tensor> {
        if !self.supports_prepared_decode()
            || !self.q_proj.supports_prepared_input(input)
        {
            candle::bail!("unsupported prepared attention projections or input")
        }
        let (query_and_gate, (key, value)) =
            if self.q_proj.is_fp8() || self.k_proj.is_fp8() || self.v_proj.is_fp8() {
                // Native FP8 quantization and GEMM use main-stream scratch.
                let query_and_gate = self.q_proj.prepare(program, input)?;
                let key = self.k_proj.prepare(program, input)?;
                let value = self.v_proj.prepare(program, input)?;
                (query_and_gate, (key, value))
            } else {
                // Enqueue the Q/gate work first and join K/V before cache writes.
                program.prepare_decode_fork(
                    |branch| self.q_proj.prepare(branch, input),
                    |branch| {
                        let key = self.k_proj.prepare(branch, input)?;
                        let value = self.v_proj.prepare(branch, input)?;
                        Ok((key, value))
                    },
                )?
            };
        #[cfg(test)]
        {
            crate::test_support::tensor_capture::tensor(
                "attention-query-gate",
                &query_and_gate,
            );
            crate::test_support::tensor_capture::tensor(
                "attention-key-projected",
                &key,
            );
            crate::test_support::tensor_capture::tensor(
                "attention-value-projected",
                &value,
            );
        }
        let (cached_key, cached_value) =
            self.kv_cache.decode_buffers().ok_or_else(|| {
                candle::Error::Msg("KV must be reserved before preparation".to_owned())
            })?;
        let capacity = self.kv_cache.capacity();
        let query = program.attention_prepare(
            &query_and_gate,
            &key,
            &value,
            self.q_norm.prepared_parameters(),
            self.k_norm.prepared_parameters(),
            self.rotary.prepared_parameters(),
            (cached_key, cached_value),
            metadata,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            capacity,
            if self.kv_cache.generation_paged {
                tau_cuda_kernels::DecodeKvLayout::Paged
            } else {
                tau_cuda_kernels::DecodeKvLayout::from(self.kv_cache.transposed_keys)
            },
        )?;
        // Native FP8 decode preserves eager BF16 attention storage before the
        // next activation quantizer. Existing BF16 split-attention stays tuned
        // independently; its different arithmetic is not silently reused here.
        let context = if let Some(generation) = self.generation {
            program.flashinfer_generation(
                generation,
                &query,
                cached_key,
                cached_value,
                metadata,
                self.num_heads,
                self.num_kv_heads,
                self.kv_cache.transposed_keys,
            )?
        } else if self.q_proj.is_fp8() {
            program.attention_with_bf16_stores_config(
                &query,
                cached_key,
                cached_value,
                &metadata.narrow(0, 0, 2)?,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                capacity,
                self.kv_cache.transposed_keys,
                self.fp8_decode_attention,
            )?
        } else {
            program.attention(
                &query,
                cached_key,
                cached_value,
                metadata,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                capacity,
                self.kv_cache.transposed_keys,
                self.attention_block_size,
                self.bf16_context_weights,
            )?
        };
        #[cfg(test)]
        {
            use super::KvCache;
            use crate::test_support::tensor_capture::{self as capture, Value};
            capture::tensor(
                "attention-query",
                &query.reshape((1, self.num_heads, 1, self.head_dim))?,
            );
            capture::tensor("attention-context", &context);
            let (k, v, meta) =
                (cached_key.clone(), cached_value.clone(), metadata.clone());
            let (heads, dim, cap, transposed, paged) = (
                self.num_kv_heads,
                self.head_dim,
                capacity,
                self.kv_cache.transposed_keys,
                self.kv_cache.generation_paged,
            );
            capture::defer("attention", move || {
                let len = meta.to_vec1::<u32>().unwrap()[1] as usize + 1;
                let k = if paged {
                    KvCache::unpack_pages(&k, len).unwrap()
                } else if transposed {
                    k.reshape((1, heads, dim, cap))
                        .unwrap()
                        .narrow(3, 0, len)
                        .unwrap()
                        .transpose(2, 3)
                        .unwrap()
                } else {
                    k.narrow(2, 0, len).unwrap()
                };
                let v = if paged {
                    KvCache::unpack_pages(&v, len).unwrap()
                } else {
                    v.narrow(2, 0, len).unwrap()
                };
                std::collections::BTreeMap::from([
                    ("key".to_owned(), Value::Tensor(k)),
                    ("value".to_owned(), Value::Tensor(v)),
                ])
            });
        }
        let gated = program.buffer((1, 1, self.query_width))?;
        let gated = program.elementwise(
            if self.fp32_gate { 6 } else { 3 },
            &[&context, &query_and_gate],
            gated,
            self.query_width,
            self.head_dim,
            0,
            false,
        )?;
        self.o_proj.prepare(program, &gated)
    }
}
