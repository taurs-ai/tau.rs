//! Eager attention composition from projections through the output projection.

use super::{GatedAttention, cuda};
use crate::components::Linear;
use candle::{D, DType, Module, Result as CandleResult, Tensor};

impl GatedAttention {
    /// Runs full causal attention and appends the current keys and values to cache.
    ///
    /// `offset` identifies the first input position and must match the number of
    /// tokens already represented by the cache during incremental decoding.
    pub(crate) fn forward(
        &mut self,
        xs: &Tensor,
        attention_mask: Option<&Tensor>,
        offset: usize,
    ) -> CandleResult<Tensor> {
        self.forward_with_output(xs, attention_mask, offset, None)
    }

    /// The shared activation path uses the qualified BF16 attention geometry
    /// and requires a bias-free plain projection into its persistent slot.
    pub(crate) fn supports_shared_bf16_prefill(&self) -> bool {
        self.direct_bf16_prefill
            && matches!(&self.o_proj, Linear::Plain(projection) if projection.bias().is_none())
    }

    /// Ordinary attention with an optional fixed BF16 projection destination.
    /// The copy experiment binds the destination to the post-attention graph.
    pub(crate) fn forward_with_output(
        &mut self,
        xs: &Tensor,
        attention_mask: Option<&Tensor>,
        offset: usize,
        destination: Option<(
            &Tensor,
            &std::rc::Rc<crate::components::ProgramResources>,
        )>,
    ) -> CandleResult<Tensor> {
        let (batch_size, sequence_length, _) = xs.dims3()?;
        let end = self
            .kv_cache
            .validate_append(batch_size, sequence_length, offset)?;
        if self.paged_attention.is_some() && self.kv_cache.request_limit.is_none() {
            candle::bail!(
                "paged attention requires a KV reservation; reserve the request capacity or select --fused-prefill-attention=false"
            );
        }
        if self.kv_cache.paged {
            return self.forward_paged(xs, offset, end);
        }
        let direct_layout = self.supports_bf16_prefill_layout(xs, end);
        if self.direct_bf16_prefill && sequence_length == 256 && !direct_layout {
            candle::bail!(
                "selected direct BF16 attention prefill requires compatible reserved KV slots and input layout"
            );
        }
        let query_and_gate = self.q_proj.forward(xs)?.reshape((
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim * 2,
        ))?;
        #[cfg(test)]
        crate::test_support::tensor_capture::tensor(
            "attention-query-gate",
            &query_and_gate,
        );
        let query_input = query_and_gate.narrow(D::Minus1, 0, self.head_dim)?;
        let query = if self.optimize_kernel
            && xs.device().is_cuda()
            && xs.dtype() == DType::BF16
        {
            self.q_norm.forward_bf16_prefill_query(&query_input)?
        } else {
            self.q_norm.forward(&query_input)?
        };
        let query = query.transpose(1, 2)?;
        let output_gate = if direct_layout {
            None
        } else {
            Some(
                query_and_gate
                    .narrow(D::Minus1, self.head_dim, self.head_dim)?
                    .reshape((batch_size, sequence_length, self.query_width))?,
            )
        };
        let projected_key = self.k_proj.forward(xs)?;
        #[cfg(test)]
        crate::test_support::tensor_capture::tensor(
            "attention-key-projected",
            &projected_key,
        );
        let key = self
            .k_norm
            .forward(&projected_key.reshape((
                batch_size,
                sequence_length,
                self.num_kv_heads,
                self.head_dim,
            ))?)?
            .transpose(1, 2)?;
        drop(projected_key);
        let projected_value = self.v_proj.forward(xs)?;
        #[cfg(test)]
        crate::test_support::tensor_capture::tensor(
            "attention-value-projected",
            &projected_value,
        );
        let value = projected_value.reshape((
            batch_size,
            sequence_length,
            self.num_kv_heads,
            self.head_dim,
        ))?;
        let query = if direct_layout {
            self.prepare_bf16_prefill_layout(&query, &key, &value, offset)?
        } else {
            let (query, key) = self.apply_prefill_rotary(&query, &key, offset)?;
            self.kv_cache
                .append(&key, &value.transpose(1, 2)?, offset)?;
            query
        };
        let (key, value) = self.kv_cache.prefix()?;

        #[cfg(test)]
        {
            use crate::test_support::tensor_capture;
            tensor_capture::tensor("attention-query", &query);
            tensor_capture::tensor("attention-key", &key);
            tensor_capture::tensor("attention-value", &value);
        }

        let Some(output_gate) = output_gate else {
            #[cfg(test)]
            crate::test_support::tensor_capture::host(
                "attention-grouped",
                vec![1],
                vec![0.],
            );
            let context =
                self.attention_context_heads(&query, &key, &value, attention_mask)?;
            let gated = self.gate_bf16_prefill_layout(&context, &query_and_gate)?;
            #[cfg(test)]
            crate::test_support::tensor_capture::tensor(
                "attention-gated-context",
                &gated,
            );
            return self.finish_prefill_projection(&gated, destination);
        };
        let context = self.attention_context(&query, &key, &value, attention_mask)?;
        #[cfg(test)]
        crate::test_support::tensor_capture::tensor("attention-context", &context);
        let context = if self.fp32_gate && context.dtype() == DType::BF16 {
            if self.optimize_kernel && context.device().is_cuda() {
                cuda::sigmoid_mul_fp32(
                    &context.contiguous()?,
                    &output_gate.contiguous()?,
                )?
            } else {
                context
                    .to_dtype(DType::F32)?
                    .broadcast_mul(&candle_nn::ops::sigmoid(
                        &output_gate.to_dtype(DType::F32)?,
                    )?)?
                    .to_dtype(context.dtype())?
            }
        } else {
            context.broadcast_mul(&candle_nn::ops::sigmoid(&output_gate)?)?
        };
        #[cfg(test)]
        crate::test_support::tensor_capture::tensor(
            "attention-gated-context",
            &context,
        );
        self.finish_prefill_projection(&context, destination)
    }

    /// Records the same bias-free BF16 projection directly into the live slot.
    fn finish_prefill_projection(
        &self,
        context: &Tensor,
        destination: Option<(
            &Tensor,
            &std::rc::Rc<crate::components::ProgramResources>,
        )>,
    ) -> CandleResult<Tensor> {
        let Some((destination, resources)) = destination else {
            return self.o_proj.forward(context);
        };
        let (batch, rows, width) = context.dims3()?;
        let Linear::Plain(weight) = &self.o_proj else {
            candle::bail!("direct attention destination requires BF16 weights");
        };
        if batch != 1 || weight.bias().is_some() {
            candle::bail!(
                "direct attention destination requires one bias-free projection"
            );
        }
        let mut program = crate::components::PreparedProgram::with_resources(
            std::rc::Rc::clone(resources),
        );
        program.matmul_output(
            &context.reshape((rows, width))?,
            &weight.weight().t()?,
            Some(&destination.reshape((rows, weight.weight().dim(0)?))?),
        )?;
        program.run()?;
        Ok(destination.clone())
    }
}
