//! Packed BF16 query, rotary and output-gate layout policy for prefill.

use super::super::{
    GatedAttention, GatedAttentionConfig, capacity::prefill_score_context_limit,
};
use crate::components::PreparedProgram;
use candle::{DType, Result, Tensor};

impl GatedAttention {
    /// Resolves the direct BF16 layout by the compiled kernel's operand geometry.
    pub(in crate::components::gated_attention) fn qualified_bf16_prefill_layout(
        device: &candle::Device,
        config: &GatedAttentionConfig,
    ) -> bool {
        device.is_cuda()
            && (
                config.hidden_size,
                config.num_query_heads,
                config.num_key_value_heads,
                config.head_dim,
            ) == (2560, 16, 4, 256)
    }

    /// Selects direct prefill for full chunks whose grouped cache views are
    /// already reserved. The caller validates the append offset and end.
    pub(in crate::components::gated_attention) fn supports_bf16_prefill_layout(
        &self,
        input: &Tensor,
        end: usize,
    ) -> bool {
        self.direct_bf16_prefill
            && input.dtype() == DType::BF16
            && input.dims() == [1, 256, 2560]
            && end <= prefill_score_context_limit(self.num_heads, 256)
            && self.kv_cache.has_reserved_slots(end)
    }

    /// Publish BF16 RoPE directly into QK-ready Q and the current K slots.
    /// The separate V append reads token-major projection storage and writes the
    /// current V slots. Logical cache length advances after all enqueues succeed.
    pub(in crate::components::gated_attention) fn prepare_bf16_prefill_layout(
        &mut self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        offset: usize,
    ) -> Result<Tensor> {
        let (_, _, rows, _) = query.dims4()?;
        let (cos, sin, rotary) = self.rotary.prepared_parameters();
        let (cos, sin) = (cos.narrow(0, offset, rows)?, sin.narrow(0, offset, rows)?);
        let resources =
            crate::components::ProgramResources::for_execution(query.device())?;
        let mut program = PreparedProgram::with_resources(resources);
        self.kv_cache
            .append_reserved(rows, offset, |cached_key, cached_value| {
                // SAFETY: The rotary kernel fills every query element before QK.
                let output = unsafe {
                    Tensor::empty(query.shape().clone(), DType::BF16, query.device())?
                };
                let query = program
                    .rotary_bf16_layout_into(query, &cos, &sin, rotary, output)?;
                program.rotary_bf16_layout_into(key, &cos, &sin, rotary, cached_key)?;
                program.append_prefill_value(value, cached_value)?;
                program.run()?;
                Ok(query)
            })
    }

    /// Consume the grouped PV context and packed gate without either layout
    /// copy. The fused store leaves token-major BF16 rows for projection.
    pub(in crate::components::gated_attention) fn gate_bf16_prefill_layout(
        &self,
        context: &Tensor,
        query_gate: &Tensor,
    ) -> Result<Tensor> {
        #[cfg(test)]
        if crate::test_support::tensor_capture::active() {
            let output = context.transpose(1, 2)?.contiguous()?.reshape((
                1,
                context.dim(2)?,
                self.query_width,
            ))?;
            crate::test_support::tensor_capture::tensor("attention-context", &output);
        }
        let resources =
            crate::components::ProgramResources::for_execution(context.device())?;
        let mut program = PreparedProgram::with_resources(resources);
        let gated = program.attention_gate_bf16(context, query_gate)?;
        program.run()?;
        Ok(gated)
    }

    /// Uses the same fused BF16-storage rotary stage in eager FP8 prefill.
    /// Uncaptured execution borrows no library workspace; decode, ordinary BF16,
    /// CPU and explicit reference execution retain the original rotary path.
    pub(in crate::components::gated_attention) fn apply_prefill_rotary(
        &self,
        query: &Tensor,
        key: &Tensor,
        offset: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (_, _, rows, _) = query.dims4()?;
        let (cos, sin, rotary) = self.rotary.prepared_parameters();
        if !self.q_proj.is_fp8()
            || !self.optimize_kernel
            || !query.device().is_cuda()
            || query.dtype() != DType::BF16
            || rows <= 1
            || cos.dtype() != DType::F32
        {
            return self.rotary.apply(query, key, offset);
        }
        let resources =
            crate::components::ProgramResources::for_execution(query.device())?;
        let mut program = PreparedProgram::with_resources(resources);
        let (cos, sin) = (cos.narrow(0, offset, rows)?, sin.narrow(0, offset, rows)?);
        let rotated_query = program.rotary_bf16_storage(query, &cos, &sin, rotary)?;
        let rotated_key = program.rotary_bf16_storage(key, &cos, &sin, rotary)?;
        program.run()?;
        Ok((rotated_query, rotated_key))
    }
}
