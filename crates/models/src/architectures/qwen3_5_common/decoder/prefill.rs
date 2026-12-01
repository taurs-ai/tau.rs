//! Layer-level prefill planning and explicit state handoff. GPU arithmetic stays
//! with the component builders; the model owns chunk/prefix and buffer lifetime.

use super::{HybridDecoderLayer, TokenMixer};
use crate::components::{GdnPrefillState, GraphFeedForward, PreparedProgram};
use candle::{Result, Tensor};

impl<F: GraphFeedForward> HybridDecoderLayer<F> {
    /// GDN/MLP launch geometry is prefix-independent; full attention additionally
    /// depends on cached prefix length and the selected rotary coefficient rows.
    pub(in crate::architectures::qwen3_5_common) fn prefill_depends_on_prefix(
        &self,
    ) -> bool {
        matches!(self.token_mixer, TokenMixer::Full(_))
    }
    /// Rejects unsupported components before any layer mutates sequence state.
    pub(in crate::architectures::qwen3_5_common) fn supports_prepared_prefill(
        &self,
        input: &Tensor,
    ) -> bool {
        self.feed_forward.supports_prepared_prefill(input)
            && match &self.token_mixer {
                TokenMixer::Linear(gdn) => gdn.supports_prepared_prefill(input),
                TokenMixer::Full(attention) => {
                    attention.supports_prepared_prefill(input)
                }
            }
    }

    /// Validates the complete chunk append before earlier GDN layers can run.
    pub(in crate::architectures::qwen3_5_common) fn validate_prefill_offset(
        &self,
        batch: usize,
        tokens: usize,
        offset: usize,
    ) -> Result<()> {
        match &self.token_mixer {
            TokenMixer::Full(attention) => {
                attention.validate_prefill_offset(batch, tokens, offset)
            }
            _ => Ok(()),
        }
    }

    /// Allocates independent input/output state pairs during reservation only.
    pub(in crate::architectures::qwen3_5_common) fn new_prefill_state(
        &self,
    ) -> Result<Option<GdnPrefillState>> {
        match &self.token_mixer {
            TokenMixer::Linear(gdn) => gdn.new_prefill_state().map(Some),
            _ => Ok(None),
        }
    }

    /// Copies authoritative state outside the executable operation list.
    pub(in crate::architectures::qwen3_5_common) fn seed_reserved_prefill(
        &mut self,
        state: Option<&GdnPrefillState>,
    ) -> Result<()> {
        match (&mut self.token_mixer, state) {
            (TokenMixer::Linear(gdn), Some(state)) => gdn.seed_reserved_prefill(state),
            (TokenMixer::Full(_), None) => Ok(()),
            _ => candle::bail!("prepared prefill state topology mismatch"),
        }
    }

    /// Publishes state only after this layer's queued operations succeed.
    pub(in crate::architectures::qwen3_5_common) fn publish_prefill(
        &mut self,
        state: Option<&GdnPrefillState>,
        end: usize,
    ) {
        match (&mut self.token_mixer, state) {
            (TokenMixer::Linear(gdn), Some(state)) => gdn.publish_prefill_state(state),
            (TokenMixer::Full(attention), None) => {
                attention.publish_prefill_position(end)
            }
            _ => unreachable!("validated prepared prefill topology"),
        }
    }

    /// Composes existing eager component arithmetic into the reserved chunk
    /// slots. This method records launches; it neither executes nor captures.
    pub(in crate::architectures::qwen3_5_common) fn prepare_prefill_program(
        &self,
        program: &mut PreparedProgram,
        input: &Tensor,
        mask: &Tensor,
        offset: usize,
        state: Option<&GdnPrefillState>,
        variable_length: bool,
    ) -> Result<Tensor> {
        let fp32_residual = input.dtype() == candle::DType::F32;
        let normalized = if fp32_residual {
            self.input_layernorm
                .prepare_fp32_residual_norm(program, input, None)?
                .1
        } else {
            self.input_layernorm.prepare_prefill(program, input)?
        };
        #[cfg(test)]
        crate::test_support::tensor_capture::eager_prefill_stage(
            program,
            "input-normalized",
            &normalized,
        );
        if !self.supports_prepared_prefill(&normalized) {
            candle::bail!("unsupported prepared decoder prefill")
        }
        let branch = match (&self.token_mixer, state) {
            (TokenMixer::Linear(gdn), Some(state)) => {
                gdn.prepare_prefill_program(program, &normalized, state)?
            }
            (TokenMixer::Full(attention), None) => attention.prepare_prefill_program(
                program,
                &normalized,
                mask,
                offset,
                variable_length,
            )?,
            _ => candle::bail!("prepared prefill state topology mismatch"),
        };
        #[cfg(test)]
        crate::test_support::tensor_capture::eager_prefill_stage(
            program, "mixer", &branch,
        );
        let (residual, normalized) = if fp32_residual {
            self.post_attention_layernorm.prepare_fp32_residual_norm(
                program,
                input,
                Some(&branch),
            )?
        } else {
            self.post_attention_layernorm
                .prepare_prefill_residual(program, input, &branch)?
        };
        #[cfg(test)]
        crate::test_support::tensor_capture::eager_prefill_stage(
            program,
            "ff-normalized",
            &normalized,
        );
        let branch = self
            .feed_forward
            .prepare_prefill_program(program, &normalized)?;
        #[cfg(test)]
        crate::test_support::tensor_capture::eager_prefill_stage(
            program,
            "ff-output",
            &branch,
        );
        if fp32_residual {
            self.post_attention_layernorm
                .prepare_fp32_residual_add(program, &residual, &branch)
        } else {
            program.add(&residual, &branch)
        }
    }
}
