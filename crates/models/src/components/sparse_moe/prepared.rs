//! Sparse feed-forward contribution to shared prefill and decode programs.
//!
//! This owner composes operations; the CUDA runner owns routed execution and
//! the model owns capture, replay and recurrent/cache state.

use super::{Execution, FlashInferMoeRunner, SparseMoeBlock};
use crate::components::{GraphFeedForward, PreparedProgram};
use candle::{Result, Tensor};

impl GraphFeedForward for SparseMoeBlock {
    fn requires_prepared_decode(&self) -> bool {
        self.flashinfer_runner
            .as_ref()
            .is_some_and(FlashInferMoeRunner::uses_decode)
    }

    /// Checks the selected expert runner used by eager prefill.
    fn supports_prepared_prefill(&self, input: &Tensor) -> bool {
        self.router.supports_prepared_prefill(input)
            && input
                .dims3()
                .is_ok_and(|(b, t, h)| b == 1 && t > 1 && h > 0)
            && input.is_contiguous()
            && input.dtype() == candle::DType::BF16
            && (self
                .fp8_runner
                .as_ref()
                .is_some_and(|runner| runner.supports_prepared_prefill_input(input))
                || self.flashinfer_prefill_runner().is_some_and(|runner| {
                    input
                        .flatten(0, 1)
                        .is_ok_and(|rows| runner.supports_rows(&rows))
                })
                || self.prefill_runner.as_ref().is_some_and(|runner| {
                    input
                        .flatten(0, 1)
                        .is_ok_and(|rows| runner.supports_prepared_input(&rows))
                }))
            && self
                .shared_expert
                .as_ref()
                .is_none_or(|s| s.supports_prepared_prefill(input))
    }

    /// Records router, the selected routed prefill and shared branch into retained slots.
    fn prepare_prefill_program(
        &self,
        program: &mut PreparedProgram,
        input: &Tensor,
    ) -> Result<Tensor> {
        if !self.supports_prepared_prefill(input) {
            candle::bail!("unsupported prepared sparse prefill")
        }
        let (_, tokens, hidden) = input.dims3()?;
        let logits = self.router.prepare_prefill(program, input)?;
        let rows = input.reshape((tokens, hidden))?;
        let logits = logits.flatten(0, 1)?;
        let routed = if let Some(runner) = &self.fp8_runner {
            runner.prepare_prefill(program, &rows, &logits)?
        } else if let Some(runner) = self.flashinfer_prefill_runner() {
            runner.prepare_prefill(program, &rows, &logits)?
        } else if let Some(runner) = &self.prefill_runner {
            runner.prepare(program, &rows, &logits)?
        } else {
            candle::bail!("prepared sparse prefill has no selected routed runner");
        }
        .reshape((1, tokens, hidden))?;
        #[cfg(test)]
        let routed = {
            use crate::test_support::tensor_capture as capture;
            if std::env::var_os("TAU_FLASHINFER_MOE_DIAGNOSTIC").is_some()
                && capture::active()
            {
                let observed = [
                    ("moe-input", rows.clone()),
                    ("moe-router", logits.clone()),
                    ("moe-routed", routed.clone()),
                ];
                program.push(Box::new(move || {
                    for (name, tensor) in &observed {
                        capture::tensor(
                            name,
                            &tensor.to_device(&candle::Device::Cpu)?.copy()?,
                        );
                    }
                    Ok(())
                }));
                capture::substitute("moe-routed", routed)
            } else {
                routed
            }
        };
        match &self.shared_expert {
            Some(shared) => shared.prepare_prefill_combine(program, input, &routed),
            None => Ok(routed),
        }
    }
    /// Runs explicitly selected tensor decode outside a retained operation list.
    fn forward_decode(&self, input: &Tensor) -> Result<Tensor> {
        if self.requires_prepared_decode() {
            candle::bail!(
                "FlashInfer BF16 MoE decode requires prepared single-token decode"
            );
        }
        self.forward_phase(input, Execution::Decode)
    }
    /// Checks the entire single-token block before preparing or advancing state.
    fn supports_prepared_decode(&self, input: &Tensor) -> bool {
        let routed = if self.requires_prepared_decode() {
            self.flashinfer_runner
                .as_ref()
                .is_some_and(|runner| runner.supports_decode_input(input))
        } else {
            self.fused_moe_runner
                .as_ref()
                .is_some_and(|runner| runner.supports_prepared_input(input))
                || self
                    .fp8_runner
                    .as_ref()
                    .is_some_and(|runner| runner.supports_prepared_input(input))
        };
        routed
            && self.router.supports_prepared_decode(input)
            && self
                .shared_expert
                .as_ref()
                .is_none_or(|shared| shared.supports_prepared_decode(input))
    }

    /// Records routing, routed experts and the independent shared branch.
    /// Selected experts are device values recomputed on every replay, never
    /// host decisions baked into the graph's fixed topology or addresses.
    fn prepare_decode_program(
        &self,
        program: &mut PreparedProgram,
        input: &Tensor,
    ) -> Result<Tensor> {
        if !self.supports_prepared_decode(input) {
            candle::bail!("unsupported prepared sparse MoE block")
        }
        if let Some(runner) = &self.flashinfer_runner
            && runner.uses_decode()
        {
            let shared = self.shared_expert.as_ref().ok_or_else(|| {
                candle::Error::Msg(
                    "FlashInfer BF16 MoE decode requires a shared expert".to_owned(),
                )
            })?;
            let (routed, output) = runner.prepare_decode(
                program,
                input,
                |branch| self.router.prepare_decode_program(branch, input),
                |branch| shared.prepare_shared_decode(branch, input),
            )?;
            #[cfg(test)]
            let routed = {
                use crate::test_support::tensor_capture as capture;
                capture::tensor("moe-routed", &routed);
                capture::substitute("moe-routed", routed)
            };
            return shared.combine_shared_decode(program, input, &routed, &output);
        }
        if let (Some(runner), Some(shared)) =
            (&self.fused_moe_runner, &self.shared_expert)
        {
            // Keep the native workspace on its owning stream and queue the
            // heavier routed branch before the independent shared MLP.
            let (routed, output) = program.prepare_decode_fork(
                |branch| {
                    let logits = self.router.prepare_decode_program(branch, input)?;
                    runner.prepare_decode_program(branch, input, &logits)
                },
                |branch| shared.prepare_shared_decode(branch, input),
            )?;
            return shared.combine_shared_decode(program, input, &routed, &output);
        }
        let logits = self.router.prepare_decode_program(program, input)?;
        let routed = if let Some(runner) = &self.fused_moe_runner {
            runner.prepare_decode_program(program, input, &logits)?
        } else if let Some(runner) = &self.fp8_runner {
            let hidden = input.dim(2)?;
            runner
                .prepare(
                    program,
                    &input.reshape((1, hidden))?,
                    &logits.reshape((1, logits.elem_count()))?,
                )?
                .reshape((1, 1, hidden))?
        } else {
            unreachable!("validated routed runner")
        };
        match &self.shared_expert {
            Some(shared) => shared.prepare_decode_combine(program, input, &routed),
            None => Ok(routed),
        }
    }
}
