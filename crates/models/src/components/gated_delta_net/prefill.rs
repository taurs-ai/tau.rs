//! Fixed-output GDN prefill composition using the eager kernels and boundaries.
//! Incoming state is seeded outside the program; publication follows success.

mod policy;

use super::cuda::PrefillGdnQuantization;
use super::{GatedDeltaNet, GdnPrefillState};
use crate::components::PreparedProgram;
use candle::{DType, Result, Tensor};
use candle_nn::Activation;
pub(super) use policy::register_b64_profile;
use tau_cuda_kernels::Fp8TmaOutputRole;

impl GatedDeltaNet {
    /// Seeds reserved prefill inputs from eager or native decode state. Native
    /// export is explicitly outside execution/capture; ordinary chunk-to-chunk
    /// continuation only copies the two retained states without allocation.
    pub(crate) fn seed_reserved_prefill(
        &mut self,
        state: &GdnPrefillState,
    ) -> Result<()> {
        self.materialize_optimized_state()?;
        match (&self.conv_state, &self.recurrent_state) {
            (Some(conv), Some(memory)) => {
                PreparedProgram::copy_now(&conv.contiguous()?, &state.conv_input)?;
                PreparedProgram::copy_now(
                    &memory.contiguous()?,
                    &state.recurrent_input,
                )?;
            }
            (None, None) => {
                PreparedProgram::zero_now(&state.conv_input)?;
                PreparedProgram::zero_now(&state.recurrent_input)?;
            }
            _ => candle::bail!("incomplete GDN state before prepared prefill"),
        }
        // Until successful publication, the incoming slots are authoritative.
        // Warm-up may overwrite outgoing slots aliased by the previous chunk's
        // cache; pointing at read-only inputs prevents a double state advance.
        self.conv_state = Some(state.conv_input.as_detached_tensor());
        self.recurrent_state = Some(state.recurrent_input.as_detached_tensor());
        self.optimized_state_active = false;
        Ok(())
    }
    /// Checks this component before any prefill state can advance. The
    /// prepared contract deliberately excludes unsupported portable fallbacks.
    pub(crate) fn supports_prepared_prefill(&self, input: &Tensor) -> bool {
        ((self.precision.fp8_weights
            && self.precision.packed_prefill
            && self.precision.bf16_convolution_products)
            || self.flashinfer_prefill.is_some())
            && self.optimize_prefill
            && self.key_head_dim == 128
            && self.value_head_dim == 128
            && self.conv_kernel_size == 4
            && self.conv_activation == Activation::Silu
            && self.gate_activation == Activation::Silu
            && self.packed_projections.as_ref().is_some_and(|p| {
                p.qkvz_proj.supports_prepared_prefill(input)
                    && p.ba_proj.supports_prepared_prefill(input)
            })
            && self.out_proj.supports_prepared_weights()
    }

    /// Records packed projections, convolution, gates, recurrence, norm and final
    /// projection. Every mutable output/scratch belongs to the caller's reserved
    /// program buffers; raw convolution history and recurrent memory stay distinct.
    pub(crate) fn prepare_prefill_program(
        &self,
        program: &mut PreparedProgram,
        input: &Tensor,
        state: &GdnPrefillState,
    ) -> Result<Tensor> {
        if !self.supports_prepared_prefill(input) {
            candle::bail!("unsupported prepared GDN prefill")
        }
        let tokens = input.dim(1)?;
        let projections = self.packed_projections.as_ref().unwrap();
        let qkvz = projections.qkvz_proj.prepare_prefill(program, input)?;
        let ba = if self.flashinfer_prefill.is_some() {
            // Chunk geometry can select split-K for the packed gates. Keep the
            // partial sums in FP32 until the B/A values are stored in BF16.
            let (_, _, hidden) = input.dims3()?;
            let weight = projections.ba_proj.weight();
            program
                .matmul_fp32_reduction(&input.reshape((tokens, hidden))?, &weight.t()?)?
                .reshape((1, tokens, weight.dim(0)?))?
        } else {
            // FP8 mode and the native GDN control use the standard BF16 projection.
            projections.ba_proj.prepare_prefill(program, input)?
        };
        #[cfg(test)]
        {
            use crate::test_support::tensor_capture::eager_prefill_stage;
            eager_prefill_stage(program, "gdn-qkvz", &qkvz);
            eager_prefill_stage(program, "gdn-ba", &ba);
        }
        let raw = qkvz.narrow(2, 0, self.conv_width)?.transpose(1, 2)?;
        let fused = self.fuse_projected_prefill
            && raw.stride()[1] == 1
            && state.conv_input.is_contiguous();
        let block = self.uses_block_prefill(tokens);
        if block && !fused {
            candle::bail!(
                "selected GDN block prefill requires fused preparation with compatible operands"
            );
        }
        // The selected direct-storage block profile requires a live TMA binding.
        let direct = if block && self.precision.fp8_weights {
            Some(program.bind_gdn_direct_prefill(
                &raw,
                &self.conv_weight,
                [&ba, &self.dt_bias, &self.a_log],
                [&state.conv_input, &state.conv_output],
                [&state.recurrent_input, &state.recurrent_output],
            )?.ok_or_else(|| candle::Error::Msg("selected GDN direct-storage prefill cannot bind TMA; select native recurrence with an explicit warp count".to_owned()))?)
        } else {
            None
        };
        if let Some(direct) = &direct {
            direct.record_history(program)?;
        } else {
            // A short chunk keeps leading rows from the incoming history;
            // the rest are the latest raw projections before activation.
            for slot in 0..4 {
                let source = if tokens + slot < 4 {
                    state.conv_input.narrow(2, tokens + slot, 1)?
                } else {
                    raw.narrow(2, tokens + slot - 4, 1)?
                };
                let source = program.materialize(&source)?;
                let target = state.conv_output.narrow(2, slot, 1)?;
                program.copy_rows(&source, &target, self.conv_width, 1, 1, 4)?;
            }
        }
        let z = qkvz.narrow(2, self.conv_width, self.value_width)?;
        let (weight, epsilon) = self.norm.prefill_parameters();
        let quantization = if block {
            PrefillGdnQuantization::new(&self.out_proj, &z, weight, epsilon)
        } else {
            None
        };
        let use_strided_z = !self.precision.fp8_weights;
        let z = if use_strided_z || quantization.is_some() {
            // Preserve BF16 slot ordinals across plans that share this bank.
            let _ = program.buffer(z.shape().clone())?;
            z
        } else {
            program
                .materialize(&z)?
                .reshape((1, tokens, self.num_value_heads, 128))?
        };
        let readout = match direct {
            Some(direct) => direct.record_recurrence(program)?,
            None => {
                self.record_packed_prefill(program, &raw, &ba, state, fused, block)?
            }
        };
        #[cfg(test)]
        crate::test_support::tensor_capture::eager_prefill_stage(
            program,
            "gdn-readout",
            &readout,
        );
        if let Some(quantization) = quantization {
            return quantization.prepare(program, &self.out_proj, &readout);
        }
        let normalized = if use_strided_z {
            program.gdn_norm_strided_z(&readout, &z, weight, epsilon)?
        } else {
            program.gdn_norm(&readout, &z, weight, epsilon)?
        };
        let normalized = normalized.reshape((1, tokens, self.value_width))?;
        #[cfg(test)]
        crate::test_support::tensor_capture::eager_prefill_stage(
            program,
            "gdn-normalized",
            &normalized,
        );
        self.out_proj.prepare_prefill_with_output_role(
            program,
            &normalized,
            Some(Fp8TmaOutputRole::GdnOutput),
        )
    }

    /// Records packed prefill for a selected recurrence and publishes its final
    /// state into the layer's output slot.
    fn record_packed_prefill(
        &self,
        program: &mut PreparedProgram,
        raw: &Tensor,
        ba: &Tensor,
        state: &GdnPrefillState,
        fused: bool,
        block: bool,
    ) -> Result<Tensor> {
        let tokens = raw.dim(2)?;
        let flashinfer = self.flashinfer_prefill_for_span(tokens)?;
        let packed = if flashinfer.is_none() && fused && self.reference_precision {
            program.gdn_projected_gates(
                raw,
                &state.conv_input,
                &self.conv_weight,
                [ba, &self.dt_bias, &self.a_log],
                (self.num_key_heads, self.num_value_heads),
                self.round_prefill_normalized_qk(),
            )?
        } else {
            let beta = ba.narrow(2, 0, self.num_value_heads)?;
            let beta = if self.prefill_beta_uses_fp32(beta.dtype()) {
                let value = program.cast(&beta, DType::F32)?;
                let value = program.unary("usigmoid", &value)?;
                program.cast(&value, DType::BF16)?
            } else {
                program.unary("usigmoid", &beta)?
            };
            let a = ba.narrow(2, self.num_value_heads, self.num_value_heads)?;
            let a = program.cast(&a, DType::F32)?;
            let bias = program.cast(&self.dt_bias, DType::F32)?;
            let argument = program.binary("badd", &a, &bias)?;
            let zero = program.zero_constant()?;
            let positive = program.binary("bmaximum", &argument, &zero)?;
            let correction = program.unary("uabs", &argument)?;
            let correction = program.unary("uneg", &correction)?;
            let correction = program.unary("uexp", &correction)?;
            let correction = program.affine(&correction, 1., 1.)?;
            let correction = program.unary("ulog", &correction)?;
            let step = program.binary("badd", &positive, &correction)?;
            let gain = program.cast(&self.a_log, DType::F32)?;
            let gain = program.unary("uexp", &gain)?;
            let gain =
                program
                    .unary("uneg", &gain)?
                    .reshape((1, 1, self.num_value_heads))?;
            let decay = program.binary("bmul", &step, &gain)?;
            let alpha = program.unary("uexp", &decay)?;
            if let Some(backend) = flashinfer {
                let (readout, memory) = program.gdn_flashinfer_direct(
                    backend,
                    raw,
                    &state.conv_input,
                    &self.conv_weight,
                    [&alpha, &beta],
                    &state.recurrent_input,
                    self.round_prefill_normalized_qk(),
                    false,
                )?;
                program.copy_into(&memory, &state.recurrent_output)?;
                if self.trace_prefill {
                    program.push(Box::new(move || {
                        eprintln!(
                            "tau-models GDN variable-span graph enqueue: flashinfer-sm{}; value_heads={}; tokens={tokens}",
                            backend.architecture(),
                            backend.value_heads(),
                        );
                        Ok(())
                    }));
                }
                return Ok(readout);
            }
            if fused {
                program.gdn_convolution_prepare(
                    raw,
                    &state.conv_input,
                    &self.conv_weight,
                    [&alpha, &beta],
                    (self.num_key_heads, self.num_value_heads),
                    self.round_prefill_normalized_qk(),
                )?
            } else {
                let mixed = program
                    .gdn_convolution(
                        raw,
                        &state.conv_input,
                        &self.conv_weight,
                        self.precision.bf16_convolution_products,
                    )?
                    .transpose(1, 2)?;
                program.gdn_prepare(
                    &mixed,
                    &alpha,
                    &beta,
                    self.num_key_heads,
                    self.num_value_heads,
                    self.round_prefill_normalized_qk(),
                )?
            }
        };
        let (readout, memory) = if block {
            program.gdn_block_recurrence(
                &packed,
                &state.recurrent_input,
                super::cuda::BlockDecay::Projected {
                    ba,
                    bias: &self.dt_bias,
                    gain: &self.a_log,
                },
            )?
        } else {
            program.gdn_recurrence(
                &packed,
                &state.recurrent_input,
                self.prefill_warps,
                fused && self.uses_block_prefill(256),
            )?
        };
        program.copy_into(&memory, &state.recurrent_output)?;
        Ok(readout)
    }
}
