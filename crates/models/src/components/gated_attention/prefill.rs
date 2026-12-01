//! Prepared chunk attention with eager normalization and rounding boundaries.
//! BF16 and FP8 keep their rotary precision and grouped KV dispatch. Prefix plans
//! share reserved tensor storage.

mod layout;

use super::GatedAttention;
use super::capacity::{fused_bf16_prefill_geometry, prefill_score_context_limit};
use crate::components::PreparedProgram;
use candle::{DType, Result, Tensor};
use tau_cuda_kernels::Fp8TmaOutputRole;

impl GatedAttention {
    /// Checks storage/geometry before a model prepares slots or advances state.
    /// Normal-layout reserved KV lets live-prefix copies retain eager GEMM strides.
    pub(crate) fn supports_prepared_prefill(&self, input: &Tensor) -> bool {
        let (cos, _, _) = self.rotary.prepared_parameters();
        self.optimize_kernel
            && self.kv_cache.request_limit.is_some()
            && self.kv_cache.buffers.is_some()
            && !self.kv_cache.transposed_keys
            && (self.paged_attention.is_some()
                || input.dim(1).is_ok_and(|rows| {
                    self.kv_cache.capacity()
                        <= prefill_score_context_limit(self.num_heads, rows)
                }))
            && matches!(cos.dtype(), DType::F32 | DType::BF16)
            && [&self.q_proj, &self.k_proj, &self.v_proj]
                .iter()
                .all(|p| p.supports_prepared_prefill(input))
            && self.o_proj.supports_prepared_weights()
    }

    /// Validates the whole chunk before any earlier layer can publish state.
    pub(crate) fn validate_prefill_offset(
        &self,
        batch: usize,
        tokens: usize,
        offset: usize,
    ) -> Result<()> {
        if self.kv_cache.decode_pages_active {
            candle::bail!(
                "prefill after TRT-LLM generation requires a new cache reservation"
            )
        }
        self.kv_cache
            .validate_append(batch, tokens, offset)
            .map(|_| ())
    }

    /// Publishes only the logical prefix; registered copies already wrote KV.
    pub(crate) fn publish_prefill_position(&mut self, end: usize) {
        self.kv_cache.len = end;
    }

    /// Preserves eager partial-RoPE materialization, coefficient dtype and FMA
    /// association. The non-rotary tail remains unchanged BF16 storage.
    fn prepare_rotary(
        &self,
        program: &mut PreparedProgram,
        input: &Tensor,
        offset: usize,
    ) -> Result<Tensor> {
        let (_, _, tokens, dim) = input.dims4()?;
        let (cos, sin, rotary) = self.rotary.prepared_parameters();
        if self.q_proj.is_fp8() {
            return program.rotary_bf16_storage(
                input,
                &cos.narrow(0, offset, tokens)?,
                &sin.narrow(0, offset, tokens)?,
                rotary,
            );
        }
        let part = program.materialize(&input.narrow(3, 0, rotary)?)?;
        let part = if part.dtype() == cos.dtype() {
            part
        } else {
            program.cast(&part, cos.dtype())?
        };
        let rotated = program.rotary(
            &part,
            &cos.narrow(0, offset, tokens)?,
            &sin.narrow(0, offset, tokens)?,
        )?;
        let rotated = if rotated.dtype() == input.dtype() {
            rotated
        } else {
            program.cast(&rotated, input.dtype())?
        };
        if dim == rotary {
            return Ok(rotated);
        }
        program.concat_last(&[&rotated, &input.narrow(3, rotary, dim - rotary)?])
    }

    /// Expands grouped KV heads with eager token/head order into reserved packed
    /// rows. Dynamic prefix length changes layout metadata, not weight storage.
    fn expand_kv(
        &self,
        program: &mut PreparedProgram,
        input: &Tensor,
    ) -> Result<Tensor> {
        let tokens = input.dim(2)?;
        let expanded = input.unsqueeze(2)?.broadcast_as((
            1,
            self.num_kv_heads,
            self.num_kv_groups,
            tokens,
            self.head_dim,
        ))?;
        program.materialize(&expanded)?.reshape((
            1,
            self.num_heads,
            tokens,
            self.head_dim,
        ))
    }

    /// Registers fused attention over the request's retained HND pages.
    fn prepare_paged_prefill_program(
        &self,
        program: &mut PreparedProgram,
        input: &Tensor,
        offset: usize,
    ) -> Result<Tensor> {
        let backend = self.paged_attention.ok_or_else(|| {
            candle::Error::Msg(
                "missing paged attention image for reserved cache".to_owned(),
            )
        })?;
        let (1, rows, _) = input.dims3()? else {
            candle::bail!("paged prefill requires batch one");
        };
        let qg = self.q_proj.prepare_prefill(program, input)?.reshape((
            1,
            rows,
            self.num_heads,
            2 * self.head_dim,
        ))?;
        let key = self.k_proj.prepare_prefill(program, input)?.reshape((
            1,
            rows,
            self.num_kv_heads,
            self.head_dim,
        ))?;
        let value = self.v_proj.prepare_prefill(program, input)?.reshape((
            1,
            rows,
            self.num_kv_heads,
            self.head_dim,
        ))?;
        let (cached_key, cached_value) =
            self.kv_cache.prefill_pages.as_ref().ok_or_else(|| {
                candle::Error::Msg("missing paged prefill cache".to_owned())
            })?;
        let context = program.prepare_paged_prefill(
            backend,
            &qg,
            &key,
            &value,
            self.q_norm.prepared_parameters(),
            self.k_norm.prepared_parameters(),
            self.rotary.prepared_parameters(),
            (cached_key, cached_value),
            offset,
        )?;
        let gated = if self.fp32_gate {
            program.attention_gate_fp32(&context, &qg)?
        } else {
            program.attention_gate_bf16(&context, &qg)?
        };
        self.o_proj.prepare_prefill_with_output_role(
            program,
            &gated,
            Some(Fp8TmaOutputRole::AttentionOutput),
        )
    }

    /// Runs the same paged operations when the model uses ordinary layer traversal.
    /// The prepared paged context also handles a single-token prompt.
    pub(super) fn forward_paged(
        &mut self,
        input: &Tensor,
        offset: usize,
        end: usize,
    ) -> Result<Tensor> {
        let resources =
            crate::components::ProgramResources::for_execution(input.device())?;
        let mut program = PreparedProgram::with_resources(resources);
        let rows = input.dim(1)?;
        let limit = tau_cuda_kernels::FlashInferAttention::PAGED_MAX_QUERY_TOKENS;
        let output = if rows <= limit {
            let output =
                self.prepare_paged_prefill_program(&mut program, input, offset)?;
            program.run()?;
            output
        } else {
            let mut parts = Vec::new();
            for start in (0..rows).step_by(limit) {
                let chunk = input.narrow(1, start, (rows - start).min(limit))?;
                parts.push(self.prepare_paged_prefill_program(
                    &mut program,
                    &chunk,
                    offset + start,
                )?);
            }
            program.run()?;
            Tensor::cat(&parts, 1)?
        };
        self.kv_cache.len = end;
        Ok(output)
    }

    /// Registers projection -> query/key norm -> rotary -> KV append -> attention
    /// -> output gate/projection into reserved slots. FP8 reads shared KV heads
    /// directly and fuses rotary/layout, score processing and output gating while
    /// retaining the original BF16/F32 boundaries. Prepared BF16 also consumes
    /// the packed output gate directly when writing the O-projection input.
    pub(crate) fn prepare_prefill_program(
        &self,
        program: &mut PreparedProgram,
        input: &Tensor,
        mask: &Tensor,
        offset: usize,
        variable_length: bool,
    ) -> Result<Tensor> {
        if !self.supports_prepared_prefill(input) {
            candle::bail!("unsupported prepared attention prefill")
        }
        if self.paged_attention.is_some() {
            if !self.kv_cache.paged {
                candle::bail!(
                    "paged prefill requires its reserved page buffers; start a new reservation or select --fused-prefill-attention=false"
                );
            }
            return self.prepare_paged_prefill_program(program, input, offset);
        }
        let tokens = input.dim(1)?;
        let bf16_projection = !self.q_proj.is_fp8();
        let qg = self.q_proj.prepare_prefill(program, input)?.reshape((
            1,
            tokens,
            self.num_heads,
            self.head_dim * 2,
        ))?;
        let query = qg.narrow(3, 0, self.head_dim)?;
        let query = self
            .q_norm
            .prepare_prefill_query(program, &query)?
            .transpose(1, 2)?;
        let packed_gate = bf16_projection || self.fp32_gate;
        let gate = if bf16_projection {
            // Keep the former gate-copy ordinal in the shared prefill arena.
            let _ = program.buffer((1, tokens, self.num_heads, self.head_dim))?;
            None
        } else if packed_gate {
            None
        } else {
            Some(
                program
                    .materialize(&qg.narrow(3, self.head_dim, self.head_dim)?)?
                    .reshape((1, tokens, self.query_width))?,
            )
        };
        let kp = self.k_proj.prepare_prefill(program, input)?.reshape((
            1,
            tokens,
            self.num_kv_heads,
            self.head_dim,
        ))?;
        let key = self.k_norm.prepare_prefill(program, &kp)?.transpose(1, 2)?;
        let value = self
            .v_proj
            .prepare_prefill(program, input)?
            .reshape((1, tokens, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let (cached_key, cached_value) = self.kv_cache.buffers.as_ref().unwrap();
        let capacity = self.kv_cache.capacity();
        let destination_key = cached_key.narrow(2, offset, tokens)?;
        let destination_value = cached_value.narrow(2, offset, tokens)?;
        let (query, packed_key) = if variable_length {
            // Bind both destinations before executing the variable-length plan.
            let (cos, sin, rotary) = self.rotary.prepared_parameters();
            let cos = cos.narrow(0, offset, tokens)?;
            let sin = sin.narrow(0, offset, tokens)?;
            let output = program.buffer(query.shape().clone())?;
            let query =
                program.rotary_bf16_layout_into(&query, &cos, &sin, rotary, output)?;
            program.rotary_bf16_layout_into(
                &key,
                &cos,
                &sin,
                rotary,
                destination_key,
            )?;
            (query, None)
        } else {
            (
                self.prepare_rotary(program, &query, offset)?,
                Some((self.prepare_rotary(program, &key, offset)?, destination_key)),
            )
        };
        let value = program.materialize(&value)?;
        if let Some((key, destination)) = packed_key {
            program.copy_rows(
                &key,
                &destination,
                self.num_kv_heads,
                tokens * self.head_dim,
                tokens * self.head_dim,
                capacity * self.head_dim,
            )?;
        }
        program.copy_rows(
            &value,
            &destination_value,
            self.num_kv_heads,
            tokens * self.head_dim,
            tokens * self.head_dim,
            capacity * self.head_dim,
        )?;
        let end = offset + tokens;
        let key = cached_key.narrow(2, 0, end)?;
        let value = cached_value.narrow(2, 0, end)?;
        let max_grouped_rows = if variable_length {
            crate::ModelLoadOptions::DEFAULT_FLASHINFER_PREFILL_CHUNK_SIZE
        } else {
            super::context::BF16_GROUPED_PREFILL_CHUNK
        };
        let bf16_grouped = !self.q_proj.is_fp8()
            && self.supports_grouped_bf16_prefill(
                &query,
                &key,
                &value,
                max_grouped_rows,
            );
        if variable_length && !bf16_grouped {
            candle::bail!(
                "variable-length BF16 prefill requires grouped attention for {tokens} query tokens and {end} live KV tokens"
            )
        }
        let fused = if self.fused_bf16_prefill_attention
            && variable_length
            && bf16_grouped
            && fused_bf16_prefill_geometry(tokens, end)
            && std::env::var_os("TAU_PREFILL_PV").is_none()
        {
            let context = if self.shared_prefill_tile && self.num_heads == 16 {
                program.fused_bf16_prefill_attention(&query, &key, &value, true)?
            } else {
                let backend = self.flashinfer_attention.ok_or_else(|| {
                    candle::Error::Msg(
                        "selected FlashInfer prefill has no bound bundle".to_owned(),
                    )
                })?;
                program.flashinfer_prefill_attention(backend, &query, &key, &value)?
            };
            Some(context.ok_or_else(|| candle::Error::Msg(format!(
                "selected fused attention cannot prepare {tokens} query tokens and {end} live KV tokens"
            )))?)
        } else {
            None
        };
        let context = if let Some(fused) = fused {
            fused
        } else {
            let grouped = self.q_proj.is_fp8() || bf16_grouped;
            let (key, value) = if grouped {
                (key, value)
            } else {
                (
                    self.expand_kv(program, &key)?,
                    self.expand_kv(program, &value)?,
                )
            };
            let query = if variable_length || self.q_proj.is_fp8() {
                query
            } else {
                program.materialize(&query)?
            };
            let key = key.transpose(2, 3)?;
            let scores = if grouped {
                program.grouped_matmul(&query, &key)?
            } else {
                let key = program.materialize(&key)?;
                program.matmul(&query, &key)?
            };
            let scale = 1. / (self.head_dim as f64).sqrt();
            let probabilities = if variable_length || self.q_proj.is_fp8() {
                program
                    .prefill_attention_probabilities_in_place(&scores, mask, scale)?
            } else if grouped {
                program.prefill_attention_probabilities(&scores, mask, scale)?
            } else {
                let scores = program.affine(&scores, scale, 0.)?;
                let scores = program.binary("badd", &scores, mask)?;
                let scores = program.cast(&scores, DType::F32)?;
                let probabilities = program.softmax_last(&scores)?;
                program.cast(&probabilities, DType::BF16)?
            };
            // Grouped cuBLAS is the default for the variable-length schedule.
            // An explicit PV selection still goes through its checked registrar.
            let grouped_default = if variable_length {
                std::env::var_os("TAU_PREFILL_PV").is_none()
            } else {
                tokens < 256
            };
            if bf16_grouped && grouped_default {
                program.grouped_matmul(&probabilities, &value)?
            } else if grouped {
                program.grouped_prefill_pv(&probabilities, &value)?
            } else {
                program.matmul(&probabilities, &value)?
            }
        };
        let gated = if let Some(gate) = gate {
            let context = program.materialize(&context.transpose(1, 2)?)?.reshape((
                1,
                tokens,
                self.query_width,
            ))?;
            let gate = program.unary("usigmoid", &gate)?;
            program.binary("bmul", &context, &gate)?
        } else {
            if bf16_projection {
                // Keep the context and sigmoid ordinals so the fused gate writes
                // into the original gated-output slot across fixed and tail plans.
                let _ = program.buffer((1, tokens, self.num_heads, self.head_dim))?;
                if !self.fp32_gate {
                    let _ = program.buffer((1, tokens, self.query_width))?;
                }
            }
            if self.fp32_gate {
                program.attention_gate_fp32(&context, &qg)?
            } else {
                program.attention_gate_bf16(&context, &qg)?
            }
        };
        self.o_proj.prepare_prefill_with_output_role(
            program,
            &gated,
            Some(Fp8TmaOutputRole::AttentionOutput),
        )
    }
}
