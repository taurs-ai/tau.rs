//! Whole-forward graph ownership, prepared operation lifetime and state handoff.
use super::*;
use crate::components::{
    PreparedExecution, PreparedProgram, ProgramResources, write_metadata,
};
use tau_metrics::timing::DecodeTimer;

type CacheKey = Option<(candle::TensorId, candle::TensorId, usize, bool)>;

/// One model's embedding-to-logits decode program and optional CUDA graph.
/// Dense and MoE models retain metadata, outputs, weights and scratch through this
/// owner so replay sees stable addresses. The host updates token/position once,
/// replays all layers, then consumes logits for sampling outside the graph.
/// Cache identities invalidate capture before KV storage changes; warm-up state
/// restoration and request reset remain responsibilities of the model owner.
pub(super) struct FullDecodeGraph {
    // Drop the graph first so outstanding replay finishes before retained slots
    // and metadata owned by the remaining fields can be released.
    program: PreparedExecution,
    metadata: Tensor,
    output: Tensor,
    pub(super) keys: Vec<CacheKey>,
    #[cfg(test)]
    layer_outputs: Vec<Tensor>,
}

impl std::fmt::Debug for FullDecodeGraph {
    /// Reports capture status without dumping retained tensors or driver handles.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FullDecodeGraph")
            .field("captured", &self.program.is_captured())
            .finish_non_exhaustive()
    }
}

impl FullDecodeGraph {
    /// Records the already-warmed program once and rejects allocation/free nodes.
    /// Returns whether a new graph was created so capture counters stay accurate;
    /// later steps reuse the existing graph without recording the program again.
    fn ensure_capture(&mut self, tracing: bool) -> CandleResult<bool> {
        if self.program.is_captured() {
            return Ok(false);
        }
        // Measure cold recording/instantiation/inspection only. Preparation,
        // model warm-up and token replay are outside this startup diagnostic;
        // the already-captured hot path does not read the clock.
        let started = tracing.then(std::time::Instant::now);
        self.program.ensure_capture()?;
        if let Some(started) = started {
            eprintln!(
                "tau-models CUDA graph: captured complete decode forward; \
             allocation/free nodes=0; capture_us={:.3}",
                started.elapsed().as_secs_f64() * 1e6
            );
        }
        Ok(true)
    }
}

impl<F: GraphFeedForward> HybridCausalLm<F> {
    /// Selects whether a one-token decode may use the complete prepared program.
    /// Eligible BF16 requests keep the same operators when capture is disabled.
    /// FP8 graph-none and layer modes continue to use prepared layer traversal.
    pub(super) fn full_decode_capture(&self) -> Option<bool> {
        match self.cuda_graph {
            CudaGraphMode::Full => Some(true),
            CudaGraphMode::None
                if !self.fp8_weights
                    && self.model.dtype == DType::BF16
                    && self.model.device.is_cuda() =>
            {
                Some(false)
            }
            _ => None,
        }
    }

    /// Traces the same decode math with setup outside the full replay interval.
    /// Narrower modes bracket the complete ordinary forward, including any cold
    /// layer capture; capture counters identify those steps in the trace.
    pub(crate) fn forward_decode_token_timed(
        &mut self,
        token: u32,
        offset: usize,
        timing: &mut tau_metrics::timing::DecodeTimer,
    ) -> CandleResult<Tensor> {
        if let Some(capture) = self.full_decode_capture()
            && let Some(logits) =
                self.try_full_decode(token, offset, capture, Some(timing))?
        {
            return Ok(logits);
        }
        if self.uses_layer_decode() {
            timing.begin_forward("model_forward")?;
            let logits =
                self.forward_layer_token(token, offset, self.cuda_graph_enabled())?;
            timing.end_forward()?;
            return Ok(logits);
        }
        let input = Tensor::new(&[[token]], &self.model.device)?;
        timing.begin_forward("model_forward")?;
        let logits = self.forward_narrow_decode(&input, offset)?;
        timing.end_forward()?;
        Ok(logits)
    }

    /// Checks the complete decode contract before executing a token. Explicit
    /// full capture requires this contract. Uncaptured tensor-mode callers can
    /// only use the prepared variant when their geometry and cache support it.
    /// Cache identities guard captured addresses. A supported step validates its
    /// offset, seeds native state, updates metadata, then runs the prepared eager
    /// program or graph and publishes the new logical KV length. `None` means the
    /// caller may select narrower coverage before any step has executed.
    /// BF16 and FP8 use their existing prepared operators inside the same owner;
    /// capture never nests the per-layer graphs. Capture failures propagate.
    pub(super) fn try_full_decode(
        &mut self,
        token: u32,
        offset: usize,
        capture: bool,
        mut timing: Option<&mut DecodeTimer>,
    ) -> CandleResult<Option<Tensor>> {
        let (vocabulary, hidden) = self.model.embed_tokens.embeddings().dims2()?;
        if token as usize >= vocabulary || offset > u32::MAX as usize {
            candle::bail!("decode token or position out of bounds")
        }
        if self.full_graph.as_ref().is_some_and(|g| {
            g.keys
                .iter()
                .zip(&self.model.layers)
                .any(|(key, layer)| *key != layer.decode_cache_key())
        }) {
            self.full_graph = None;
        }
        if self.full_graph.is_none() {
            let probe = self
                .model
                .embed_tokens
                .embeddings()
                .narrow(0, 0, 1)?
                .reshape((1, 1, hidden))?;
            if !self.model.device.is_cuda()
                || self.model.dtype != DType::BF16
                || !self
                    .model
                    .layers
                    .iter()
                    .all(|l| l.supports_prepared_decode(&probe))
            {
                if self.requires_prepared_decode {
                    candle::bail!(
                        "FlashInfer decode requires prepared operators and a KV reservation for every layer"
                    );
                }
                if capture {
                    candle::bail!(
                        "--cuda-graph full requires complete prepared decode support for every layer; select --cuda-graph none or a supported layer policy"
                    );
                }
                return Ok(None);
            }
        }
        for layer in &self.model.layers {
            if !layer.validate_prepared_decode(offset)? {
                // An unreserved eager caller can keep a previous allocation
                // across reset. Its current request still uses tensor decode.
                if self.cuda_graph == CudaGraphMode::None
                    && !self.requires_prepared_decode
                {
                    return Ok(None);
                }
                candle::bail!("unsupported prepared attention")
            }
        }
        self.model.handoff_for_decode(offset)?;
        if self.full_graph.is_none() {
            self.full_graph = Some(self.prepare_full_decode(token, offset, capture)?);
        } else if capture
            && self
                .full_graph
                .as_ref()
                .is_some_and(|owner| !owner.program.is_captured())
            && self.model.device.as_cuda_device()?.is_event_tracking()
        {
            candle::bail!("prepared decode requires a private capture device")
        }
        for layer in &mut self.model.layers {
            layer.seed_decode_state()?;
        }
        let owner = self.full_graph.as_mut().unwrap();
        write_metadata(
            &owner.metadata,
            [
                token,
                offset as u32,
                u32::try_from(offset + 1).map_err(candle::Error::wrap)?,
            ],
        )?;
        if capture {
            let created = owner.ensure_capture(self.trace_graphs)?;
            if self.trace_graphs {
                self.full_graph_stats.forward_graph_captures += usize::from(created);
            }
        }
        // Diagnostic events surround only execution, never graph recording,
        // library warm-up, metadata copies or state restoration.
        if let Some(timer) = timing.as_deref_mut() {
            timer.begin_forward(if capture {
                "complete_forward_replay"
            } else {
                "model_forward"
            })?;
        }
        if capture {
            owner.program.replay()?;
            if self.trace_graphs {
                self.full_graph_stats.forward_graph_replays += 1;
            }
        } else {
            owner.program.run()?;
        }
        // Ordinary eager callers can retain a returned row across later steps.
        // The prepared output slot is reused, so return independent storage.
        let output = if self.cuda_graph == CudaGraphMode::None {
            owner.output.copy()?
        } else {
            owner.output.clone()
        };
        if let Some(timer) = timing {
            timer.end_forward()?;
        }
        for layer in &mut self.model.layers {
            layer.publish_decode_position(offset);
        }
        Ok(Some(output))
    }

    /// Builds the complete embedding-to-logits operation list and its fixed slots.
    /// Warm-up initializes library/kernel resources before capture. GDN snapshots
    /// restore the live state afterward; warming touches only the unused next KV
    /// slot, which the real decode step overwrites before consuming it.
    fn prepare_full_decode(
        &mut self,
        token: u32,
        offset: usize,
        capture: bool,
    ) -> CandleResult<FullDecodeGraph> {
        let device = self.model.device.clone();
        let mut program = if capture {
            PreparedProgram::new(&device)?
        } else {
            PreparedProgram::with_resources(ProgramResources::for_execution(&device)?)
        };
        let metadata = Tensor::zeros(3, DType::U32, &device)?;
        write_metadata(
            &metadata,
            [
                token,
                offset as u32,
                u32::try_from(offset + 1).map_err(candle::Error::wrap)?,
            ],
        )?;
        let weights = self.model.embed_tokens.embeddings();
        let hidden_size = weights.dim(1)?;
        let hidden = program.buffer((1, 1, hidden_size))?;
        let mut hidden = program.elementwise(
            0,
            &[weights, &metadata],
            hidden,
            hidden_size,
            hidden_size,
            0,
            false,
        )?;
        hidden = program.cast(&hidden, self.model.residual_dtype)?;
        let snapshots = self
            .model
            .layers
            .iter_mut()
            .map(|l| l.snapshot_decode_state())
            .collect::<CandleResult<Vec<_>>>()?;
        #[cfg(test)]
        let mut layer_outputs = Vec::new();
        for (layer_index, layer) in self.model.layers.iter_mut().enumerate() {
            #[cfg(test)]
            let _capture = crate::test_support::tensor_capture::scope(format!(
                "layer-{layer_index}-"
            ));
            #[cfg(not(test))]
            let _ = layer_index;
            hidden = layer.prepare_decode_program(&mut program, &hidden, &metadata)?;
            #[cfg(test)]
            crate::test_support::tensor_capture::tensor("hidden", &hidden);
            #[cfg(test)]
            layer_outputs.push(hidden.clone());
        }
        let norm = &self.model.norm;
        let normalized = if self.model.dtype != self.model.residual_dtype {
            norm.prepare_fp32_residual_norm(&mut program, &hidden, None)?
                .1
        } else {
            norm.prepare_decode_program(&mut program, &hidden)?
        };
        let output = program.linear(&normalized, &self.lm_head)?;
        // Warm-up writes only the unused KV slot at `offset`; live prefix and
        // logical lengths are unchanged. Restore every GDN state before capture.
        let warmed = program.run().and_then(|()| device.synchronize());
        let restored =
            self.model.layers.iter_mut().zip(&snapshots).try_for_each(
                |(layer, state)| layer.restore_decode_state(state.as_ref()),
            );
        warmed?;
        restored?;
        let program = PreparedExecution::new(program);
        Ok(FullDecodeGraph {
            program,
            metadata,
            output,
            keys: self
                .model
                .layers
                .iter()
                .map(|l| l.decode_cache_key())
                .collect(),
            #[cfg(test)]
            layer_outputs,
        })
    }

    /// Runs complete prepared decode without capture for numerical/lifecycle gates.
    /// It uses retained buffers, metadata and state handoff while queuing the
    /// operation list directly, qualifying preparation independently of replay.
    #[cfg(test)]
    pub(crate) fn forward_prepared_eager(
        &mut self,
        token: u32,
        offset: usize,
    ) -> CandleResult<Tensor> {
        self.try_full_decode(token, offset, false, None)?
            .ok_or_else(|| candle::Error::Msg("prepared decode unsupported".to_owned()))
    }

    /// Inspects the complete warmed operation list as a capture-readiness gate.
    /// This test-only graph is never replayed or published. Capture records work
    /// without advancing KV/GDN state; normal serving selects its graph policy.
    #[cfg(test)]
    pub(crate) fn prepared_decode_allocation_nodes(&self) -> CandleResult<usize> {
        let owner = self.full_graph.as_ref().ok_or_else(|| {
            candle::Error::Msg("decode program not prepared".to_owned())
        })?;
        owner.program.allocation_nodes()
    }

    /// Gives tests the actual layer output slots after an uncaptured program run.
    /// Callers read them before the next token overwrites the retained storage.
    #[cfg(test)]
    pub(crate) fn prepared_layer_outputs(&self) -> &[Tensor] {
        &self
            .full_graph
            .as_ref()
            .expect("prepared program")
            .layer_outputs
    }

    /// Pins complete-program storage, its one library owner and graph safety.
    /// FP8 gates compare this identity across resets, lengths and replay modes.
    #[cfg(test)]
    pub(crate) fn full_decode_identity(
        &self,
    ) -> CandleResult<(u64, u64, usize, usize)> {
        let owner = self.full_graph.as_ref().expect("prepared complete program");
        Ok((
            crate::components::graph_tensor_address(&owner.metadata),
            crate::components::graph_tensor_address(&owner.output),
            owner
                .program
                .blas_identity()
                .expect("prepared cuBLAS owner"),
            owner.program.allocation_nodes()?,
        ))
    }
}
