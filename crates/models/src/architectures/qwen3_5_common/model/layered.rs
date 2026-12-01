//! Decode-only orchestration for complete prepared layer programs. Embedding,
//! final norm and vocabulary projection stay outside these layer captures.

use super::*;
use crate::components::{ProgramResources, write_metadata};
use std::rc::Rc;

/// Stream-local resources and one live position packet shared by every prepared
/// layer. Individual layers retain their graphs and activation slots. This unit
/// prevents one cuBLAS workspace and one metadata copy per layer; full-forward
/// preparation can reuse the same resource interface in its next milestone.
#[derive(Debug)]
pub(super) struct LayerDecode {
    resources: Rc<ProgramResources>,
    metadata: Tensor,
}

impl<F: GraphFeedForward> HybridTextModel<F> {
    /// Validates the entire request before any layer advances state, then queues
    /// embedding, ordered layer programs and final norm on one serialized stream.
    /// FP8 uses this traversal both with graphs disabled and with layer capture;
    /// the capture flag changes scheduling, not operations or rounding boundaries.
    /// Capture requires support from every layer and surfaces its errors.
    /// Uncaptured execution may choose ordinary operations during preparation.
    pub(super) fn forward_prepared_layers(
        &mut self,
        input: &Tensor,
        offset: usize,
        capture: bool,
        strict: bool,
    ) -> CandleResult<Tensor> {
        if input.dims2()? != (1, 1) {
            candle::bail!("prepared layer traversal requires one decode token")
        }
        let position = u32::try_from(offset).map_err(candle::Error::wrap)?;
        if capture && self.device.as_cuda_device()?.is_event_tracking() {
            candle::bail!("layer capture requires a private capture device")
        }
        for layer in &self.layers {
            layer.validate_decode_offset(offset)?;
        }
        self.handoff_for_decode(offset)?;
        let probe = self.embed_tokens.embeddings().narrow(0, 0, 1)?.reshape((
            1,
            1,
            self.embed_tokens.embeddings().dim(1)?,
        ))?;
        if strict {
            for layer in &self.layers {
                if !layer.supports_prepared_decode(&probe)
                    || !layer.validate_prepared_decode(offset)?
                {
                    candle::bail!(
                        "the selected decode traversal requires compatible prepared operators and a KV reservation in every layer"
                    );
                }
            }
        }
        let supported = strict
            || self
                .layers
                .iter()
                .any(|l| l.supports_prepared_decode(&probe));
        if !supported {
            return self.forward_eager(input, offset, GraphPhase::Decode);
        }
        if self.layered.is_none() {
            self.layered = Some(LayerDecode {
                resources: if capture {
                    ProgramResources::new(&self.device)?
                } else {
                    ProgramResources::for_execution(&self.device)?
                },
                metadata: Tensor::zeros(3, DType::U32, &self.device)?,
            });
        }
        let owner = self.layered.as_ref().unwrap();
        // Layers consume positions only: embedding handles the actual token
        // outside capture, so the packet's unused token field is zero.
        write_metadata(
            &owner.metadata,
            [
                0,
                position,
                position.checked_add(1).ok_or_else(|| {
                    candle::Error::Msg(String::from("decode length exceeds u32"))
                })?,
            ],
        )?;
        let mut hidden = self.embed_residual(input)?;
        for (index, layer) in self.layers.iter_mut().enumerate() {
            #[cfg(test)]
            let _scope = crate::test_support::tensor_capture::root_scope(format!(
                "layer-{index}-"
            ));
            #[cfg(not(test))]
            let _ = index;
            hidden = if strict || layer.supports_prepared_decode(&probe) {
                layer.forward_prepared_layer(
                    &hidden,
                    &owner.metadata,
                    Rc::clone(&owner.resources),
                    offset,
                    capture,
                )
            } else {
                layer.forward_eager_phase(&hidden, None, offset, GraphPhase::Decode)
            }
            .map_err(|e| candle::Error::Msg(format!("decoder layer {index}: {e}")))?;
            #[cfg(test)]
            crate::test_support::tensor_capture::tensor("hidden", &hidden);
        }
        self.normalize_residual(&hidden)
    }
}

impl<F: GraphFeedForward> HybridCausalLm<F> {
    /// BF16 layer mode shares the complete decoder arithmetic through per-layer capture.
    pub(super) fn uses_layer_decode(&self) -> bool {
        self.fp8_weights
            || ((self.requires_prepared_decode
                || self.uses_prepared_flashinfer_prefill())
                && self.cuda_graph == CudaGraphMode::Layer)
    }

    /// Preserves the former tensor-composed implementation for matched-history
    /// diagnostics. It is an explicit arithmetic control, not graph-mode policy.
    #[cfg(test)]
    pub(crate) fn forward_legacy_decode(
        &mut self,
        token: u32,
        offset: usize,
    ) -> CandleResult<Tensor> {
        let input = Tensor::new(&[[token]], &self.model.device)?;
        self.model
            .forward_eager(&input, offset, GraphPhase::Decode)?
            .apply(&self.lm_head)
    }

    /// Gives diagnostics the original cache-layout policy without altering the
    /// production reservation policy shared by optimized FP8 decode modes.
    #[cfg(test)]
    pub(crate) fn reserve_legacy_decode_cache(
        &mut self,
        capacity: usize,
    ) -> CandleResult<()> {
        self.full_graph = None;
        for layer in &mut self.model.layers {
            layer.reserve_kv_cache(capacity)?;
        }
        Ok(())
    }

    /// Host-token decode boundary for layer programs. Bounds are checked without
    /// a device-to-host token read; the engine already has this token on the CPU.
    /// Complete-forward capture remains selected separately before this method.
    pub(super) fn forward_layer_token(
        &mut self,
        token: u32,
        offset: usize,
        capture: bool,
    ) -> CandleResult<Tensor> {
        if token as usize >= self.model.embed_tokens.embeddings().dim(0)? {
            candle::bail!("decode token out of bounds")
        }
        let input = Tensor::new(&[[token]], &self.model.device)?;
        let strict = capture
            || self.requires_prepared_decode
            || self.uses_prepared_flashinfer_prefill();
        self.model
            .forward_prepared_layers(&input, offset, capture, strict)?
            .apply(&self.lm_head)
    }

    /// Same retained layer slots, executed uncaptured for exact replay controls.
    #[cfg(test)]
    pub(crate) fn forward_layers_prepared_eager(
        &mut self,
        token: u32,
        offset: usize,
    ) -> CandleResult<Tensor> {
        self.forward_layer_token(token, offset, false)
    }

    /// Actual layer output slots; callers snapshot them before the next step.
    #[cfg(test)]
    pub(crate) fn layered_outputs(&self) -> Vec<&Tensor> {
        self.model
            .layers
            .iter()
            .map(|layer| layer.prepared_layer_info().expect("qualified layer").0)
            .collect()
    }

    /// Inspects live graph/program ownership without adding production metrics.
    /// The identities establish one library owner and stable per-layer slots.
    #[cfg(test)]
    pub(crate) fn layered_storage(&self) -> Vec<(u64, u64, usize, usize)> {
        use crate::components::graph_tensor_address;
        self.model
            .layers
            .iter()
            .map(|layer| {
                let (output, input, execution) =
                    layer.prepared_layer_info().expect("qualified layer");
                (
                    graph_tensor_address(input),
                    graph_tensor_address(output),
                    execution.blas_identity().expect("prepared BF16 projection"),
                    execution.allocation_nodes().unwrap(),
                )
            })
            .collect()
    }
}
