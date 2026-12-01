//! Whole-layer GDN graph eligibility, capture, replay and observations.
//!
//! The decoder retains separate prefill/decode graph slots. GDN owns native
//! recurrent state; captured prefill keeps explicit state input/output buffers.

use super::{HybridDecoderLayer, TokenMixer, finish_block, forward_block_output};
use crate::components::{CapturedGraph, GdnPrefillState, GraphFeedForward};
use crate::{CudaGraphStats, GraphPhase};
use candle::{Result as CandleResult, Tensor, Var};

/// Retains the complete GDN layer graph. In an isolated layer graph, replay
/// stages activations and publishes into separate output state slots. When
/// bound to model prefill, the graph reads and overwrites the model's residual
/// slot and advances its own persistent state slots. Native decode state
/// remains owned by GDN.
pub(super) struct GdnLayerGraph {
    graph: CapturedGraph<Box<dyn FnMut() -> CandleResult<()>>>,
    input: Var,
    output: Var,
    replays: usize,
    prefill_state: Option<GdnPrefillState>,
    bound: bool,
}

impl std::fmt::Debug for GdnLayerGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GdnLayerGraph")
            .field("replays", &self.replays)
            .finish_non_exhaustive()
    }
}

/// Captures post-attention norm, MLP and residual for a fixed BF16 chunk.
/// The closure reads the shared attention projection slot and publishes the
/// final FP32 residual back to the model's shared activation slot.
pub(super) struct PrefillPostGraph {
    graph: CapturedGraph<Box<dyn FnMut() -> CandleResult<()>>>,
    replays: usize,
}

impl std::fmt::Debug for PrefillPostGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrefillPostGraph")
            .field("replays", &self.replays)
            .finish_non_exhaustive()
    }
}

type GdnComputation = dyn FnMut(&Tensor) -> CandleResult<Tensor>;

impl<F: GraphFeedForward> HybridDecoderLayer<F> {
    /// Drops a prefill graph that recorded a different BF16 recurrence. Active
    /// sequence state stays with GDN and seeds the next prepared operation.
    pub(in crate::architectures::qwen3_5_common) fn set_register_b64_prefill_allowed(
        &mut self,
        allowed: bool,
    ) {
        if let TokenMixer::Linear(gdn) = &mut self.token_mixer
            && gdn.set_register_b64_prefill_allowed(allowed)
        {
            self.invalidate_gdn_prefill_graph();
        }
    }

    /// Releases the old capture before a recurrence or storage-policy change.
    /// GDN keeps its authoritative state for the next capture's initial seed.
    fn invalidate_gdn_prefill_graph(&mut self) {
        if let Some(graph) = self.prefill_graph.take()
            && self.trace_graphs
        {
            self.prepared_stats.gdn_layer_graph_captures += 1;
            self.prepared_stats.gdn_layer_graph_replays += graph.replays;
        }
    }

    /// Eligibility only: no cache mutation, warm-up, capture or replay.
    pub(super) fn supports_gdn_graph(
        &self,
        xs: &Tensor,
        phase: GraphPhase,
    ) -> CandleResult<bool> {
        let TokenMixer::Linear(gdn) = &self.token_mixer else {
            return Ok(false);
        };
        // Choose computation by token count, but graph ownership by phase below.
        // A full prefill chunk of size one can use the native single-token GDN
        // kernel too; it still belongs to the prefill graph, not the decode graph.
        // Multi-token chunks capture the same composed prefill path as eager.
        let native = xs.dim(1)? == 1;
        let dtype = self.input_layernorm.residual_normalized_dtype(xs);
        let supported = if native && xs.dtype() != dtype {
            self.input_layernorm
                .decode_activation_probe(xs)
                .is_some_and(|probe| gdn.supports_prepared_decode(&probe))
        } else if native {
            gdn.supports_prepared_decode(xs)
        } else {
            phase == GraphPhase::Prefill && gdn.supports_prefill_graph(xs, dtype)
        };
        Ok(supported && self.feed_forward.supports_layer_graph_input(xs, dtype))
    }

    /// Validates and executes the required whole-layer graph.
    pub(super) fn forward_gdn_graph(
        &mut self,
        xs: &Tensor,
        phase: GraphPhase,
    ) -> CandleResult<Tensor> {
        // Validate this input and capture a missing graph for the selected phase.
        self.ensure_gdn_graph(xs, phase)?;
        // Replay the prepared CUDA graph and update the layer's state.
        self.replay_gdn_graph(xs, phase)
    }

    /// Validates input compatibility and captures a graph only when its slot is empty.
    fn ensure_gdn_graph(&mut self, xs: &Tensor, phase: GraphPhase) -> CandleResult<()> {
        if phase == GraphPhase::Prefill
            && xs.dim(1)? == 1
            && let TokenMixer::Linear(layer) = &self.token_mixer
        {
            layer.flashinfer_prefill_for_span(1)?;
        }
        if !self.supports_gdn_graph(xs, phase)? {
            candle::bail!("GDN layer does not support this graph input/phase")
        }
        // Capture needs the special device policy established before weights and
        // buffers were allocated. Disabling per-allocation event tracking here
        // would be too late to make existing tensors safe for this graph lifecycle.
        let device = xs.device();
        if device.as_cuda_device()?.is_event_tracking() {
            candle::bail!(
                "GDN layer capture requires a capture device before loading tensors"
            )
        }
        if phase == GraphPhase::Prefill
            && self.prefill_graph.as_ref().is_some_and(|graph| graph.bound)
        {
            self.invalidate_gdn_prefill_graph();
        }
        // Retain one graph per phase across calls and request cache resets. A
        // prefill graph has the configured full-chunk shape; decode has one token.
        let slot = match phase {
            GraphPhase::Prefill => &self.prefill_graph,
            GraphPhase::Decode => &self.decode_graph,
        };
        // Replays keep the captured shapes and buffer addresses. A new shape in
        // an occupied slot is a contract error, not a request to resize its buffers
        // or capture an additional graph. Short prefill tails bypass this method.
        if let Some(graph) = slot {
            if graph.input.shape() != xs.shape() {
                candle::bail!(
                    "GDN layer graph input shape changed within a fixed graph phase"
                )
            }
            if graph.input.dtype() != xs.dtype()
                || !graph.input.device().same_device(xs.device())
            {
                candle::bail!("GDN layer graph input dtype or device changed")
            }
            return Ok(());
        }
        let graph = self.capture_gdn_graph(xs, None)?;
        let slot = match phase {
            GraphPhase::Prefill => &mut self.prefill_graph,
            GraphPhase::Decode => &mut self.decode_graph,
        };
        *slot = Some(graph);
        Ok(())
    }

    /// Allocates buffers, warms up, and captures a GDN layer after validation.
    /// The caller publishes the returned graph only after capture succeeds.
    fn capture_gdn_graph(
        &mut self,
        xs: &Tensor,
        activation: Option<&Var>,
    ) -> CandleResult<GdnLayerGraph> {
        let TokenMixer::Linear(gdn) = &mut self.token_mixer else {
            unreachable!("validated GDN graph")
        };
        let native = xs.dim(1)? == 1;
        let device = xs.device();
        // Capture owns either the model residual slot or a private staging
        // pair. Cold warm-up saves the shared residual before advancing it.
        let bound = activation.is_some();
        let (input, output) = match activation {
            Some(activation) => (activation.clone(), activation.clone()),
            None => {
                let input = Var::zeros(xs.shape(), xs.dtype(), device)?;
                input.set(xs)?;
                let output = Var::zeros(xs.shape(), xs.dtype(), device)?;
                (input, output)
            }
        };
        let saved_activation = activation.map(|value| value.copy()).transpose()?;
        // Multi-token prefill reads separate convolution/recurrent input
        // slots and writes output slots. Native single-token computation
        // instead updates the GDN runner's retained state buffers in place.
        let prefill_state = if native {
            None
        } else {
            Some(gdn.new_prefill_state()?)
        };
        let mut original_state = None;
        let mut compute_gdn: Box<GdnComputation> = if let Some(state) = &prefill_state {
            // Start from the layer's current state (or zeros for a fresh
            // request). The closure shares weights and fixed slots, but
            // uses private prefill cache handles during capture.
            if bound {
                gdn.seed_inplace_prefill(state)?;
                crate::components::GatedDeltaNet::save_inplace_warmup(state)?;
                Box::new(gdn.prefill_operation_with_storage(state, true))
            } else {
                gdn.seed_prefill_state(state)?;
                Box::new(gdn.prepared_prefill_operation(state))
            }
        } else {
            // Prepare native state outside capture, then take independent
            // snapshots so we can undo the state advance caused by warm-up.
            gdn.prepare_optimized_decode()?;
            original_state = Some(gdn.snapshot_optimized_state()?);
            Box::new(gdn.prepared_decode_operation()?)
        };
        // Own weight/module handles in the closure so captured resources stay
        // alive with the graph, without borrowing the decoder between calls.
        let input_norm = self.input_layernorm.clone();
        let post_norm = self.post_attention_layernorm.clone();
        let mlp = self.feed_forward.clone();
        let mut operation: Box<dyn FnMut() -> CandleResult<()>> = {
            let input = input.as_detached_tensor();
            let output = output.clone();
            Box::new(move || {
                // Use the same math as eager, with prepared GDN state. Ordinary
                // MLP forward is recorded inside this graph, never nested replay.
                let result = forward_block_output(
                    &input,
                    &input_norm,
                    &post_norm,
                    &mut compute_gdn,
                    |hidden| mlp.forward(hidden),
                    bound.then_some(output.as_tensor()),
                )?;
                if !bound {
                    output.set(&result)?;
                }
                Ok(())
            })
        };
        {
            // Execute the exact operation eagerly once, caching Candle's
            // host-to-device kernel metadata needed during capture. Finish
            // warm-up before restoring state and recording the graph; keep
            // this cache policy scoped to the operation being captured.
            let _cache = device.as_cuda_device()?.enable_cuda_graph_htod_cache();
            let result = operation();
            if let Some(snapshot) = &saved_activation {
                output.set(snapshot)?;
                crate::components::GatedDeltaNet::restore_inplace_warmup(
                    prefill_state
                        .as_ref()
                        .expect("bound capture is multi-token"),
                )?;
            }
            result?;
            device.synchronize()?;
        }
        // Native warm-up consumed the token. Restore the starting state before
        // real replay. Bound prefill already restored the residual and state
        // above, and the staging path warms only its private output slots.
        if let Some((conv, recurrent)) = original_state {
            gdn.seed_optimized_state(Some(&conv), Some(&recurrent))?;
        }
        // Capture records GPU work rather than executing another model step.
        // The closure is retained to keep its resources alive, but replay will
        // not call it again. forward_gdn_graph calls replay_gdn_graph after
        // this method returns. Publish the graph only after capture succeeds.
        // SAFETY: The closure owns weights and fixed input/output/state buffers.
        // All temporary tensors are released inside capture. The owner serializes
        // state handoff, replay, output consumption and teardown on this stream.
        let graph = unsafe { CapturedGraph::capture(device, operation) }?;
        Ok(GdnLayerGraph {
            graph,
            input,
            output,
            replays: 0,
            prefill_state,
            bound,
        })
    }

    /// Hot path: seed current state, copy input, replay, and publish final state.
    /// Called only after ensure_gdn_graph has established the shape and resources.
    fn replay_gdn_graph(
        &mut self,
        xs: &Tensor,
        phase: GraphPhase,
    ) -> CandleResult<Tensor> {
        let TokenMixer::Linear(gdn) = &mut self.token_mixer else {
            candle::bail!("GDN replay requires a GDN layer")
        };
        let slot = match phase {
            GraphPhase::Prefill => &mut self.prefill_graph,
            GraphPhase::Decode => &mut self.decode_graph,
        };
        // From here, newly captured and previously captured graphs use the same
        // path. Preparation stays outside capture because replay cannot execute
        // Rust cache bookkeeping or decide whether a request's state was reset.
        let graph = slot.as_mut().expect("ensure_gdn_graph prepared this phase");
        if let Some(state) = &graph.prefill_state {
            // Copy the latest authoritative state into the graph's input slots:
            // previous chunk outputs, eager/native state, or zeros after a reset.
            if graph.bound {
                gdn.seed_inplace_prefill(state)?;
            } else {
                gdn.seed_prefill_state(state)?;
            }
        } else {
            // Import eager/prefill state or zero after reset only when needed;
            // otherwise preserve the native buffers advanced by the last token.
            gdn.prepare_optimized_decode()?;
        }
        // Enqueue the new activations and replay on the same stream. Stream order
        // makes state/input copies finish before the recorded computation reads
        // them. Count successful launches; execution is asynchronous at this point.
        if graph.bound {
            if graph.input.as_tensor().id() != xs.id() {
                candle::bail!("GDN replay input differs from the bound prefill slot");
            }
        } else {
            graph.input.set(xs)?;
        }
        graph.graph.replay()?;
        if self.trace_graphs {
            graph.replays += 1;
        }
        if let Some(state) = &graph.prefill_state {
            // Point the original GDN's cache handles at the output state slots.
            // No host readback is needed: later chunks, eager tails and native
            // decode consume that state in stream order. Native replay already
            // updated its authoritative state in place and needs no publication.
            if graph.bound {
                gdn.publish_inplace_prefill(state);
            } else {
                gdn.publish_prefill_state(state);
            }
        }
        // This is a view of the reusable output slot, not an independent copy.
        // The caller must consume it in stream order before another replay of
        // this layer overwrites it, and skip the ordinary layer path for this call.
        Ok(graph.output.as_detached_tensor())
    }

    /// Full C256 prefill binds each GDN layer to the same model activation.
    pub(super) fn forward_bound_gdn(&mut self, activation: &Var) -> CandleResult<()> {
        if self.prefill_graph.as_ref().is_none_or(|graph| !graph.bound) {
            let TokenMixer::Linear(gdn) = &self.token_mixer else {
                candle::bail!("bound prefill requires GDN");
            };
            if !gdn.supports_inplace_prefill()
                || !self.supports_gdn_graph(activation, GraphPhase::Prefill)?
            {
                candle::bail!("unsupported bound GDN prefill");
            }
            self.invalidate_gdn_prefill_graph();
            self.prefill_graph =
                Some(self.capture_gdn_graph(activation, Some(activation))?);
        }
        self.replay_gdn_graph(activation, GraphPhase::Prefill)?;
        Ok(())
    }

    /// Attention stays outside capture because its KV prefix changes. Its final
    /// projection writes into branch and this graph consumes branch directly.
    pub(super) fn replay_bound_attention(
        &mut self,
        activation: &Var,
        branch: &Tensor,
    ) -> CandleResult<()> {
        if self.prefill_post_graph.is_none() {
            let saved = activation.copy()?;
            let device = activation.device();
            let output = activation.as_detached_tensor();
            let branch = branch.clone();
            let norm = self.post_attention_layernorm.clone();
            let mlp = self.feed_forward.clone();
            let mut operation: Box<dyn FnMut() -> CandleResult<()>> =
                Box::new(move || {
                    finish_block(
                        &output,
                        &norm,
                        &branch,
                        |xs| mlp.forward(xs),
                        Some(&output),
                        true,
                    )?;
                    Ok(())
                });
            {
                let _cache = device.as_cuda_device()?.enable_cuda_graph_htod_cache();
                let result = operation();
                activation.set(&saved)?;
                result?;
                device.synchronize()?;
            }
            // SAFETY: This closure owns the stable activation views and uses
            // the same private stream for setup and replay.
            let graph = unsafe { CapturedGraph::capture(device, operation) }?;
            self.prefill_post_graph = Some(PrefillPostGraph { graph, replays: 0 });
        }
        let graph = self.prefill_post_graph.as_mut().unwrap();
        graph.graph.replay()?;
        if self.trace_graphs {
            graph.replays += 1;
        }
        Ok(())
    }

    /// Counts captures and replays across both phases; traces record step deltas.
    /// Begin with the feed-forward block's counters, then add one capture and
    /// the replay count for each retained GDN prefill/decode graph. Complete
    /// forward graphs are counted separately by the model owner.
    pub(crate) fn cuda_graph_counts(&self) -> CudaGraphStats {
        if !self.trace_graphs {
            return CudaGraphStats::default();
        }
        let attention = self.prefill_post_graph.as_ref().map_or_else(
            CudaGraphStats::default,
            |graph| CudaGraphStats {
                mlp_graph_captures: 1,
                mlp_graph_replays: graph.replays,
                ..Default::default()
            },
        );
        [&self.decode_graph, &self.prefill_graph]
            .into_iter()
            .flatten()
            .fold(
                self.feed_forward
                    .cuda_graph_counts()
                    .merge(self.prepared_stats)
                    .merge(attention),
                |counts, graph| {
                    counts.merge(CudaGraphStats {
                        gdn_layer_graph_captures: 1,
                        gdn_layer_graph_replays: graph.replays,
                        ..Default::default()
                    })
                },
            )
    }
}

#[cfg(test)]
mod tests;
