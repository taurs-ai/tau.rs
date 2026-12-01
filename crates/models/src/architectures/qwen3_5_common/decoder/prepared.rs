//! Fixed-slot decode layer ownership. Arithmetic stays in the existing layer
//! composer; capture mechanics/resources are shared with full-forward programs.

use super::{HybridDecoderLayer, TokenMixer};
use crate::components::{
    GraphFeedForward, PreparedExecution, PreparedProgram, ProgramResources,
};
use candle::{Result, Tensor, Var};
use std::rc::Rc;

type CacheKey = Option<(candle::TensorId, candle::TensorId, usize, bool)>;

/// One complete decoder layer's retained decode program, input/output slots and
/// KV identity. Used initially for FP8; legacy BF16 layer/prefill graphs retain
/// their tuned path. The program shares immutable weights and native GDN state,
/// while owning its activation scratch. Captured work drops before these views.
pub(super) struct PreparedLayer {
    execution: PreparedExecution,
    input: Var,
    output: Tensor,
    key: CacheKey,
}

impl std::fmt::Debug for PreparedLayer {
    /// Reports retained shape and capture state without reading GPU tensor data.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedLayer")
            .field("execution", &self.execution)
            .field("input_shape", self.input.shape())
            .field("cache_key", &self.key)
            .finish_non_exhaustive()
    }
}

impl<F: GraphFeedForward> HybridDecoderLayer<F> {
    /// Runs one prepared layer with optional capture. The model selects support
    /// before this call and validates all cache offsets before any layer runs.
    /// Single-token prefill must never enter this explicit decode-only boundary.
    pub(in crate::architectures::qwen3_5_common) fn forward_prepared_layer(
        &mut self,
        input: &Tensor,
        metadata: &Tensor,
        resources: Rc<ProgramResources>,
        offset: usize,
        capture: bool,
    ) -> Result<Tensor> {
        self.validate_prepared_decode(offset)?;
        if self.prepared_decode.as_ref().is_some_and(|owner| {
            owner.key != self.decode_cache_key() || owner.input.shape() != input.shape()
        }) {
            self.prepared_decode = None;
        }
        if self.prepared_decode.is_none() {
            self.prepared_decode =
                Some(self.prepare_layer(input, metadata, resources)?);
        }
        self.seed_decode_state()?;
        let owner = self.prepared_decode.as_mut().unwrap();
        owner.input.set(input)?;
        let created = if capture {
            owner.execution.ensure_capture()?
        } else {
            false
        };
        if capture {
            owner.execution.replay()?;
        } else {
            owner.execution.run()?;
        }
        let output = owner.output.clone();
        self.publish_decode_position(offset);
        if self.trace_graphs {
            let stats = &mut self.prepared_stats;
            match self.token_mixer {
                TokenMixer::Linear(_) => {
                    stats.gdn_layer_graph_captures += usize::from(created);
                    stats.gdn_layer_graph_replays += usize::from(capture);
                }
                TokenMixer::Full(_) => {
                    stats.attention_layer_graph_captures += usize::from(created);
                    stats.attention_layer_graph_replays += usize::from(capture);
                }
            }
        }
        Ok(output)
    }

    /// Allocates one layer's slots and warms its program before capture. GDN
    /// snapshots undo warm-up even when it fails; attention warms only the unused
    /// next KV slot and does not publish a new logical length.
    fn prepare_layer(
        &mut self,
        source: &Tensor,
        metadata: &Tensor,
        resources: Rc<ProgramResources>,
    ) -> Result<PreparedLayer> {
        let device = source.device();
        let input = Var::zeros(source.shape(), source.dtype(), device)?;
        input.set(source)?;
        let snapshot = self.snapshot_decode_state()?;
        let mut program = PreparedProgram::with_resources(Rc::clone(&resources));
        let built = self.prepare_decode_program(&mut program, &input, metadata);
        let warmed = built.and_then(|output| {
            program.run()?;
            device.synchronize()?;
            Ok(output)
        });
        let restored = self.restore_decode_state(snapshot.as_ref());
        let output = warmed?;
        restored?;
        Ok(PreparedLayer {
            execution: PreparedExecution::new(program),
            input,
            output,
            key: self.decode_cache_key(),
        })
    }

    /// Drops a graph before its captured KV addresses can grow or be reinterpreted.
    /// GDN's fixed state and graph survive changes to an attention cache budget.
    pub(in crate::architectures::qwen3_5_common) fn invalidate_prepared_reservation(
        &mut self,
        capacity: usize,
        prepared: bool,
    ) {
        if self.prepared_decode.as_ref().is_some_and(|owner| {
            owner.key != self.decode_cache_key()
                || self.decode_reservation_changes(capacity, prepared)
        }) {
            self.prepared_decode = None;
        }
    }

    /// Lets the model validate attention offsets globally, including layers that
    /// will run eagerly, before an earlier GDN layer can advance its state.
    pub(in crate::architectures::qwen3_5_common) fn validate_decode_offset(
        &self,
        offset: usize,
    ) -> Result<()> {
        if let TokenMixer::Full(attention) = &self.token_mixer {
            attention.validate_decode_offset(offset)?;
        }
        Ok(())
    }

    /// Returns actual retained slots and resources for same-program replay gates.
    #[cfg(test)]
    pub(in crate::architectures::qwen3_5_common) fn prepared_layer_info(
        &self,
    ) -> Option<(&Tensor, &Var, &PreparedExecution)> {
        self.prepared_decode
            .as_ref()
            .map(|p| (&p.output, &p.input, &p.execution))
    }
}
