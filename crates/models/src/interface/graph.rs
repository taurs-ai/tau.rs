//! Shared graph phases and capture/replay reporting for model execution.

use crate::CudaGraphMode;
use tau_metrics::{GraphActivity, GraphPolicy};

/// Prefill and decode retain separate graphs, even when their shapes coincide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GraphPhase {
    Prefill,
    Decode,
}

/// Capture/replay observations owned by model/component graphs. Tracing opts in
/// before inference and generation uses merge/since to record step deltas;
/// disabled graph owners skip maintenance and return zero observations.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct CudaGraphStats {
    pub forward_graph_captures: usize,
    pub forward_graph_replays: usize,
    pub gdn_layer_graph_captures: usize,
    pub gdn_layer_graph_replays: usize,
    /// Complete attention decoder layers, including their feed-forward block.
    /// Kept separate from legacy attention graphs that capture only an MLP.
    pub attention_layer_graph_captures: usize,
    pub attention_layer_graph_replays: usize,
    pub mlp_graph_captures: usize,
    pub mlp_graph_replays: usize,
}

impl CudaGraphStats {
    pub fn merge(self, other: Self) -> Self {
        Self {
            forward_graph_captures: self.forward_graph_captures
                + other.forward_graph_captures,
            forward_graph_replays: self.forward_graph_replays
                + other.forward_graph_replays,
            gdn_layer_graph_captures: self.gdn_layer_graph_captures
                + other.gdn_layer_graph_captures,
            gdn_layer_graph_replays: self.gdn_layer_graph_replays
                + other.gdn_layer_graph_replays,
            attention_layer_graph_captures: self.attention_layer_graph_captures
                + other.attention_layer_graph_captures,
            attention_layer_graph_replays: self.attention_layer_graph_replays
                + other.attention_layer_graph_replays,
            mlp_graph_captures: self.mlp_graph_captures + other.mlp_graph_captures,
            mlp_graph_replays: self.mlp_graph_replays + other.mlp_graph_replays,
        }
    }

    pub fn since(self, before: Self) -> Self {
        Self {
            forward_graph_captures: self.forward_graph_captures
                - before.forward_graph_captures,
            forward_graph_replays: self.forward_graph_replays
                - before.forward_graph_replays,
            gdn_layer_graph_captures: self.gdn_layer_graph_captures
                - before.gdn_layer_graph_captures,
            gdn_layer_graph_replays: self.gdn_layer_graph_replays
                - before.gdn_layer_graph_replays,
            attention_layer_graph_captures: self.attention_layer_graph_captures
                - before.attention_layer_graph_captures,
            attention_layer_graph_replays: self.attention_layer_graph_replays
                - before.attention_layer_graph_replays,
            mlp_graph_captures: self.mlp_graph_captures - before.mlp_graph_captures,
            mlp_graph_replays: self.mlp_graph_replays - before.mlp_graph_replays,
        }
    }

    /// Checks observed graph scope for tracing and explicit validation tools.
    /// Model dispatch enforces execution policy independently of these counters.
    pub fn validate_mode(self, mode: CudaGraphMode) -> candle::Result<()> {
        if mode == CudaGraphMode::None && self != Self::default() {
            candle::bail!("CUDA graph activity observed with --cuda-graph none")
        }
        if mode == CudaGraphMode::Layer
            && (self.forward_graph_captures != 0 || self.forward_graph_replays != 0)
        {
            candle::bail!("cross-layer CUDA graph observed with --cuda-graph layer")
        }
        Ok(())
    }
}

impl From<CudaGraphMode> for GraphPolicy {
    /// Converts the requested execution setting into an observation label only.
    fn from(mode: CudaGraphMode) -> Self {
        match mode {
            CudaGraphMode::None => Self::None,
            CudaGraphMode::Layer => Self::Layer,
            CudaGraphMode::Full => Self::Full,
        }
    }
}

impl From<CudaGraphStats> for GraphActivity {
    /// Copies the counters; execution still owns validation and cache state.
    fn from(stats: CudaGraphStats) -> Self {
        Self {
            forward_graph_captures: stats.forward_graph_captures,
            forward_graph_replays: stats.forward_graph_replays,
            gdn_layer_graph_captures: stats.gdn_layer_graph_captures,
            gdn_layer_graph_replays: stats.gdn_layer_graph_replays,
            attention_layer_graph_captures: stats.attention_layer_graph_captures,
            attention_layer_graph_replays: stats.attention_layer_graph_replays,
            mlp_graph_captures: stats.mlp_graph_captures,
            mlp_graph_replays: stats.mlp_graph_replays,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_policy_enforces_boundaries_without_requiring_coverage() {
        for mode in [
            CudaGraphMode::None,
            CudaGraphMode::Layer,
            CudaGraphMode::Full,
        ] {
            assert_eq!(mode.as_str().parse::<CudaGraphMode>().unwrap(), mode);
            assert_eq!(serde_json::to_value(mode).unwrap(), mode.as_str());
            CudaGraphStats::default().validate_mode(mode).unwrap();
        }
        for activity in [
            CudaGraphStats {
                attention_layer_graph_replays: 1,
                ..Default::default()
            },
            CudaGraphStats {
                gdn_layer_graph_captures: 1,
                ..Default::default()
            },
            CudaGraphStats {
                mlp_graph_replays: 1,
                ..Default::default()
            },
            CudaGraphStats {
                forward_graph_captures: 1,
                ..Default::default()
            },
            CudaGraphStats {
                forward_graph_replays: 1,
                ..Default::default()
            },
        ] {
            assert!(activity.validate_mode(CudaGraphMode::None).is_err());
            assert_eq!(
                activity.validate_mode(CudaGraphMode::Layer).is_err(),
                activity.forward_graph_captures + activity.forward_graph_replays > 0
            );
            activity.validate_mode(CudaGraphMode::Full).unwrap();
            let total = activity.merge(activity);
            assert_eq!(total.since(activity), activity);
        }
        let layer = CudaGraphStats {
            mlp_graph_replays: 1,
            ..Default::default()
        };
        let full = CudaGraphStats {
            forward_graph_replays: 1,
            ..Default::default()
        };
        assert_eq!(
            tau_metrics::GraphActivity::from(CudaGraphStats::default()).scope(),
            "none"
        );
        assert_eq!(tau_metrics::GraphActivity::from(layer).scope(), "layer");
        assert_eq!(tau_metrics::GraphActivity::from(full).scope(), "full");
        assert_eq!(
            tau_metrics::GraphActivity::from(layer.merge(full)).scope(),
            "mixed"
        );
    }
}
