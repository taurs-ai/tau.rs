//! CUDA graph coverage requested by the caller.

/// CUDA graph policy, independent of device, dtype and optimized-kernel selection.
/// Each enabled mode requires its configured prefill and decode graph regions.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaGraphMode {
    /// Disable capture and replay. Eligible prepared operators run directly.
    #[default]
    None,
    /// Requires the supported within-layer graph regions for every layer.
    Layer,
    /// Requires complete prepared decode and the model's full prefill graph schedule.
    Full,
}

impl CudaGraphMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Layer => "layer",
            Self::Full => "full",
        }
    }

    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::None)
    }
}

impl std::fmt::Display for CudaGraphMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for CudaGraphMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "none" => Ok(Self::None),
            "layer" => Ok(Self::Layer),
            "full" => Ok(Self::Full),
            "true" | "false" => Err(format!(
                "invalid --cuda-graph value {value:?}; expected none, layer, or full; \
                 replace false with none and true with layer"
            )),
            _ => Err(format!(
                "invalid --cuda-graph value {value:?}; expected none, layer, or full"
            )),
        }
    }
}
