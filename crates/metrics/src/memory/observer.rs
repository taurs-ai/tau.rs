//! External lifecycle sampling through the same NVML owner as request metrics.

use super::nvml::Nvml;
use serde::Serialize;

/// Read-only observer for validation tools sampling before a model process starts.
/// It creates no CUDA context and reports each resident PID independently. Callers
/// assign samples to synchronized lifecycle phases and own process cleanup.
pub struct ProcessVramObserver {
    nvml: Nvml,
}

/// One NVML process-residency observation, not an allocator high-water mark.
#[derive(Debug, Clone, Serialize)]
pub struct ProcessVramSample {
    pub pid: u32,
    pub resident_bytes: u64,
}

impl ProcessVramObserver {
    /// Opens the UUID selected by the validation run, avoiding CUDA/NVML ordinal
    /// ambiguity. The NVML library remains owned until this observer is dropped.
    pub fn open(device_uuid: &str) -> Result<Self, String> {
        Ok(Self {
            nvml: Nvml::open(device_uuid)?,
        })
    }

    /// Reads every CUDA process on the selected device. An empty list means no
    /// resident compute process; driver/query failures remain explicit errors.
    pub fn sample(&mut self) -> Result<Vec<ProcessVramSample>, String> {
        self.nvml.process_samples().map(|samples| {
            samples
                .into_iter()
                .map(|(pid, resident_bytes)| ProcessVramSample {
                    pid,
                    resident_bytes,
                })
                .collect()
        })
    }
}
