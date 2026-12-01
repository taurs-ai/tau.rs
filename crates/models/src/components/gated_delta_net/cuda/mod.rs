//! CUDA launchers for Gated DeltaNet prefill and single-token decode.
//! The component binds convolution and recurrent state for each call. Prefill
//! registers operations against those views, and the decode runner retains its
//! workspace across tokens. Prepared execution owns stream and tensor lifetimes.

mod decode;
mod fp8_norm;
pub(in crate::components) use fp8_norm::{GDN_WIDTH, PrefillGdnQuantization};
mod norm;
#[cfg(test)]
mod norm_tests;
pub(in crate::components) use norm::{prefill_norm_cuda, supports_prefill_norm};
mod prefill;
mod preparation;
mod prepared_prefill;
pub(in crate::components) use prepared_prefill::BlockDecay;
#[cfg(test)]
mod preparation_tests;
mod recurrence;
pub(in crate::components) use preparation::{
    legacy_fused_prefill_cuda, mixed_prefill_cuda, supports_mixed_prefill,
};
pub(in crate::components) use recurrence::{
    prefill_recurrence_cuda, supports_prefill_recurrence,
};

pub(in crate::components) use decode::GatedDeltaNetRunner;
pub(in crate::components) use prefill::{
    prefill_convolution_cuda, reference_convolution_cuda, supports_prefill_convolution,
    supports_reference_convolution,
};

/// Converts a cudarc driver error into Candle's CUDA error representation.
/// Keeps the underlying diagnostic text so allocation/copy/launch failures can
/// propagate through ordinary Candle `Result` values to the model caller.
fn cuda_driver_error(error: impl std::fmt::Display) -> candle::Error {
    candle::Error::Cuda(Box::<dyn std::error::Error + Send + Sync>::from(
        error.to_string(),
    ))
}
