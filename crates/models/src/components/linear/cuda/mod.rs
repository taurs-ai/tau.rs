//! CUDA projection bridges used by linear layers in prefill and decode.
//! BF16 and native FP8 use the caller's precision policy and retained output slots.

mod bf16;
pub(super) mod fp8;

pub(in crate::components) use bf16::{enqueue_prepared_linear, linear_bf16_fp32};
