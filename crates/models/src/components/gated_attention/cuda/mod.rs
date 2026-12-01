//! Eager and prepared CUDA operations for gated attention.

mod cached_qk;
mod decode;
pub(super) mod decode_storage;
mod prefill;
mod prefill_layout;
pub(super) mod prefill_pv;
mod sigmoid;

pub(super) use cached_qk::cached_qk;
pub(in crate::components) use prefill::prefill_attention_probabilities;
pub(in crate::components) use prefill_layout::linearize_prefill_pages;
pub(in crate::components) use sigmoid::sigmoid_mul_fp32;
