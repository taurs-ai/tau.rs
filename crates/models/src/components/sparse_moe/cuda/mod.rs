//! CUDA launchers for sparse MoE routing, routed experts and shared-expert gating.
//! The sparse MoE component chooses BF16 native, FlashInfer or FP8 execution.
//! Launcher owners bind weights and workspace before the prepared executor
//! records their prefill or decode operations.

mod flashinfer_moe;
mod fp8_moe;
mod fused_moe;
mod routing;
mod shared_expert;

pub(crate) use flashinfer_moe::FlashInferMoeRunner;
pub(super) use fp8_moe::Fp8MoeRunner;
pub(super) use fused_moe::{FusedMoeRunner, MoePrefillRunner};
pub(super) use routing::moe_routes_fp32;
pub(super) use shared_expert::moe_shared_combine;
