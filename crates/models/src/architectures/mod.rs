//! Model-family entry points and their architecture-specific implementations.
//!
//! Each family interprets its checkpoint config and tensor layout, assembles
//! reusable components, and implements the causal-model execution interface.

pub(crate) mod qwen3;
pub(crate) mod qwen3_5;
pub(crate) mod qwen3_5_common;
pub(crate) mod qwen3_5_moe;
