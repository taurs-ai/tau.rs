//! Model construction and execution for the inference engine.
//!
//! - `architectures/` defines model families and composes their layers.
//! - `components/` provides reusable tensor operations and CUDA launchers.
//! - `loader/` validates and opens model packages and selects the constructor.
//! - `options/` carries the caller's construction and execution choices.
//! - `interface/` exposes inference, state controls, and graph reporting.

mod architectures;
pub(crate) mod components;
pub mod dtype;
mod interface;
mod loader;
mod options;

#[cfg(test)]
mod test_support;

pub use architectures::qwen3::Qwen3ForCausalLM;
pub use architectures::qwen3_5_common::facade::{Qwen3_5Model, Qwen3_5MoeModel};
pub use dtype::{ModelDType, WeightDType};
pub use loader::ModelLoadError;
pub use loader::checkpoint::{fp8, safetensors};
pub use options::{
    AttentionBlockSize, CudaGraphMode, Fp8DecodeAttentionConfig, ModelLoadOptions,
};
pub use safetensors::{ModelShard, TensorInfo};
pub use tau_cuda_kernels::{
    Fp8DecodeKernel, Fp8MoeConfig, Fp8MoeKernel, Fp8PrefillKernel, GdnPrefillWarps,
    MoeDecodeConfig, MoeDecodeOptions, MoeDecodeProfile, MoeDecodeResolution,
    MoeDecodeSelection, MoePrefillConfig, MoePrefillTile,
};

pub use components::new_capture_device;
pub(crate) use interface::GraphPhase;
pub use interface::{CausalLanguageModel, CudaGraphStats, PreparedAttentionCapacity};
pub use loader::generation_config::{DEFAULT_MAX_NEW_TOKENS, GenerationConfig};
pub use loader::metadata::{ModelConfig, load_model_config};
pub use loader::{LoadedCausalModel, LoadedModel, load_model, load_model_with_options};

pub use loader::tokenizer::{load_tokenizer, validate_tokenizer};
