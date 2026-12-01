//! Model package loading and architecture dispatch.
//!
//! The loader reads package metadata, checks the requested execution options,
//! and selects a constructor from the declared architecture and model type.
//! It opens and validates checkpoint storage, tokenizer, and generation settings
//! before passing the weights to the family constructor.

pub(crate) mod checkpoint;
mod error;
pub(crate) mod generation_config;
pub(crate) mod metadata;
mod preflight;
pub(crate) mod tokenizer;

use crate::ModelLoadOptions;
use crate::architectures::qwen3::{
    Qwen3ForCausalLM, load_qwen3_config, load_qwen3_model, validate_qwen3_device_dtype,
    validate_qwen3_dtype,
};
use crate::architectures::qwen3_5::{
    load_qwen3_5_config, load_qwen3_5_model, validate_qwen3_5_device_dtype,
    validate_qwen3_5_dtype,
};
use crate::architectures::qwen3_5_moe::{
    load_qwen3_5_moe_config, load_qwen3_5_moe_model, validate_qwen3_5_moe_device_dtype,
    validate_qwen3_5_moe_dtype,
};
use crate::dtype::ModelDType;
use candle::Device;
use checkpoint::ModelCheckpoint;
pub use error::ModelLoadError;
use generation_config::{GenerationConfig, load_generation_config};
use metadata::{ModelConfig, validate_model_components};
use std::path::Path;
use tokenizer::{load_tokenizer, validate_tokenizer};
use tokenizers::Tokenizer;

/// Fully loaded runtime inputs for a supported model family.
///
/// Each variant contains the initialized family-specific model plus the data needed
/// to run text generation. Keeping the family tag at this boundary lets the public
/// engine factory construct the matching chat engine without detecting the model a
/// second time.
pub enum LoadedModel {
    Qwen3(LoadedCausalModel<Qwen3ForCausalLM>),
    Qwen3_5(LoadedCausalModel<crate::Qwen3_5Model>),
    Qwen3_5Moe(LoadedCausalModel<crate::Qwen3_5MoeModel>),
    // Llama(LoadedLlamaModel),
    // Gemma(LoadedGemmaModel),
}

/// Inference-time state shared with a causal engine after model construction.
///
/// The initialized model remains family-specific while tokenizer, generation,
/// context, and dtype state have the same runtime contract for every current
/// causal model. Construction-only config and shard maps are deliberately absent.
/// Engine options stay at engine construction and do not travel through this bundle.
pub struct LoadedCausalModel<M> {
    pub model: M,
    pub tokenizer: Tokenizer,
    pub generation_config: GenerationConfig,
    pub context_window: usize,
    pub dtype: ModelDType,
}

/// Model-directory inputs shared by every current causal-language-model family.
///
/// The tokenizer and generation config move into the family-specific runtime
/// bundle. The shared checkpoint keeps validated maps and lookup ownership until
/// the model has allocated its own weights; it is then dropped on every dtype.
struct SharedModelComponents {
    tokenizer: Tokenizer,
    generation_config: GenerationConfig,
    checkpoint: ModelCheckpoint,
}

impl SharedModelComponents {
    /// Finishes a family-specific model load with the shared runtime inputs.
    fn into_loaded<M>(
        self,
        model: M,
        context_window: usize,
        dtype: ModelDType,
    ) -> LoadedCausalModel<M> {
        LoadedCausalModel {
            model,
            tokenizer: self.tokenizer,
            generation_config: self.generation_config,
            context_window,
            dtype,
        }
    }
}

/// Opens and validates the shared storage before reading runtime companions.
/// Every dtype uses the same retained maps, common structural checks and family
/// contract callback. Precision-specific payload validation belongs to checkpoint
/// opening; tokenizer/generation consistency follows before device allocation.
fn load_shared_model_components(
    root: &Path,
    config: ModelConfig,
    validate_family: impl FnOnce(&ModelCheckpoint) -> Result<(), ModelLoadError>,
) -> Result<SharedModelComponents, ModelLoadError> {
    let checkpoint = ModelCheckpoint::from_config(root, config)?;
    validate_family(&checkpoint)?;
    let generation_config = load_generation_config(root)?;
    let tokenizer = load_tokenizer(root)?;
    let tokenizer_vocab_size = validate_tokenizer(&tokenizer)?;
    validate_model_components(checkpoint.config(), tokenizer_vocab_size)?;

    Ok(SharedModelComponents {
        tokenizer,
        generation_config,
        checkpoint,
    })
}

/// Loads a supported model directory into a typed runtime bundle.
///
/// The model root must contain a valid `config.json`, tokenizer, and at least
/// one safetensors shard. Generation settings come from `generation_config.json`
/// when present, otherwise from `config.json`. The function first reads generic
/// metadata, validates opened storage and the family contract, then allocates
/// model weights on the caller-selected device through those same maps. Source
/// maps are released after construction, before returning the runtime bundle.
pub fn load_model(
    root: &Path,
    device: &Device,
    dtype: ModelDType,
) -> Result<LoadedModel, ModelLoadError> {
    load_model_with_options(root, device, dtype, ModelLoadOptions::default())
}

/// Constructs an executable model through one storage flow for F32/BF16/FP8.
/// Capability checks precede opening. Common structure and precision payloads,
/// then architecture headers and runtime companions, precede tensor allocation.
/// Family constructors borrow the validated maps; those maps are released only
/// after the model owns its weights. Precision changes validation/allocation
/// policy within this flow, not the checkpoint-opening sequence.
pub fn load_model_with_options(
    root: &Path,
    device: &Device,
    dtype: ModelDType,
    options: ModelLoadOptions,
) -> Result<LoadedModel, ModelLoadError> {
    let options = preflight::validate_options(device, dtype, options)?;
    let config = ModelCheckpoint::read_config(root)?;
    let backend_checks = preflight::validate_model(&config, device, dtype, options)?;
    match (config.architecture.as_str(), config.model_type.as_str()) {
        ("Qwen3ForCausalLM", "qwen3") => {
            // Qwen3 has a distinct construction config: notably explicit head
            // dimensions and per-head Q/K normalization used by Candle's dense
            // Qwen3 implementation.
            let qwen_config =
                load_qwen3_config(root, &config.architecture, &config.model_type)?;
            validate_qwen3_dtype(&qwen_config, dtype)?;
            validate_qwen3_device_dtype(device, dtype)?;
            // This constructor declares parameter shapes through the builder;
            // its backend checks each shape before allocating that parameter.
            let components = load_shared_model_components(root, config, |_| Ok(()))?;
            let model = load_qwen3_model(
                &qwen_config.model,
                components
                    .checkpoint
                    .var_builder(dtype.candle_dtype(), device),
            )?;
            let context_window = qwen_config.model.max_position_embeddings;

            Ok(LoadedModel::Qwen3(components.into_loaded(
                model,
                context_window,
                dtype,
            )))
        }
        ("Qwen3_5ForConditionalGeneration", "qwen3_5") => {
            // Keep this branch explicit so near-matching Qwen3.5 MoE layouts
            // cannot enter the dense constructor.
            let qwen_config =
                load_qwen3_5_config(root, &config.architecture, &config.model_type)?;
            validate_qwen3_5_dtype(&qwen_config, dtype)?;
            validate_qwen3_5_device_dtype(device, dtype)?;
            backend_checks.verify_gdn(
                device,
                qwen_config.hybrid_text_config(),
                options,
            )?;
            let components = load_shared_model_components(root, config, |opened| {
                crate::architectures::qwen3_5::validate_weight_contract(
                    &qwen_config,
                    opened.shards(),
                    opened.config().quantization.as_ref(),
                )
            })?;
            let model = load_qwen3_5_model(
                &qwen_config,
                components
                    .checkpoint
                    .var_builder(dtype.candle_dtype(), device),
                dtype,
                options,
            )?;
            let context_window = qwen_config.context_window();

            Ok(LoadedModel::Qwen3_5(components.into_loaded(
                crate::Qwen3_5Model::from_inner(model),
                context_window,
                dtype,
            )))
        }
        ("Qwen3_5MoeForCausalLM", "qwen3_5_moe_text")
        | ("Qwen3_5MoeForConditionalGeneration", "qwen3_5_moe") => {
            let qwen_config = load_qwen3_5_moe_config(
                root,
                &config.architecture,
                &config.model_type,
            )?;
            validate_qwen3_5_moe_dtype(&qwen_config, dtype)?;
            validate_qwen3_5_moe_device_dtype(device, dtype)?;
            backend_checks.verify_moe(device, &qwen_config.model, options)?;
            backend_checks.verify_gdn(device, &qwen_config.model.hybrid, options)?;
            let components = load_shared_model_components(root, config, |opened| {
                crate::architectures::qwen3_5_moe::validate_weight_contract(
                    &qwen_config,
                    opened.shards(),
                    opened.config().quantization.as_ref(),
                )
            })?;
            let model = load_qwen3_5_moe_model(
                &qwen_config,
                components
                    .checkpoint
                    .var_builder(dtype.candle_dtype(), device),
                dtype,
                options,
            )?;
            let context_window = qwen_config.model.hybrid.max_position_embeddings;

            Ok(LoadedModel::Qwen3_5Moe(components.into_loaded(
                crate::Qwen3_5MoeModel::from_inner(model),
                context_window,
                dtype,
            )))
        }
        (architecture, model_type) => Err(ModelLoadError::InvalidConfig(format!(
            "unsupported model architecture/type: {architecture}/{model_type}"
        ))),
    }
}

#[cfg(test)]
mod tests;
