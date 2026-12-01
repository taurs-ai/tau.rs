//! Dense Qwen3.5 model loading and reference execution.
//!
//! The supported checkpoint is the `Qwen3_5ForConditionalGeneration` wrapper
//! used by Qwen3.8 dense models. tau.rs constructs only its nested text decoder
//! and wrapper-level LM head; vision and MTP tensors remain memory-mapped and lazy.
//! The hybrid text backbone is shared with MoE; this façade retains the dense MLP,
//! checkpoint wrapper layout, and architecture-specific loading boundary.

mod config;
mod tensors;

pub(crate) use self::config::{
    load_qwen3_5_config, validate_qwen3_5_device_dtype, validate_qwen3_5_dtype,
};
pub(crate) use self::tensors::validate_weight_contract;

use self::config::{LoadedQwen3_5Config, Qwen3_5Config};
use crate::architectures::qwen3_5_common::HybridCausalLm;
use crate::components::Mlp;
use crate::dtype::ModelDType;
use crate::{ModelLoadError, ModelLoadOptions};
use candle::Result as CandleResult;
use candle_nn::VarBuilder;

/// Shared text model specialized with dense gated MLP feed-forwards.
pub(crate) type Qwen3_5Model = HybridCausalLm<Mlp>;

/// Builds the text-generation portion of the conditional-generation checkpoint.
fn build_qwen3_5_model(
    cfg: &Qwen3_5Config,
    vb: VarBuilder,
    options: ModelLoadOptions,
) -> CandleResult<Qwen3_5Model> {
    let hybrid_text_config = &cfg.hybrid_text_config;
    let prefill_swiglu = Mlp::prefill_swiglu_preference(vb.device());
    HybridCausalLm::new(
        hybrid_text_config,
        "dense Qwen3.5",
        options,
        vb.pp("model").pp("language_model"),
        vb.pp("lm_head"),
        |_, mlp_vb| {
            Mlp::new(
                hybrid_text_config.hidden_size,
                cfg.intermediate_size,
                hybrid_text_config.hidden_act,
                options,
                mlp_vb,
            )
            .map(|mlp| mlp.with_vectorized_bf16_prefill(prefill_swiglu))
        },
    )
    .map(|model| model.with_shared_bf16_prefill(cfg.intermediate_size))
}

/// Constructs dense text layers from the shared loader's validated tensor source.
/// The builder owns device/dtype selection and borrows opened maps. FP8 chooses
/// its established numerical policy here; ordinary F32/BF16 behavior is preserved.
/// All weights are allocated through the supplied builder without reopening files.
pub(crate) fn load_qwen3_5_model(
    config: &LoadedQwen3_5Config,
    var_builder: VarBuilder,
    dtype: ModelDType,
    options: ModelLoadOptions,
) -> Result<Qwen3_5Model, ModelLoadError> {
    let options = if dtype == ModelDType::FP8 {
        options
            .with_reference_precision()
            .with_dense_block_prefill()
    } else {
        options
    };
    let shape = &config.model.hybrid_text_config;
    // Resolve the model-wide policy before prefill scratch and graphs are prepared.
    let fused_attention = options.fused_bf16_prefill_attention()
        && dtype == ModelDType::BF16
        && options.optimize_kernel()
        && var_builder.device().is_cuda()
        && shape.head_dim == 256
        && shape.num_key_value_heads == 4
        && matches!(shape.num_attention_heads, 16 | 24)
        && std::env::var_os("TAU_PREFILL_PV").is_none();
    let options = options
        .with_model_dtype(dtype)
        .with_fused_bf16_prefill_attention(fused_attention);

    build_qwen3_5_model(&config.model, var_builder, options)
        .map_err(|source| ModelLoadError::Candle(source.to_string()))
}

#[cfg(test)]
mod tests;
