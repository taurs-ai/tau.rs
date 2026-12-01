//! Validates requested execution and required backends before mapping weights.

use super::metadata::validate_model_dtype;
use crate::architectures::qwen3_5_common::HybridTextConfig;
use crate::architectures::qwen3_5_moe::Qwen3_5MoeConfig;
use crate::components::{FlashInferMoeRunner, GatedDeltaNet};
use crate::{ModelConfig, ModelDType, ModelLoadError, ModelLoadOptions};
use candle::Device;

/// Checks device and dtype overrides before the loader reads model metadata.
/// The returned options include the effective FP8 attention tile for construction.
pub(super) fn validate_options(
    device: &Device,
    dtype: ModelDType,
    options: ModelLoadOptions,
) -> Result<ModelLoadOptions, ModelLoadError> {
    // Direct loader callers share the engine's FP8 QK configuration contract.
    // Apply the token tile before validating resources or opening weights; PV
    // remains independently tuned and a hidden QK override remains authoritative.
    let options = if dtype == ModelDType::FP8 {
        options.with_fp8_decode_attention(
            options
                .fp8_decode_attention()
                .with_attention_block_size(options.attention_block_size_override()),
        )
    } else {
        options
    };
    if options.gdn_prefill_warps_override().is_some()
        && (!matches!(dtype, ModelDType::BF16 | ModelDType::FP8)
            || !device.is_cuda()
            || !options.optimize_kernel())
    {
        return Err(ModelLoadError::InvalidConfig(
            "GDN prefill warp override requires optimized CUDA BF16/FP8 execution"
                .to_owned(),
        ));
    }
    if options.fp8_moe_config_override().is_some()
        && (dtype != ModelDType::FP8 || !device.is_cuda() || !options.optimize_kernel())
    {
        return Err(ModelLoadError::InvalidConfig(
            "grouped FP8 MoE override requires optimized CUDA/FP8".to_owned(),
        ));
    }
    if options
        .fp8_decode_kernel_override()
        .is_some_and(|kernel| kernel != crate::Fp8DecodeKernel::Baseline)
        && (dtype != ModelDType::FP8 || !device.is_cuda() || !options.optimize_kernel())
    {
        return Err(ModelLoadError::InvalidConfig(
            "FP8 decode override requires optimized CUDA/FP8 execution".to_owned(),
        ));
    }
    if options
        .fp8_prefill_kernel_override()
        .is_some_and(|kernel| kernel != crate::Fp8PrefillKernel::Baseline)
        && (dtype != ModelDType::FP8 || !device.is_cuda() || !options.optimize_kernel())
    {
        return Err(ModelLoadError::InvalidConfig(
            "tiled FP8 prefill requires optimized CUDA/FP8 execution".to_owned(),
        ));
    }
    if options.fp8_decode_attention().is_explicit() {
        if dtype != ModelDType::FP8 || !device.is_cuda() || !options.optimize_kernel() {
            return Err(ModelLoadError::InvalidConfig(
                "FP8 attention tile override requires optimized CUDA/FP8".to_owned(),
            ));
        }
        if device
            .as_cuda_device()
            .map_err(|e| ModelLoadError::Candle(e.to_string()))?
            .is_event_tracking()
        {
            return Err(ModelLoadError::InvalidConfig(
                "FP8 attention tile override requires a private CUDA device".to_owned(),
            ));
        }
    }
    Ok(options)
}

/// Checks metadata-level compatibility before the loader opens any shards.
/// Family constructors supply the parsed geometry for checks selected here.
pub(super) fn validate_model(
    config: &ModelConfig,
    device: &Device,
    dtype: ModelDType,
    options: ModelLoadOptions,
) -> Result<BackendChecks, ModelLoadError> {
    let has_gdn_prefill = config.has_gdn_prefill();
    let bf16_cuda_gdn =
        has_gdn_prefill && dtype == ModelDType::BF16 && device.is_cuda();
    if options.native_gdn_prefill() && !bf16_cuda_gdn {
        return Err(ModelLoadError::InvalidConfig(
            "--native-gdn-prefill requires a BF16 CUDA GDN model".to_owned(),
        ));
    }
    if bf16_cuda_gdn {
        options.bf16_cuda_gdn_prefill_limit()?;
        if std::env::var_os("TAU_FLASHINFER_GDN_SHORT_TAIL").is_some() {
            return Err(ModelLoadError::InvalidConfig(
                "TAU_FLASHINFER_GDN_SHORT_TAIL was replaced by variable-length FlashInfer; select --native-gdn-prefill for the native control".to_owned(),
            ));
        }
        if !options.native_gdn_prefill() {
            if !options.optimize_kernel() {
                return Err(ModelLoadError::InvalidConfig(
                    "variable-length FlashInfer GDN requires optimized kernels; select --native-gdn-prefill and a chunk size up to 256 for the reference".to_owned(),
                ));
            }
            if options.gdn_prefill_warps_override().is_some() {
                return Err(ModelLoadError::InvalidConfig(
                    "--gdn-prefill-warps requires --native-gdn-prefill for BF16 CUDA GDN".to_owned(),
                ));
            }
        }
    }
    if options.gdn_prefill_warps_override().is_some() && !has_gdn_prefill {
        return Err(ModelLoadError::InvalidConfig(
            "GDN prefill warp override requires a supported hybrid GDN family"
                .to_owned(),
        ));
    }
    if options.fp8_moe_config_override().is_some()
        && !matches!(
            config.model_type.as_str(),
            "qwen3_5_moe" | "qwen3_5_moe_text"
        )
    {
        return Err(ModelLoadError::InvalidConfig(
            "grouped FP8 MoE override requires a supported MoE family".to_owned(),
        ));
    }
    let optimized_cuda_bf16_moe = device.is_cuda()
        && dtype == ModelDType::BF16
        && options.optimize_kernel()
        && matches!(
            config.model_type.as_str(),
            "qwen3_5_moe" | "qwen3_5_moe_text"
        );
    if (options.native_moe_prefill() || options.native_moe_decode())
        && !optimized_cuda_bf16_moe
    {
        let flag = if options.native_moe_prefill() {
            "--native-moe-prefill"
        } else {
            "--native-moe-decode"
        };
        return Err(ModelLoadError::InvalidConfig(format!(
            "{flag} requires optimized Qwen MoE CUDA/BF16"
        )));
    }
    if (options.moe_prefill_config().is_some()
        || options.moe_decode_options().is_some())
        && !optimized_cuda_bf16_moe
    {
        return Err(ModelLoadError::InvalidConfig(
            "explicit MoE configuration requires CUDA/BF16 Qwen3.5/3.6 MoE \
             and optimized kernels"
                .to_owned(),
        ));
    }
    if options.moe_decode_options().is_some() && !options.native_moe_decode() {
        return Err(ModelLoadError::InvalidConfig(
            "MoE decode tuning options require --native-moe-decode".to_owned(),
        ));
    }
    validate_model_dtype(config, dtype)?;
    if dtype == ModelDType::FP8 {
        if !device.is_cuda() {
            return Err(ModelLoadError::UnsupportedDTypeOnDevice {
                requested: dtype,
                device: "cpu".to_owned(),
            });
        }
        if !matches!(config.torch_dtype.as_deref(), Some("bfloat16" | "bf16")) {
            return Err(ModelLoadError::InvalidConfig(
                "native FP8 execution requires BF16 base precision".to_owned(),
            ));
        }
        use candle::cuda_backend::cudarc::driver::sys::CUdevice_attribute::*;
        let cuda = device
            .as_cuda_device()
            .map_err(|e| ModelLoadError::Candle(e.to_string()))?;
        let major = cuda
            .cuda_stream()
            .context()
            .attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(|e| ModelLoadError::Candle(e.to_string()))?;
        if major < 9 {
            return Err(ModelLoadError::InvalidConfig(
                "native FP8 execution requires NVIDIA SM90 or later".to_owned(),
            ));
        }
    }
    Ok(BackendChecks {
        flashinfer_gdn: bf16_cuda_gdn && !options.native_gdn_prefill(),
        flashinfer_moe: optimized_cuda_bf16_moe
            && (!options.native_moe_prefill() || !options.native_moe_decode()),
    })
}

/// Records the backend checks required by metadata and caller options. The
/// loader supplies family-specific dimensions after parsing the model config
/// and before opening checkpoint shards. These checks retain no model state.
pub(super) struct BackendChecks {
    flashinfer_gdn: bool,
    flashinfer_moe: bool,
}

impl BackendChecks {
    /// Verifies the selected GDN image and maximum span for the parsed geometry.
    pub(super) fn verify_gdn(
        &self,
        device: &Device,
        hybrid_text_config: &HybridTextConfig,
        options: ModelLoadOptions,
    ) -> Result<(), ModelLoadError> {
        if !self.flashinfer_gdn {
            return Ok(());
        }
        let backend = GatedDeltaNet::load_flashinfer_prefill(
            device,
            &hybrid_text_config.gated_delta_net_config(),
        )
        .map_err(|e| ModelLoadError::InvalidConfig(e.to_string()))?;
        backend
            .for_span(
                options
                    .prefill_chunk_size()
                    .unwrap_or(tau_cuda_kernels::FlashInferGdn::MAX_TOKENS),
            )
            .map_err(|e| ModelLoadError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    /// Verifies the selected MoE geometry and bundle for prefill and decode.
    pub(super) fn verify_moe(
        &self,
        device: &Device,
        model: &Qwen3_5MoeConfig,
        options: ModelLoadOptions,
    ) -> Result<(), ModelLoadError> {
        if !self.flashinfer_moe {
            return Ok(());
        }
        if !options.native_moe_prefill() && options.moe_prefill_config().is_some() {
            return Err(ModelLoadError::InvalidConfig(
                "--moe-prefill-config requires --native-moe-prefill".to_owned(),
            ));
        }
        FlashInferMoeRunner::validate_geometry(
            model.num_experts,
            model.num_experts_per_tok,
            model.hybrid.hidden_size,
            model.moe_intermediate_size,
        )
        .map_err(|e| ModelLoadError::InvalidConfig(e.to_string()))?;
        FlashInferMoeRunner::preflight(
            device,
            options.moe_prefill_graph(),
            !options.native_moe_decode(),
        )
        .map_err(|e| ModelLoadError::InvalidConfig(e.to_string()))?;
        Ok(())
    }
}
