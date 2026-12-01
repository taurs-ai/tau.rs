//! Runtime floating-point dtypes supported by model-backed inference.

use candle::DType;
use std::fmt;

/// Element storage used by checkpoint weight readers before model construction.
///
/// FP8 describes serialized E4M3FN bytes, independently of activation or compute
/// precision. Recognizing this storage does not enable FP8 model execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightDType {
    F32,
    BF16,
    Fp8E4M3,
}

impl WeightDType {
    /// Recognizes the exact supported safetensors weight encodings.
    pub fn from_safetensors_name(name: &str) -> Option<Self> {
        match name {
            "F32" => Some(Self::F32),
            "BF16" => Some(Self::BF16),
            "F8_E4M3" => Some(Self::Fp8E4M3),
            _ => None,
        }
    }

    /// Supplies the exact header spelling for checkpoint inventories and
    /// diagnostics, keeping E4M3FN distinct from other eight-bit encodings.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::BF16 => "BF16",
            Self::Fp8E4M3 => "F8_E4M3",
        }
    }

    /// Counts raw weight bytes when estimating storage before allocation;
    /// scale tensors, packing and runtime workspaces are accounted separately.
    pub const fn byte_width(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::BF16 => 2,
            Self::Fp8E4M3 => 1,
        }
    }
}

/// Requested model precision, separate from activation and parameter storage.
///
/// Model components may retain precision-sensitive parameters and state in FP32
/// during BF16 execution. Checkpoint storage dtypes are validated separately.
///
/// FP8 retains native E4M3 weights, dynamically quantizes projection inputs and
/// restores BF16 layer outputs. Sensitive state/math remains FP32. Native eager
/// projections and graph replay have separate capability/acceptance contracts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelDType {
    /// 32-bit floating point, used for correctness references and compatibility.
    F32,
    /// Brain floating point, used by supported modern model artifacts.
    BF16,
    /// Native blockwise E4M3 execution with BF16 activations on supported CUDA
    /// devices. Graph execution has separate capability requirements.
    FP8,
}

impl ModelDType {
    /// Returns the stable command-line and diagnostic spelling of the dtype.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::BF16 => "bf16",
            Self::FP8 => "fp8",
        }
    }

    /// Selects activation precision for existing runtime inputs. FP8 weight
    /// allocation uses each tensor's storage dtype, never this activation mapping.
    pub(crate) const fn candle_dtype(self) -> DType {
        match self {
            Self::F32 => DType::F32,
            Self::BF16 | Self::FP8 => DType::BF16,
        }
    }
}

impl fmt::Display for ModelDType {
    /// Formats the dtype using its stable command-line spelling.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Derives tau.rs's supported runtime dtypes from Hugging Face metadata.
///
/// FP32 remains available as the correctness and compatibility path. BF16 is
/// enabled only when the resolved `torch_dtype` or `dtype` metadata declares BF16.
/// This does not require uniform BF16 storage: family-specific tensor contracts
/// determine which weights may be stored in FP32. Unknown or currently unsupported
/// declarations, such as FP16, retain only F32 in this generic metadata helper.
pub(crate) fn supported_dtypes_from_torch_dtype(
    torch_dtype: Option<&str>,
) -> Vec<ModelDType> {
    let mut supported = vec![ModelDType::F32];
    if matches!(torch_dtype, Some("bfloat16" | "bf16")) {
        supported.push(ModelDType::BF16);
    }
    supported
}

/// Resolves execution policy once for generic metadata and family construction.
/// Quantized checkpoints require native FP8 projections; their unquantized base
/// parameters still follow the declared checkpoint dtype and family contracts.
pub(crate) fn supported_dtypes_from_checkpoint(
    torch_dtype: Option<&str>,
    quantization: Option<&crate::fp8::Fp8Config>,
) -> Vec<ModelDType> {
    if quantization.is_some() {
        vec![ModelDType::FP8]
    } else {
        supported_dtypes_from_torch_dtype(torch_dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies that BF16 checkpoints retain both supported execution dtypes.
    #[test]
    fn bf16_model_artifacts_support_f32_and_bf16() {
        assert_eq!(
            supported_dtypes_from_torch_dtype(Some("bfloat16")),
            vec![ModelDType::F32, ModelDType::BF16]
        );
    }

    /// Verifies that absent or unsupported declarations fall back to F32 support.
    #[test]
    fn missing_or_unsupported_declarations_retain_f32() {
        assert_eq!(
            supported_dtypes_from_torch_dtype(None),
            vec![ModelDType::F32]
        );
        assert_eq!(
            supported_dtypes_from_torch_dtype(Some("float16")),
            vec![ModelDType::F32]
        );
    }
}
