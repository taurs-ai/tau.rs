//! Blockwise FP8 metadata and payload validation for shared checkpoint loading.
//!
//! The common reader owns maps and tensor lookup for all precisions. This module
//! checks only FP8 encoding, exclusions and companion rules before allocation;
//! bounded scalar decoding for frozen CPU goldens stays in the test module.

use super::ModelCheckpoint;
use super::safetensors::CheckpointTensor;
use crate::{ModelLoadError, WeightDType};
use serde::Deserialize;
use serde_json::Value;

/// Validated checkpoint contract shared by dense and expert weight readers.
/// Only offline E4M3FN, dynamic activations and 128-by-128 weight blocks are
/// recognized. Projection execution owns activation quantization separately.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fp8Config {
    excluded_modules: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SerializedFp8Config {
    quant_method: String,
    fmt: String,
    activation_scheme: String,
    weight_block_size: [usize; 2],
    #[serde(default, alias = "ignored_layers")]
    modules_to_not_convert: Vec<String>,
}

impl Fp8Config {
    /// Reads quantization metadata independently of the BF16 activation dtype.
    /// Conflicting outer/text contracts and unsupported scaling variants fail
    /// before shards are mapped, rather than being treated as ordinary BF16.
    pub(crate) fn from_model_config(
        value: &Value,
    ) -> Result<Option<Self>, ModelLoadError> {
        let outer = value.get("quantization_config").filter(|v| !v.is_null());
        let text = value
            .get("text_config")
            .and_then(|v| v.get("quantization_config"))
            .filter(|v| !v.is_null());
        if let (Some(outer), Some(text)) = (outer, text)
            && outer != text
        {
            return Err(invalid("conflicting outer/text quantization_config"));
        }
        let Some(value) = outer.or(text) else {
            return Ok(None);
        };
        let config: SerializedFp8Config = serde_json::from_value(value.clone())
            .map_err(|error| invalid(format!("quantization_config: {error}")))?;
        if config.quant_method != "fp8"
            || config.fmt != "e4m3"
            || config.activation_scheme != "dynamic"
            || config.weight_block_size != [128, 128]
        {
            return Err(invalid(
                "only offline fp8/e4m3 with dynamic activations and \
                 weight_block_size [128, 128] is supported",
            ));
        }
        if config.modules_to_not_convert.iter().any(|name| {
            name.split('.').any(|part| {
                part.is_empty()
                    || !part.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            })
        }) {
            return Err(invalid("excluded modules must be plain nonempty paths"));
        }
        Ok(Some(Self {
            excluded_modules: config.modules_to_not_convert,
        }))
    }

    /// Labels serialized payloads in checkpoint reports without implying that
    /// activations or accumulation use the same precision during inference.
    pub const fn weight_dtype(&self) -> WeightDType {
        WeightDType::Fp8E4M3
    }

    /// Supplies the row/column scale-grid geometry used by checkpoint pairing
    /// and native projection validation.
    pub const fn weight_block_size(&self) -> [usize; 2] {
        [128, 128]
    }

    /// Exposes modules that checkpoint tooling must retain in their original
    /// precision when constructing partial-FP8 artifacts and coverage reports.
    pub fn excluded_modules(&self) -> &[String] {
        &self.excluded_modules
    }

    /// Enforces module exclusions during FP8 pairing, accepting both wrapper
    /// prefix spellings while keeping adjacent layer names distinct.
    pub(crate) fn excludes_weight(&self, name: &str) -> bool {
        let module = name.strip_suffix(".weight").unwrap_or(name);
        let module = module.strip_prefix("model.").unwrap_or(module);
        self.excluded_modules.iter().any(|excluded| {
            let excluded = excluded.strip_prefix("model.").unwrap_or(excluded);
            module == excluded
                || module
                    .strip_prefix(excluded)
                    .is_some_and(|suffix| suffix.starts_with('.'))
        })
    }
}

/// Checks FP8 storage during common checkpoint opening, before device allocation.
/// Metadata and lookup ownership stay in ModelCheckpoint for all precisions;
/// this module owns only encoding, exclusion and weight/scale payload rules.
pub(crate) fn validate_storage(
    checkpoint: &ModelCheckpoint,
) -> Result<(), ModelLoadError> {
    let mut weights = Vec::new();
    for name in checkpoint.names() {
        let tensor = checkpoint.tensor(name).expect("indexed tensor");
        if tensor.info().weight_dtype() == Some(WeightDType::Fp8E4M3) {
            weights.push(name.to_owned());
        } else if tensor.info().dtype().starts_with("F8_") {
            return Err(invalid(format!(
                "unsupported FP8 encoding {} for {name:?}",
                tensor.info().dtype()
            )));
        }
    }
    if weights.is_empty() {
        return Err(invalid("FP8 checkpoint contains no E4M3 weights"));
    }
    // Scans can fault mapped pages into RAM, but do not allocate decoded weights
    // or initialize CUDA. Names already follow the shared index's sorted order.
    for name in &weights {
        weight_pair(checkpoint, name)?;
    }
    for name in checkpoint.names() {
        if let Some(weight) = name.strip_suffix("_scale_inv")
            && weights
                .binary_search_by(|name| name.as_str().cmp(weight))
                .is_err()
        {
            return Err(invalid(format!("orphan FP8 scale tensor {name:?}")));
        }
    }
    Ok(())
}

/// Resolves and validates companions during shared checkpoint preflight.
fn weight_pair<'a>(
    checkpoint: &'a ModelCheckpoint,
    name: &str,
) -> Result<(CheckpointTensor<'a>, CheckpointTensor<'a>), ModelLoadError> {
    let config = checkpoint
        .config()
        .quantization
        .as_ref()
        .ok_or_else(|| invalid("checkpoint has no blockwise FP8 metadata"))?;
    if config.excludes_weight(name) {
        return Err(invalid(format!("FP8 weight {name:?} is excluded")));
    }
    let weights = checkpoint
        .tensor(name)
        .ok_or_else(|| invalid(format!("missing FP8 weight {name:?}")))?;
    let scales = checkpoint
        .tensor(&format!("{name}_scale_inv"))
        .ok_or_else(|| invalid(format!("missing FP8 scale tensor for {name:?}")))?;
    validate_pair(weights, scales)?;
    Ok((weights, scales))
}

/// Enforces scale geometry, positive finite scales and finite E4M3 payloads.
/// F32 and BF16 checkpoint scales both feed the native FP32 scale boundary.
/// Shared opening checks the serialized values before allocating any tensors.
fn validate_pair(
    weights: CheckpointTensor<'_>,
    scales: CheckpointTensor<'_>,
) -> Result<(), ModelLoadError> {
    let shape = weights.info().shape();
    if weights.info().weight_dtype() != Some(WeightDType::Fp8E4M3)
        || !matches!(shape.len(), 2 | 3)
        || shape.contains(&0)
    {
        return Err(invalid(format!(
            "FP8 weight {:?} must be a nonempty E4M3 matrix or expert bank",
            weights.info().name()
        )));
    }
    let mut expected_scales = shape.to_vec();
    for dim in &mut expected_scales[shape.len() - 2..] {
        *dim = dim.div_ceil(128);
    }
    let dimensions_match = scales.info().shape() == expected_scales;
    let (width, read_scale): (_, fn(&[u8]) -> f32) = match (
        scales.info().weight_dtype(),
        dimensions_match,
    ) {
        (Some(WeightDType::F32), true) => (4, read_f32),
        (Some(WeightDType::BF16), true) => (2, read_bf16),
        _ => {
            return Err(invalid(format!(
                "FP8 scales {:?} must be F32 or BF16 with shape {expected_scales:?}",
                scales.info().name()
            )));
        }
    };
    if scales.data().chunks_exact(width).any(|bytes| {
        let scale = read_scale(bytes);
        !scale.is_finite() || scale <= 0.0
    }) {
        return Err(invalid("FP8 scales must be positive finite values"));
    }
    if memchr::memchr2(0x7f, 0xff, weights.data()).is_some() {
        return Err(invalid("FP8 weights contain E4M3 NaN payloads"));
    }
    Ok(())
}

/// Reads potentially unaligned mapped scale bytes with explicit file endianness.
fn read_f32(bytes: &[u8]) -> f32 {
    f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Widens the exact serialized BF16 value for scale validation.
fn read_bf16(bytes: &[u8]) -> f32 {
    half::bf16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32()
}

/// Keeps metadata and payload preflight failures in the model-load error domain.
fn invalid(message: impl Into<String>) -> ModelLoadError {
    ModelLoadError::InvalidConfig(Into::<String>::into(message))
}

#[cfg(test)]
mod tests;
