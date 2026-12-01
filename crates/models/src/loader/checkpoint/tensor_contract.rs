//! Model-independent safetensors header contract validation.
//!
//! Model-family adapters derive the exact names, shapes, and accepted storage
//! dtypes consumed by their constructors. Storage defaults to the checkpoint's
//! declared dtype; a requirement may explicitly also allow FP32. This module checks
//! every loaded shard before Candle allocates model weights. Additional tensors
//! remain accepted so wrappers may carry vision, MTP, or other unused subtrees.

use super::fp8::Fp8Config;
use crate::dtype::ModelDType;
use crate::{ModelLoadError, ModelShard};
use std::collections::HashMap;
use std::path::PathBuf;

/// Storage precision accepted for one tensor, independently of runtime dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StorageDType {
    Checkpoint,
    CheckpointOrF32,
}

/// One tensor name, shape, and storage policy required by a model constructor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TensorSpec {
    name: String,
    shape: Vec<usize>,
    storage_dtype: StorageDType,
    fp8_projection: bool,
}

impl TensorSpec {
    /// Requires an exact name and shape, defaulting to the declared checkpoint dtype.
    pub(crate) fn new(name: impl Into<String>, shape: impl Into<Vec<usize>>) -> Self {
        Self {
            name: Into::<String>::into(name),
            shape: Into::<Vec<usize>>::into(shape),
            storage_dtype: StorageDType::Checkpoint,
            fp8_projection: false,
        }
    }

    /// Also accepts an FP32 master parameter in a reduced-precision checkpoint.
    pub(crate) fn with_f32_storage(mut self) -> Self {
        self.storage_dtype = StorageDType::CheckpointOrF32;
        self
    }

    /// Marks an architecture-owned projection eligible for checkpoint FP8.
    /// Norms, routers and state parameters remain outside this policy even when
    /// a malformed checkpoint omits their exclusion metadata.
    pub(crate) fn with_fp8_storage(mut self) -> Self {
        self.fp8_projection = true;
        self
    }

    /// Returns the exact checkpoint tensor name.
    #[cfg(test)]
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    /// Returns the dimensions expected by the model constructor.
    #[cfg(test)]
    pub(crate) fn shape(&self) -> &[usize] {
        &self.shape
    }
}

/// Header metadata retained while checking names across all shards.
#[derive(Debug, Clone, PartialEq, Eq)]
struct TensorHeader {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    shard: PathBuf,
}

/// Builds one shared header inventory for BF16 and FP8 contract validation.
fn checkpoint_headers(shards: &[ModelShard]) -> Vec<TensorHeader> {
    shards
        .iter()
        .flat_map(|shard| {
            shard.tensors().iter().map(|tensor| TensorHeader {
                name: tensor.name().to_owned(),
                dtype: tensor.dtype().to_owned(),
                shape: tensor.shape().to_vec(),
                shard: shard.path().to_path_buf(),
            })
        })
        .collect()
}

/// Validates required names, shapes, and storage dtypes across all model shards.
/// Runtime loading and weight audits use this same entry point. Quantization
/// changes eligible projection requirements within the contract; unquantized
/// parameters retain their checkpoint storage rules. Payload/scale validity is
/// checked separately when the shared checkpoint opens, before allocation.
pub(crate) fn validate_tensor_contract(
    family: &str,
    expected_dtype: ModelDType,
    shards: &[ModelShard],
    required: &[TensorSpec],
    quantization: Option<&Fp8Config>,
) -> Result<(), ModelLoadError> {
    let headers = checkpoint_headers(shards);
    validate_headers_with_quantization(
        family,
        expected_dtype,
        &headers,
        required,
        quantization,
    )
}

/// Checks required headers while deliberately allowing unconsumed tensor names.
#[cfg(test)]
fn validate_tensor_headers(
    family: &str,
    expected_dtype: ModelDType,
    headers: &[TensorHeader],
    required: &[TensorSpec],
) -> Result<(), ModelLoadError> {
    validate_headers_with_quantization(family, expected_dtype, headers, required, None)
}

/// Matches architecture declarations against one inventory before construction.
/// Requested execution precision does not loosen source-header requirements;
/// conversions such as BF16-to-F32 happen later through the mapped reader.
fn validate_headers_with_quantization(
    family: &str,
    expected_dtype: ModelDType,
    headers: &[TensorHeader],
    required: &[TensorSpec],
    quantization: Option<&Fp8Config>,
) -> Result<(), ModelLoadError> {
    let mut tensors = HashMap::with_capacity(headers.len());
    for header in headers {
        if let Some(previous) = tensors.insert(header.name.as_str(), header) {
            return Err(ModelLoadError::InvalidConfig(format!(
                "{family} tensor {:?} appears in both {} and {}",
                header.name,
                previous.shard.display(),
                header.shard.display()
            )));
        }
    }

    let expected_dtype = safetensors_dtype(expected_dtype);
    for requirement in required {
        let expected_dtype = if requirement.fp8_projection
            && quantization.is_some_and(|q| !q.excludes_weight(&requirement.name))
        {
            "F8_E4M3"
        } else {
            expected_dtype
        };
        let header = tensors.get(requirement.name.as_str()).ok_or_else(|| {
            ModelLoadError::InvalidConfig(format!(
                "{family} checkpoint is missing required tensor {:?}",
                requirement.name
            ))
        })?;
        if header.shape != requirement.shape {
            return Err(ModelLoadError::InvalidConfig(format!(
                "{family} tensor {:?} in {} has shape {:?}, expected {:?}",
                requirement.name,
                header.shard.display(),
                header.shape,
                requirement.shape
            )));
        }
        let allows_f32 = requirement.storage_dtype == StorageDType::CheckpointOrF32;
        if header.dtype != expected_dtype && !(allows_f32 && header.dtype == "F32") {
            let allowed = if allows_f32 && expected_dtype != "F32" {
                format!("{expected_dtype} or F32")
            } else {
                expected_dtype.to_owned()
            };
            return Err(ModelLoadError::InvalidConfig(format!(
                "{family} tensor {:?} in {} has dtype {}, expected {} from \
                 checkpoint metadata",
                requirement.name,
                header.shard.display(),
                header.dtype,
                allowed
            )));
        }
    }
    Ok(())
}

/// Maps the declared checkpoint dtype to safetensors' stable header spelling.
fn safetensors_dtype(dtype: ModelDType) -> &'static str {
    match dtype {
        ModelDType::F32 => "F32",
        ModelDType::BF16 => "BF16",
        ModelDType::FP8 => "F8_E4M3",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds the independently declared quantization policy used to test the
    /// architecture gate, without relying on a model constructor or GPU.
    fn fp8_config(excluded: &[&str]) -> Fp8Config {
        Fp8Config::from_model_config(&serde_json::json!({
            "quantization_config": {
                "quant_method": "fp8", "fmt": "e4m3",
                "activation_scheme": "dynamic", "weight_block_size": [128,128],
                "modules_to_not_convert": excluded,
            }
        }))
        .unwrap()
        .unwrap()
    }

    /// Ensures an FP8 declaration cannot quantize a norm/router or silently
    /// leave an eligible projection in BF16 without an explicit exclusion.
    #[test]
    fn fp8_policy_preserves_sensitive_weights_and_requires_declared_coverage() {
        let required = vec![
            TensorSpec::new("model.norm.weight", vec![128]),
            TensorSpec::new("model.proj.weight", vec![128, 128]).with_fp8_storage(),
        ];
        let mut headers = vec![
            TensorHeader {
                name: "model.norm.weight".to_owned(),
                dtype: "BF16".to_owned(),
                shape: vec![128],
                shard: PathBuf::from("test"),
            },
            TensorHeader {
                name: "model.proj.weight".to_owned(),
                dtype: "F8_E4M3".to_owned(),
                shape: vec![128, 128],
                shard: PathBuf::from("test"),
            },
        ];
        let check = |headers: &[TensorHeader], quant: &Fp8Config| {
            validate_headers_with_quantization(
                "test",
                ModelDType::BF16,
                headers,
                &required,
                Some(quant),
            )
        };
        let quant = fp8_config(&[]);
        check(&headers, &quant).unwrap();
        headers[0].dtype = "F8_E4M3".to_owned();
        assert!(check(&headers, &quant).is_err());
        headers[0].dtype = "BF16".to_owned();
        headers[1].dtype = "BF16".to_owned();
        assert!(check(&headers, &quant).is_err());
        check(&headers, &fp8_config(&["model.proj"])).unwrap();
        headers[1].shape = vec![128, 256];
        assert!(check(&headers, &fp8_config(&["model.proj"])).is_err());
    }

    /// Returns the minimal required tensor set shared by contract tests.
    fn required_tensors() -> Vec<TensorSpec> {
        vec![
            TensorSpec::new("model.embed_tokens.weight", vec![64, 16]),
            TensorSpec::new("model.norm.weight", vec![16]),
        ]
    }

    /// Returns valid headers corresponding to the required test tensors.
    fn valid_headers() -> Vec<TensorHeader> {
        required_tensors()
            .into_iter()
            .map(|requirement| TensorHeader {
                name: requirement.name,
                dtype: "BF16".to_owned(),
                shape: requirement.shape,
                shard: PathBuf::from("model-00001-of-00002.safetensors"),
            })
            .collect()
    }

    /// Verifies required tensors pass while unrelated auxiliary tensors are ignored.
    #[test]
    fn validates_required_headers_and_ignores_auxiliary_tensors() {
        let required = required_tensors();
        let mut headers = valid_headers();
        headers.push(TensorHeader {
            name: "model.visual.patch_embed.weight".to_owned(),
            dtype: "BF16".to_owned(),
            shape: vec![8, 3, 16, 16],
            shard: PathBuf::from("model-00002-of-00002.safetensors"),
        });

        validate_tensor_headers("test model", ModelDType::BF16, &headers, &required)
            .unwrap();
    }

    /// Verifies that a missing required tensor is reported.
    #[test]
    fn rejects_missing_required_tensor() {
        let required = required_tensors();
        let mut headers = valid_headers();
        let missing = headers.pop().unwrap().name;

        let error = validate_tensor_headers(
            "test model",
            ModelDType::BF16,
            &headers,
            &required,
        )
        .unwrap_err();

        assert!(error.to_string().contains("missing required tensor"));
        assert!(error.to_string().contains(&missing));
    }

    /// Verifies that an incorrect required shape is reported.
    #[test]
    fn rejects_wrong_required_tensor_shape() {
        let required = required_tensors();
        let mut headers = valid_headers();
        headers[0].shape = vec![1, 2, 3];
        let name = headers[0].name.clone();

        let error = validate_tensor_headers(
            "test model",
            ModelDType::BF16,
            &headers,
            &required,
        )
        .unwrap_err();

        assert!(error.to_string().contains(&name));
        assert!(error.to_string().contains("expected"));
    }

    /// Verifies that an incorrect required dtype is reported.
    #[test]
    fn rejects_wrong_required_tensor_dtype() {
        let required = required_tensors();
        let mut headers = valid_headers();
        headers[0].dtype = "F32".to_owned();
        let name = headers[0].name.clone();

        let error = validate_tensor_headers(
            "test model",
            ModelDType::BF16,
            &headers,
            &required,
        )
        .unwrap_err();

        assert!(error.to_string().contains(&name));
        assert!(error.to_string().contains("expected BF16"));
    }

    /// Verifies duplicate names across shards are rejected before allocation.
    #[test]
    fn rejects_duplicate_tensor_names_across_shards() {
        let required = required_tensors();
        let mut headers = valid_headers();
        let mut duplicate = headers[0].clone();
        duplicate.shard = PathBuf::from("model-00002-of-00002.safetensors");
        let name = duplicate.name.clone();
        headers.push(duplicate);

        let error = validate_tensor_headers(
            "test model",
            ModelDType::BF16,
            &headers,
            &required,
        )
        .unwrap_err();

        assert!(error.to_string().contains(&name));
        assert!(error.to_string().contains("appears in both"));
    }

    /// Verifies the contract validator accepts F32 tensor storage.
    #[test]
    fn validates_f32_storage_dtype() {
        let required = required_tensors();
        let mut headers = valid_headers();
        for header in &mut headers {
            header.dtype = "F32".to_owned();
        }

        validate_tensor_headers("test model", ModelDType::F32, &headers, &required)
            .unwrap();
    }

    #[test]
    fn accepts_fp32_only_for_parameters_with_an_explicit_storage_policy() {
        let mut required = required_tensors();
        required[1] = required[1].clone().with_f32_storage();
        let mut headers = valid_headers();
        for dtype in ["BF16", "F32"] {
            headers[1].dtype = dtype.to_owned();
            validate_tensor_headers("test", ModelDType::BF16, &headers, &required)
                .unwrap();
        }
        headers[0].dtype = "F32".to_owned();
        assert!(
            validate_tensor_headers("test", ModelDType::BF16, &headers, &required)
                .unwrap_err()
                .to_string()
                .contains("model.embed_tokens.weight")
        );
        headers[0].dtype = "BF16".to_owned();
        for dtype in ["F16", "F64", "I32"] {
            headers[1].dtype = dtype.to_owned();
            let error =
                validate_tensor_headers("test", ModelDType::BF16, &headers, &required)
                    .unwrap_err()
                    .to_string();
            assert!(error.contains("expected BF16 or F32"), "{error}");
        }
        headers[0].dtype = "F32".to_owned();
        headers[1].dtype = "BF16".to_owned();
        assert!(
            validate_tensor_headers("test", ModelDType::F32, &headers, &required)
                .is_err()
        );
    }
}
