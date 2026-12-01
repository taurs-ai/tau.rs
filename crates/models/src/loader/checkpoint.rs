//! One mapped checkpoint boundary for every runtime precision and storage tests.
//!
//! Opening validates files and storage without creating device tensors. Family
//! constructors subsequently borrow the same inventory through a VarBuilder;
//! model tensors own their allocated storage after the checkpoint is dropped.

pub mod fp8;
pub mod safetensors;
pub(crate) mod tensor_contract;

use super::metadata::{ModelConfig, load_model_config};
use crate::{ModelLoadError, ModelShard};
use candle::{DType, Device, Shape, Tensor};
use candle_nn::{Init, VarBuilder, var_builder::SimpleBackend};
use safetensors::{
    CheckpointTensor, load_safetensors_shards, validate_safetensors_index,
    validate_safetensors_shards,
};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::Path;

type TensorLocations = BTreeMap<String, (usize, usize)>;

/// Owns the source maps and validated inventory until runtime construction ends.
/// Precision-specific payload checks use this same owner; FP8 does not open a
/// second checkpoint or allocate a temporary expanded representation.
pub(crate) struct ModelCheckpoint {
    config: ModelConfig,
    shards: Vec<ModelShard>,
    locations: TensorLocations,
}

impl ModelCheckpoint {
    /// Reads dispatch metadata before touching shards, so unsupported execution
    /// dtype/device requests can fail without mapping or allocating any weights.
    pub(crate) fn read_config(root: &Path) -> Result<ModelConfig, ModelLoadError> {
        if !root.is_dir() {
            return Err(ModelLoadError::InvalidModelDir(root.to_path_buf()));
        }
        load_model_config(root)
    }

    /// Opens fixture storage through the same metadata/validation stages as
    /// runtime loading. Tests need no tokenizer or execution device; production
    /// supplies already-read metadata to from_config after capability checks.
    #[cfg(test)]
    pub(crate) fn open(root: &Path) -> Result<Self, ModelLoadError> {
        Self::from_config(root, Self::read_config(root)?)
    }

    /// Maps once, checks common structure, then checks precision-specific payloads.
    /// Callers supply already-read metadata to avoid another generic config parse.
    /// All checks finish before a constructor can obtain a device tensor.
    pub(crate) fn from_config(
        root: &Path,
        config: ModelConfig,
    ) -> Result<Self, ModelLoadError> {
        let shards = load_safetensors_shards(root)?;
        validate_safetensors_shards(&shards)?;
        let locations = index_shards(&shards)?;
        validate_safetensors_index(root, &shards)?;
        let checkpoint = Self {
            config,
            shards,
            locations,
        };
        if checkpoint.config.quantization.is_some() {
            fp8::validate_storage(&checkpoint)?;
        }
        Ok(checkpoint)
    }

    /// Shares the opened metadata with family validation and inspection reports.
    pub(crate) fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Borrows already parsed shard headers for architecture-specific contracts.
    pub(crate) fn shards(&self) -> &[ModelShard] {
        &self.shards
    }

    /// Iterates the common name index for precision validation without reparsing.
    pub(crate) fn names(&self) -> impl Iterator<Item = &str> {
        self.locations.keys().map(String::as_str)
    }

    /// Returns a zero-copy serialized view for audits and weight/scale pairing.
    pub(crate) fn tensor(&self, name: &str) -> Option<CheckpointTensor<'_>> {
        let &(shard, tensor) = self.locations.get(name)?;
        self.shards[shard].tensor_at(tensor)
    }

    /// Lets any family allocate requested tensors from these exact validated maps.
    /// The borrowed backend cannot outlive the checkpoint; returned tensors own
    /// their device storage and do not retain the construction-time file handles.
    pub(crate) fn var_builder(&self, dtype: DType, device: &Device) -> VarBuilder<'_> {
        VarBuilder::from_backend(
            Box::new(ShardBackend {
                shards: &self.shards,
                locations: Cow::Borrowed(&self.locations),
            }),
            dtype,
            device.clone(),
        )
    }
}

/// Builds one cross-shard lookup and rejects ambiguous names for every dtype.
/// The same inventory drives validation and subsequent tensor materialization.
fn index_shards(shards: &[ModelShard]) -> Result<TensorLocations, ModelLoadError> {
    let mut locations = BTreeMap::new();
    for (shard, source) in shards.iter().enumerate() {
        for (tensor, info) in source.tensors().iter().enumerate() {
            if locations
                .insert(info.name().to_owned(), (shard, tensor))
                .is_some()
            {
                return Err(ModelLoadError::InvalidConfig(format!(
                    "duplicate checkpoint tensor {:?}",
                    info.name()
                )));
            }
        }
    }
    Ok(locations)
}

/// Adapts validated serialized views to the replaceable tensor allocation API.
/// It never reopens files; shape is checked before allocating or converting data.
struct ShardBackend<'a> {
    shards: &'a [ModelShard],
    locations: Cow<'a, TensorLocations>,
}

impl ShardBackend<'_> {
    /// Resolves one requested parameter while keeping missing-name errors precise.
    fn tensor(&self, name: &str) -> candle::Result<CheckpointTensor<'_>> {
        let &(shard, tensor) = self.locations.get(name).ok_or_else(|| {
            candle::Error::CannotFindTensor {
                path: name.to_owned(),
            }
        })?;
        Ok(self.shards[shard]
            .tensor_at(tensor)
            .expect("validated index"))
    }
}

impl SimpleBackend for ShardBackend<'_> {
    /// Materializes one constructor parameter after its declared shape matches.
    /// Explicit requested dtype preserves native FP8 loads and ordinary F32/BF16
    /// conversions through the same serialized-view allocation operation.
    fn get(
        &self,
        shape: Shape,
        name: &str,
        _: Init,
        dtype: DType,
        device: &Device,
    ) -> candle::Result<Tensor> {
        let source = self.tensor(name)?;
        if source.info().shape() != shape.dims() {
            return Err(candle::Error::UnexpectedShape {
                msg: format!("shape mismatch for {name}"),
                expected: shape,
                got: Shape::from(source.info().shape()),
            });
        }
        source.load(dtype, device)
    }

    /// Loads parameters whose shape is intentionally determined by the family.
    fn get_unchecked(
        &self,
        name: &str,
        dtype: DType,
        device: &Device,
    ) -> candle::Result<Tensor> {
        self.tensor(name)?.load(dtype, device)
    }

    /// Reports actual presence for tied weights and optional scale companions.
    fn contains_tensor(&self, name: &str) -> bool {
        self.locations.contains_key(name)
    }
}

/// Builds directly from fixture-owned maps for low-level construction tests.
/// Production loading instead borrows ModelCheckpoint's already validated index.
#[cfg(test)]
pub(crate) fn var_builder_from_shards<'a>(
    shards: &'a [ModelShard],
    dtype: DType,
    device: &Device,
) -> Result<VarBuilder<'a>, ModelLoadError> {
    Ok(VarBuilder::from_backend(
        Box::new(ShardBackend {
            shards,
            locations: Cow::Owned(index_shards(shards)?),
        }),
        dtype,
        device.clone(),
    ))
}

#[cfg(test)]
mod tests;
