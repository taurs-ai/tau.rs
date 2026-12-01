//! Safetensors file loading and metadata validation.

use crate::{ModelLoadError, WeightDType};
use memmap2::{Mmap, MmapOptions};
use std::collections::HashMap;
use std::fs::{self, File};
use std::ops::Range;
use std::path::{Path, PathBuf};

pub struct ModelShard {
    path: PathBuf,
    byte_len: usize,
    mmap: Mmap,
    tensors: Vec<TensorInfo>,
}

/// A borrowed serialized tensor used by checkpoint inspection and weight loading.
/// The shard retains the mmap; inspecting this view leaves its bytes unchanged.
/// Constructors explicitly materialize owned tensors through the load adapter.
#[derive(Debug, Clone, Copy)]
pub struct CheckpointTensor<'a> {
    info: &'a TensorInfo,
    data: &'a [u8],
}

impl<'a> CheckpointTensor<'a> {
    /// Provides the shape and encoding needed by weight-contract checks and
    /// storage reports without parsing the shard header a second time.
    pub fn info(self) -> &'a TensorInfo {
        self.info
    }

    /// Borrows original payload bytes for hashes, CPU diagnostics and later
    /// weight staging; the owning shard keeps this view valid without a copy.
    pub fn data(self) -> &'a [u8] {
        self.data
    }

    /// Allocates a constructor parameter directly from its validated mapped view.
    /// Source encoding remains explicit until the requested dtype conversion;
    /// FP8 callers request native bytes while ordinary loads may promote to F32.
    /// The standard conversion owns the resulting storage after this map closes.
    pub(crate) fn load(
        self,
        dtype: candle::DType,
        device: &candle::Device,
    ) -> candle::Result<candle::Tensor> {
        use candle::safetensors::Load;
        let view = ::safetensors::tensor::TensorView::new(
            self.info.storage_dtype,
            self.info.shape.clone(),
            self.data,
        )
        .map_err(candle::Error::wrap)?;
        view.load(device)?.to_dtype(dtype)
    }
}

impl ModelShard {
    /// Returns the safetensors shard path.
    ///
    /// The method borrows the shard and returns the path loaded during
    /// construction. It cannot fail.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the mapped shard byte length.
    ///
    /// The method borrows the shard metadata and returns the file size. It cannot
    /// fail after construction succeeds.
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Returns the number of tensors in this shard.
    ///
    /// The method borrows the shard metadata and returns the tensor count. It
    /// cannot fail after safetensors parsing succeeds.
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Returns tensor metadata collected from this shard.
    ///
    /// The method borrows metadata for names, dtypes, shapes, and byte sizes. It
    /// cannot fail after construction succeeds.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// Finds one payload for named checkpoint inspection without reparsing
    /// headers or converting dtype. Metadata was sorted when the shard loaded.
    pub fn tensor(&self, name: &str) -> Option<CheckpointTensor<'_>> {
        let index = self
            .tensors
            .binary_search_by(|info| info.name().cmp(name))
            .ok()?;
        self.tensor_at(index)
    }

    /// Serves the checkpoint's cross-shard index using already validated byte
    /// ranges, avoiding another name lookup for each weight/scale pair.
    pub(crate) fn tensor_at(&self, index: usize) -> Option<CheckpointTensor<'_>> {
        let info = self.tensors.get(index)?;
        Some(CheckpointTensor {
            info,
            data: &self.mmap[info.data_range.clone()],
        })
    }

    /// Deserializes safetensors views over this shard's memory map.
    ///
    /// The method borrows the shard and returns zero-copy tensor views. It returns
    /// `ModelLoadError` if the mapped file no longer parses as safetensors.
    pub fn safetensors(
        &self,
    ) -> Result<::safetensors::SafeTensors<'_>, ModelLoadError> {
        ::safetensors::SafeTensors::deserialize(&self.mmap)
            .map_err(|source| ModelLoadError::Safetensors(self.path.clone(), source))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    name: String,
    dtype: String,
    // Retain the parsed encoding for allocation without reparsing a file header.
    storage_dtype: ::safetensors::tensor::Dtype,
    shape: Vec<usize>,
    byte_len: usize,
    data_range: Range<usize>,
}

impl TensorInfo {
    /// Returns the tensor name from the safetensors header.
    ///
    /// The method borrows metadata and returns the tensor key. It cannot fail after
    /// safetensors validation succeeds.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the tensor dtype from the safetensors header.
    ///
    /// The method borrows metadata and returns dtype text such as `BF16`. It cannot
    /// fail after safetensors validation succeeds.
    pub fn dtype(&self) -> &str {
        &self.dtype
    }

    /// Distinguishes supported weight encodings from other checkpoint tensors.
    pub fn weight_dtype(&self) -> Option<WeightDType> {
        WeightDType::from_safetensors_name(&self.dtype)
    }

    /// Returns the tensor shape from the safetensors header.
    ///
    /// The method borrows metadata and returns the dimensions. It cannot fail after
    /// safetensors validation succeeds.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the tensor byte length from the safetensors header.
    ///
    /// The method borrows metadata and returns the tensor data length in bytes. It
    /// cannot fail after safetensors validation succeeds.
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }
}

/// Loads all safetensors shards from a model directory.
///
/// The input root is scanned for files with the `.safetensors` extension. The
/// function returns loaded shard metadata sorted by path or `ModelLoadError` for
/// missing, unreadable, or malformed safetensors files.
pub(crate) fn load_safetensors_shards(
    root: &Path,
) -> Result<Vec<ModelShard>, ModelLoadError> {
    let mut paths = fs::read_dir(root)
        .map_err(|source| ModelLoadError::Io(root.to_path_buf(), source))?
        .map(|entry| {
            entry
                .map(|entry| entry.path())
                .map_err(|source| ModelLoadError::Io(root.to_path_buf(), source))
        })
        .collect::<Result<Vec<_>, _>>()?;

    paths.retain(|path| path.extension().is_some_and(|ext| ext == "safetensors"));
    paths.sort();

    if paths.is_empty() {
        return Err(ModelLoadError::MissingFile(root.join("*.safetensors")));
    }

    paths
        .iter()
        .map(|path| load_safetensors_shard(path))
        .collect()
}

/// Verifies that loaded safetensors shards contain model tensors.
///
/// The input shards are already parsed metadata. The function returns `Ok(())`
/// when at least one tensor exists or `ModelLoadError::InvalidConfig` when the
/// files are structurally valid but empty.
pub(crate) fn validate_safetensors_shards(
    shards: &[ModelShard],
) -> Result<(), ModelLoadError> {
    let tensor_count = shards.iter().map(ModelShard::tensor_count).sum::<usize>();
    if tensor_count == 0 {
        Err(ModelLoadError::InvalidConfig(
            "safetensors model contains no tensors".to_owned(),
        ))
    } else {
        Ok(())
    }
}

/// Cross-checks the Hugging Face index against the actual mapped tensors.
/// Shared checkpoint opening applies this to every precision before allocation,
/// allowing the self-contained `model.safetensors` format without an index.
pub(crate) fn validate_safetensors_index(
    root: &Path,
    shards: &[ModelShard],
) -> Result<(), ModelLoadError> {
    let path = root.join("model.safetensors.index.json");
    if !path
        .try_exists()
        .map_err(|e| ModelLoadError::Io(path.clone(), e))?
    {
        if matches!(shards, [shard] if shard.path() == root.join("model.safetensors")) {
            return Ok(());
        }
        return Err(ModelLoadError::MissingFile(path));
    }
    let index = super::super::metadata::parse_json_file(&path)?;
    let weights = index
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .filter(|weights| !weights.is_empty())
        .ok_or_else(|| {
            ModelLoadError::InvalidConfig(
                "index needs a nonempty weight_map".to_owned(),
            )
        })?;
    let mut actual = HashMap::new();
    for shard in shards {
        for tensor in shard.tensors() {
            if actual.insert(tensor.name(), shard.path()).is_some() {
                return Err(ModelLoadError::InvalidConfig(format!(
                    "duplicate checkpoint tensor {:?}",
                    tensor.name()
                )));
            }
        }
    }
    for (name, filename) in weights {
        let filename = filename
            .as_str()
            .filter(|filename| {
                filename.ends_with(".safetensors") && !filename.contains(['/', '\\'])
            })
            .ok_or_else(|| {
                ModelLoadError::InvalidConfig(format!(
                    "invalid index shard for {name:?}"
                ))
            })?;
        if actual.get(name.as_str()).and_then(|path| path.file_name())
            != Some(std::ffi::OsStr::new(filename))
        {
            return Err(ModelLoadError::InvalidConfig(format!(
                "index tensor {name:?} is missing or assigned to the wrong shard"
            )));
        }
    }
    if actual.len() != weights.len() {
        return Err(ModelLoadError::InvalidConfig(
            "mapped checkpoint contains tensors missing from its index".to_owned(),
        ));
    }
    Ok(())
}

/// Loads and validates one safetensors shard.
///
/// The input path is memory-mapped and parsed with the safetensors crate. The
/// function returns shard metadata and keeps the map alive for future inference, or
/// `ModelLoadError` for I/O and safetensors parsing failures.
fn load_safetensors_shard(path: &Path) -> Result<ModelShard, ModelLoadError> {
    require_safetensors_file(path)?;
    let file = File::open(path)
        .map_err(|source| ModelLoadError::Io(path.to_path_buf(), source))?;

    let mmap = {
        // Safety: the file is opened read-only and the mapping is kept alive inside
        // `ModelShard`; this code never mutates the mapped file contents.
        unsafe { MmapOptions::new().map(&file) }
    }
    .map_err(|source| ModelLoadError::Io(path.to_path_buf(), source))?;
    let (header_len, metadata) = ::safetensors::SafeTensors::read_metadata(&mmap)
        .map_err(|source| ModelLoadError::Safetensors(path.to_path_buf(), source))?;
    // read_metadata validates all payload offsets and the complete file length.
    // Retain absolute ranges so readers can borrow tensors without repeated JSON
    // parsing, including weights and scales that occupy different shards.
    let data_start = 8 + header_len;
    let mut tensor_infos = metadata
        .tensors()
        .into_iter()
        .map(|(name, info)| TensorInfo {
            name,
            dtype: info.dtype.to_string(),
            storage_dtype: info.dtype,
            shape: info.shape.clone(),
            byte_len: info.data_offsets.1 - info.data_offsets.0,
            data_range: data_start + info.data_offsets.0
                ..data_start + info.data_offsets.1,
        })
        .collect::<Vec<_>>();
    tensor_infos.sort_by(|left, right| left.name.cmp(&right.name));

    Ok(ModelShard {
        path: path.to_path_buf(),
        byte_len: mmap.len(),
        mmap,
        tensors: tensor_infos,
    })
}

/// Ensures a safetensors path exists as a file.
///
/// The input path is checked with filesystem metadata. The function returns
/// `Ok(())` for files and `ModelLoadError::MissingFile` for absent paths or
/// directories.
fn require_safetensors_file(path: &Path) -> Result<(), ModelLoadError> {
    if path.is_file() {
        Ok(())
    } else {
        Err(ModelLoadError::MissingFile(path.to_path_buf()))
    }
}
