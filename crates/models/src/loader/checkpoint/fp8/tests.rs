//! Frozen CPU goldens use SGLang 0.5.22's block_quant_dequant and PyTorch's
//! E4M3FN conversion, recorded with source/package identities in reference.json.

mod development_checkpoint;
mod scalar;
use scalar::{decode_e4m3, fp8_names, weight_view};

use super::*;
use crate::{ModelDType, load_model, load_model_config};
use safetensors::tensor::{Dtype, TensorView};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const DENSE: &str = "model.language_model.layers.0.mlp.gate_proj.weight";
const EXPERTS: &str = "model.language_model.layers.0.mlp.experts.gate_up_proj";

fn reference_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("src/loader/checkpoint/fp8/fixtures/sglang_storage")
}

fn reference() -> Value {
    serde_json::from_slice(&fs::read(reference_root().join("reference.json")).unwrap())
        .unwrap()
}

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "tau-fp8-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        for name in [
            "config.json",
            "weights.safetensors",
            "scales.safetensors",
            "model.safetensors.index.json",
        ] {
            fs::copy(reference_root().join(name), root.join(name)).unwrap();
        }
        Self(root)
    }

    fn config(&self, change: impl FnOnce(&mut Value)) {
        let path = self.0.join("config.json");
        let mut config: Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        change(&mut config);
        fs::write(path, serde_json::to_vec(&config).unwrap()).unwrap();
    }

    fn error(&self) -> String {
        match ModelCheckpoint::open(&self.0) {
            Ok(_) => panic!("invalid FP8 checkpoint was accepted"),
            Err(error) => error.to_string(),
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[derive(Clone)]
struct StoredTensor {
    name: String,
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn read_tensors(path: &Path) -> Vec<StoredTensor> {
    let bytes = fs::read(path).unwrap();
    safetensors::SafeTensors::deserialize(&bytes)
        .unwrap()
        .iter()
        .map(|(name, tensor)| StoredTensor {
            name: name.to_owned(),
            dtype: tensor.dtype(),
            shape: tensor.shape().to_vec(),
            data: tensor.data().to_vec(),
        })
        .collect()
}

fn rewrite(path: &Path, change: impl FnOnce(&mut Vec<StoredTensor>)) {
    let mut tensors = read_tensors(path);
    change(&mut tensors);
    let views = tensors.iter().map(|tensor| {
        (
            tensor.name.as_str(),
            TensorView::new(tensor.dtype, tensor.shape.clone(), &tensor.data).unwrap(),
        )
    });
    safetensors::serialize_to_file(views, None, path).unwrap();
    let index = path.with_file_name("model.safetensors.index.json");
    let mut weights = serde_json::Map::new();
    for filename in ["weights.safetensors", "scales.safetensors"] {
        for tensor in read_tensors(&path.with_file_name(filename)) {
            weights.insert(tensor.name, json!(filename));
        }
    }
    fs::write(
        index,
        serde_json::to_vec(&json!({"weight_map": weights})).unwrap(),
    )
    .unwrap();
}

#[test]
fn recognizes_fp8_checkpoint_contract_and_precision() {
    let config = load_model_config(&reference_root()).unwrap();
    let fp8 = config.quantization.as_ref().unwrap();
    assert_eq!(config.torch_dtype.as_deref(), Some("bfloat16"));
    assert_eq!(config.supported_dtypes, vec![ModelDType::FP8]);
    assert_eq!(fp8.weight_dtype(), WeightDType::Fp8E4M3);
    assert_eq!(fp8.weight_block_size(), [128, 128]);
    assert_eq!(WeightDType::Fp8E4M3.byte_width(), 1);
    assert_eq!(WeightDType::Fp8E4M3.as_str(), "F8_E4M3");
    for name in ["F8_E4M3FNUZ", "F8_E5M2", "U8", "fp8"] {
        assert_eq!(WeightDType::from_safetensors_name(name), None);
    }
}

#[test]
fn matches_all_e4m3_codepoints_in_frozen_reference() {
    for (byte, expected) in reference()["e4m3_f32_bits"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let actual = decode_e4m3(u8::try_from(byte).unwrap());
        let bits = u32::try_from(expected.as_u64().unwrap()).unwrap();
        if f32::from_bits(bits).is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(actual.to_bits(), bits, "E4M3 byte {byte:#x}");
        }
    }
}

#[test]
fn reads_dense_and_expert_weights_bit_exactly_against_sglang() {
    let reference = reference();
    for (name, expected) in reference["files"].as_object().unwrap() {
        let bytes = fs::read(reference_root().join(name)).unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            expected.as_str().unwrap()
        );
    }
    let checkpoint = ModelCheckpoint::open(&reference_root()).unwrap();
    assert_eq!(checkpoint.shards().len(), 2);
    assert_eq!(fp8_names(&checkpoint).count(), 2);
    for case in reference["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let weight = weight_view(&checkpoint, name).unwrap();
        let tensor = checkpoint.tensor(name).unwrap();
        assert!(std::ptr::eq(weight.weights.data(), tensor.data()));
        assert_eq!(tensor.info().weight_dtype(), Some(WeightDType::Fp8E4M3));
        assert_eq!(
            format!("{:x}", Sha256::digest(tensor.data())),
            case["payload_sha256"].as_str().unwrap()
        );
        let shape = tensor.info().shape();
        let matrices = if shape.len() == 3 { shape[0] } else { 1 };
        let mut digest = Sha256::new();
        for matrix in 0..matrices {
            for row in 0..shape[shape.len() - 2] {
                for column in 0..shape[shape.len() - 1] {
                    digest.update(
                        weight.value(matrix, row, column).unwrap().to_le_bytes(),
                    );
                }
            }
        }
        assert_eq!(
            format!("{:x}", digest.finalize()),
            case["dequantized_f32_sha256"].as_str().unwrap()
        );
    }
    let norm = checkpoint
        .tensor("model.language_model.norm.weight")
        .unwrap();
    assert_eq!(norm.info().weight_dtype(), Some(WeightDType::BF16));
    assert_eq!(norm.data(), [0x80, 0x3f].repeat(16));
}

#[test]
fn rejects_cpu_fp8_execution_before_tokenizer_or_weight_allocation() {
    for dtype in [ModelDType::F32, ModelDType::BF16] {
        match load_model(&reference_root(), &candle::Device::Cpu, dtype) {
            Err(ModelLoadError::UnsupportedDType { supported, .. }) => {
                assert_eq!(supported, vec![ModelDType::FP8]);
            }
            _ => panic!("FP8 checkpoint entered model construction"),
        }
    }
    assert!(matches!(
        load_model(&reference_root(), &candle::Device::Cpu, ModelDType::FP8),
        Err(ModelLoadError::UnsupportedDTypeOnDevice { .. })
    ));
}

#[test]
fn rejects_unsupported_or_malformed_quantization_contracts() {
    for (key, value) in [
        ("quant_method", json!("mxfp8")),
        ("fmt", json!("e5m2")),
        ("activation_scheme", json!("static")),
        ("weight_block_size", json!([64, 128])),
        ("weight_block_size", json!([128])),
        ("weight_block_size", json!([0, 128])),
        ("weight_block_size", json!([true, 128])),
        ("scale_fmt", json!("ue8m0")),
        ("modules_to_not_convert", json!([""])),
        ("modules_to_not_convert", json!([12])),
        ("modules_to_not_convert", json!(["model.*.mlp"])),
    ] {
        let fixture = Fixture::new();
        fixture.config(|config| config["quantization_config"][key] = value);
        assert!(fixture.error().contains("config"), "{key}");
    }
}

#[test]
fn handles_nested_metadata_and_rejects_conflicting_contracts() {
    let fixture = Fixture::new();
    fixture.config(|config| {
        config["text_config"]["quantization_config"] = config
            .as_object_mut()
            .unwrap()
            .remove("quantization_config")
            .unwrap();
    });
    ModelCheckpoint::open(&fixture.0).unwrap();
    fixture.config(|config| {
        config["quantization_config"] =
            config["text_config"]["quantization_config"].clone();
        config["quantization_config"]["fmt"] = json!("e5m2");
    });
    assert!(fixture.error().contains("conflicting"));
}

#[test]
fn requires_quantization_metadata_for_fp8_inspection() {
    let fixture = Fixture::new();
    fixture.config(|config| {
        config
            .as_object_mut()
            .unwrap()
            .remove("quantization_config");
    });
    let checkpoint = ModelCheckpoint::open(&fixture.0).unwrap();
    assert!(checkpoint.config().quantization.is_none());
    assert!(
        weight_view(&checkpoint, DENSE)
            .err()
            .unwrap()
            .to_string()
            .contains("no blockwise FP8 metadata")
    );
}

#[test]
fn rejects_missing_scales_and_orphan_scales() {
    let fixture = Fixture::new();
    rewrite(&fixture.0.join("scales.safetensors"), |tensors| {
        tensors.retain(|tensor| tensor.name != format!("{DENSE}_scale_inv"));
    });
    assert!(fixture.error().contains("missing FP8 scale"));

    let fixture = Fixture::new();
    rewrite(&fixture.0.join("scales.safetensors"), |tensors| {
        let mut orphan = tensors[0].clone();
        orphan.name = "unused.weight_scale_inv".to_owned();
        tensors.push(orphan);
    });
    assert!(fixture.error().contains("orphan"));
}

#[test]
fn rejects_transposed_scale_grids_and_wrong_scale_dtype() {
    let fixture = Fixture::new();
    rewrite(&fixture.0.join("scales.safetensors"), |tensors| {
        let scales = tensors
            .iter_mut()
            .find(|t| t.name.starts_with(DENSE))
            .unwrap();
        scales.shape.reverse();
    });
    assert!(fixture.error().contains("shape [2, 3]"));

    let fixture = Fixture::new();
    rewrite(&fixture.0.join("scales.safetensors"), |tensors| {
        let scales = &mut tensors[0];
        scales.dtype = Dtype::F16;
        scales.data.truncate(scales.data.len() / 2);
    });
    assert!(fixture.error().contains("must be F32 or BF16"));
}

#[test]
fn rejects_nonpositive_and_nonfinite_scales() {
    for value in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
        let fixture = Fixture::new();
        rewrite(&fixture.0.join("scales.safetensors"), |tensors| {
            tensors[0].data[..4].copy_from_slice(&value.to_le_bytes());
        });
        assert!(fixture.error().contains("positive finite"));
    }
}

#[test]
fn accepts_bf16_scales_and_widens_them_exactly_for_model_loading() {
    let fixture = Fixture::new();
    let values = [0x3f81, 0x3c1a, 0x0080, 0x3580, 0x40b0, 0x4371u16];
    let name = format!("{DENSE}_scale_inv");
    let path = fixture.0.join("scales.safetensors");
    rewrite(&path, |tensors| {
        let scales = tensors
            .iter_mut()
            .find(|tensor| tensor.name == name)
            .unwrap();
        scales.dtype = Dtype::BF16;
        scales.data = values.into_iter().flat_map(u16::to_le_bytes).collect();
    });
    let checkpoint = ModelCheckpoint::open(&fixture.0).unwrap();
    let loaded = checkpoint
        .var_builder(candle::DType::F32, &candle::Device::Cpu)
        .get((2, 3), &name)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_eq!(
        loaded,
        values.map(|value| f32::from_bits(u32::from(value) << 16))
    );
    drop(checkpoint);

    for invalid_bits in [0, 0xbf80, 0x7fc0, 0x7f80u16] {
        rewrite(&path, |tensors| {
            let scales = tensors
                .iter_mut()
                .find(|tensor| tensor.name == name)
                .unwrap();
            scales.data[..2].copy_from_slice(&invalid_bits.to_le_bytes());
        });
        assert!(fixture.error().contains("positive finite"));
    }
}

#[test]
fn rejects_nan_weights_and_other_fp8_encodings() {
    for code in [0x7f, 0xff] {
        let fixture = Fixture::new();
        rewrite(&fixture.0.join("weights.safetensors"), |tensors| {
            let weight = tensors.iter_mut().find(|t| t.name == DENSE).unwrap();
            weight.data[0] = code;
        });
        assert!(fixture.error().contains("NaN"));
    }
    let fixture = Fixture::new();
    rewrite(&fixture.0.join("weights.safetensors"), |tensors| {
        let weight = tensors.iter_mut().find(|t| t.name == DENSE).unwrap();
        weight.dtype = Dtype::F8_E4M3FNUZ;
    });
    assert!(fixture.error().contains("unsupported FP8 encoding"));
}

#[test]
fn rejects_excluded_quantized_weights_and_respects_path_boundaries() {
    let fixture = Fixture::new();
    fixture.config(|config| {
        config["quantization_config"]["modules_to_not_convert"] =
            json!(["language_model.layers.0.mlp"]);
    });
    assert!(fixture.error().contains("excluded"));
    fixture.config(|config| {
        config["quantization_config"]["modules_to_not_convert"] =
            json!(["model.language_model.layers.00"]);
    });
    ModelCheckpoint::open(&fixture.0).unwrap();
}

#[test]
fn rejects_wrong_rank_and_duplicate_names_across_shards() {
    let fixture = Fixture::new();
    rewrite(&fixture.0.join("weights.safetensors"), |tensors| {
        let weight = tensors.iter_mut().find(|t| t.name == DENSE).unwrap();
        weight.shape = vec![weight.data.len()];
    });
    assert!(fixture.error().contains("matrix or expert bank"));

    let fixture = Fixture::new();
    let duplicate = read_tensors(&fixture.0.join("weights.safetensors"))
        .into_iter()
        .find(|t| t.name == DENSE)
        .unwrap();
    rewrite(&fixture.0.join("scales.safetensors"), |tensors| {
        tensors.push(duplicate)
    });
    assert!(fixture.error().contains("duplicate checkpoint tensor"));
}

#[test]
fn bounds_checks_dense_and_expert_indices() {
    let checkpoint = ModelCheckpoint::open(&reference_root()).unwrap();
    let dense = weight_view(&checkpoint, DENSE).unwrap();
    assert!(dense.value(1, 0, 0).is_err());
    assert!(dense.value(0, 129, 0).is_err());
    assert!(dense.value(0, 0, 257).is_err());
    let experts = weight_view(&checkpoint, EXPERTS).unwrap();
    assert!(experts.value(2, 0, 0).is_err());
}

#[test]
fn rejects_dequantization_overflow_and_truncated_shards() {
    let fixture = Fixture::new();
    rewrite(&fixture.0.join("scales.safetensors"), |tensors| {
        let scales = tensors
            .iter_mut()
            .find(|t| t.name.starts_with(DENSE))
            .unwrap();
        scales.data[..4].copy_from_slice(&f32::MAX.to_le_bytes());
    });
    let checkpoint = ModelCheckpoint::open(&fixture.0).unwrap();
    assert!(
        weight_view(&checkpoint, DENSE)
            .unwrap()
            .value(0, 0, 64)
            .is_err()
    );
    let path = fixture.0.join("weights.safetensors");
    let mut data = fs::read(&path).unwrap();
    data.pop();
    fs::write(path, data).unwrap();
    assert!(fixture.error().contains("safetensors"));
}

#[test]
fn checks_index_membership_and_cross_shard_assignment() {
    let fixture = Fixture::new();
    let mut weight_map = serde_json::Map::new();
    for filename in ["weights.safetensors", "scales.safetensors"] {
        for tensor in read_tensors(&fixture.0.join(filename)) {
            weight_map.insert(tensor.name, json!(filename));
        }
    }
    let path = fixture.0.join("model.safetensors.index.json");
    let save = |map: &serde_json::Map<String, Value>| {
        fs::write(
            &path,
            serde_json::to_vec(&json!({"weight_map": map})).unwrap(),
        )
        .unwrap();
    };
    save(&weight_map);
    ModelCheckpoint::open(&fixture.0).unwrap();
    weight_map.insert(DENSE.to_owned(), json!("scales.safetensors"));
    save(&weight_map);
    assert!(fixture.error().contains("wrong shard"));
    weight_map.insert(DENSE.to_owned(), json!("missing.safetensors"));
    save(&weight_map);
    assert!(fixture.error().contains("missing"));
    weight_map.insert(DENSE.to_owned(), json!("../weights.safetensors"));
    save(&weight_map);
    assert!(fixture.error().contains("invalid index shard"));
    weight_map.remove(DENSE);
    save(&weight_map);
    assert!(fixture.error().contains("missing from its index"));
}
