//! Check the shared storage boundary before changing runtime construction.

use super::ModelCheckpoint;
use candle::{DType, Device};
use half::bf16;
use safetensors::tensor::{Dtype, TensorView};
use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

struct Fixture(PathBuf);

impl Fixture {
    /// Makes a disposable checkpoint with a real shard and minimal model metadata.
    fn new(dtype: Dtype) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "tau-checkpoint-{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        fs::write(
            root.join("config.json"),
            serde_json::to_vec(&json!({
                "architectures": ["Qwen3ForCausalLM"],
                "model_type": "qwen3",
                "torch_dtype": if dtype == Dtype::BF16 { "bfloat16" }
                               else { "float32" },
            }))
            .unwrap(),
        )
        .unwrap();
        let fixture = Self(root);
        fixture.write(dtype, &[1., -2., 3., 4.]);
        fixture
    }

    /// Writes a fresh inode so a retained mmap never observes a modified payload.
    fn write(&self, dtype: Dtype, values: &[f32]) {
        let bytes = if dtype == Dtype::BF16 {
            values
                .iter()
                .flat_map(|v| bf16::from_f32(*v).to_bits().to_le_bytes())
                .collect::<Vec<_>>()
        } else {
            values.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let view = TensorView::new(dtype, vec![2, 2], &bytes).unwrap();
        safetensors::serialize_to_file(
            [("weight", view)],
            None,
            &self.0.join("model.safetensors"),
        )
        .unwrap();
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn f32_and_bf16_construction_reads_the_validated_map_without_reopening_files() {
    for storage in [Dtype::F32, Dtype::BF16] {
        let fixture = Fixture::new(storage);
        let checkpoint = ModelCheckpoint::open(&fixture.0).unwrap();
        fs::rename(
            fixture.0.join("model.safetensors"),
            fixture.0.join("retained-map.safetensors"),
        )
        .unwrap();
        fixture.write(storage, &[9.; 4]);
        let tensor = checkpoint
            .var_builder(DType::F32, &Device::Cpu)
            .get((2, 2), "weight")
            .unwrap();
        drop(checkpoint);
        assert_eq!(
            tensor.to_vec2::<f32>().unwrap(),
            vec![vec![1., -2.], vec![3., 4.]]
        );
    }
}

#[test]
fn f32_and_bf16_opening_rejects_duplicate_names_and_incorrect_indexes() {
    for storage in [Dtype::F32, Dtype::BF16] {
        let fixture = Fixture::new(storage);
        fs::copy(
            fixture.0.join("model.safetensors"),
            fixture.0.join("duplicate.safetensors"),
        )
        .unwrap();
        let error = ModelCheckpoint::open(&fixture.0).err().unwrap();
        assert!(error.to_string().contains("duplicate checkpoint tensor"));
        fs::remove_file(fixture.0.join("duplicate.safetensors")).unwrap();
        fs::write(
            fixture.0.join("model.safetensors.index.json"),
            r#"{"weight_map":{"weight":"missing.safetensors"}}"#,
        )
        .unwrap();
        assert!(ModelCheckpoint::open(&fixture.0).is_err());
    }
}

#[test]
fn fp8_uses_the_same_mapped_backend_and_preserves_native_payload_bytes() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("src/loader/checkpoint/fp8/fixtures/sglang_storage");
    let checkpoint = ModelCheckpoint::open(&root).unwrap();
    let name = checkpoint
        .names()
        .find(|name| {
            checkpoint.tensor(name).unwrap().info().weight_dtype()
                == Some(crate::WeightDType::Fp8E4M3)
        })
        .unwrap();
    let source = checkpoint.tensor(name).unwrap();
    let tensor = checkpoint
        .var_builder(DType::BF16, &Device::Cpu)
        .to_dtype(DType::F8E4M3)
        .get(source.info().shape(), name)
        .unwrap();
    let bytes = tensor
        .flatten_all()
        .unwrap()
        .to_vec1::<float8::F8E4M3>()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect::<Vec<_>>();
    assert_eq!(bytes, source.data());
}

#[test]
fn native_source_dtype_and_requested_shape_remain_explicit() {
    let fixture = Fixture::new(Dtype::BF16);
    let checkpoint = ModelCheckpoint::open(&fixture.0).unwrap();
    let vb = checkpoint.var_builder(DType::BF16, &Device::Cpu);
    assert_eq!(vb.get((2, 2), "weight").unwrap().dtype(), DType::BF16);
    assert!(vb.get((4, 1), "weight").is_err());
    assert!(!vb.contains_tensor("missing"));
}
