//! Read the frozen trained development artifact without model/GPU allocation.
//! Python's conversion manifest supplies full payload hashes and SGLang scalar
//! goldens; the Rust reader independently validates and decodes those files.

use super::*;
use std::collections::BTreeMap;

#[derive(serde::Deserialize)]
struct Freeze {
    quantized_matrices: usize,
    output_payload_bytes: usize,
    tensors: BTreeMap<String, FrozenTensor>,
}

#[derive(serde::Deserialize)]
struct FrozenTensor {
    dtype: String,
    shape: Vec<usize>,
    bytes: usize,
    sha256: String,
    #[serde(default)]
    samples: Vec<Sample>,
}

#[derive(serde::Deserialize)]
struct Sample {
    index: usize,
    f32_bits: u32,
}

/// Exercises every real development payload and frozen SGLang scalar sample.
/// This is a storage gate for the next FP8 milestone, independent of serving,
/// native W8A8 projections and model-level quality acceptance.
#[test]
#[ignore = "reads the frozen local Qwen3.5-4B FP8 development checkpoint on CPU"]
fn reads_frozen_qwen3_5_4b_fp8_development_checkpoint() {
    let root = std::env::var("TAU_FP8_DEV_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").expect("HOME is not set"))
                .join("work/models/Qwen3.5-4B-FP8-Dev")
        });
    let freeze: Freeze =
        serde_json::from_slice(&fs::read(root.join("fp8_freeze.json")).unwrap())
            .unwrap();
    let checkpoint = ModelCheckpoint::open(&root).unwrap();
    assert_eq!(freeze.quantized_matrices, 200);
    assert_eq!(fp8_names(&checkpoint).count(), freeze.quantized_matrices);
    let count = checkpoint
        .shards()
        .iter()
        .map(|s| s.tensor_count())
        .sum::<usize>();
    assert_eq!(count, freeze.tensors.len());
    let mut total_bytes = 0;
    let mut samples = 0;
    for (name, expected) in &freeze.tensors {
        let tensor = checkpoint.tensor(name).unwrap();
        assert_eq!(tensor.info().dtype(), expected.dtype, "dtype: {name}");
        assert_eq!(tensor.info().shape(), expected.shape, "shape: {name}");
        assert_eq!(tensor.data().len(), expected.bytes, "size: {name}");
        assert_eq!(
            format!("{:x}", Sha256::digest(tensor.data())),
            expected.sha256,
            "payload: {name}"
        );
        total_bytes += tensor.data().len();
        if !expected.samples.is_empty() {
            let weight = weight_view(&checkpoint, name).unwrap();
            let columns = expected.shape[1];
            for sample in &expected.samples {
                let actual = weight
                    .value(0, sample.index / columns, sample.index % columns)
                    .unwrap();
                assert_eq!(
                    actual.to_bits(),
                    sample.f32_bits,
                    "SGLang decoding: {name}[{}]",
                    sample.index
                );
                samples += 1;
            }
        }
    }
    assert_eq!(total_bytes, freeze.output_payload_bytes);
    assert!(
        samples >= 1000,
        "missing expected trained-weight observations"
    );
    println!(
        "Frozen FP8 dev: {count} tensors, {} matrices, {samples} decoded \
              samples, {total_bytes} payload bytes verified without GPU allocation.",
        freeze.quantized_matrices
    );
}
