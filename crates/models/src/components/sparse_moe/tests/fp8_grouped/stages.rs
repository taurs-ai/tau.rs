//! Canonical intermediate gates for grouped FP8, independent of scheduling.
//! The original expert loop supplies per-expert observations; candidates expose
//! their computed buffers and actual per-expert CTA coverage, not a recomputation.
use super::*;
use crate::test_support::tensor_capture::{self as capture, Value};
use std::collections::BTreeMap;

/// Read all numerical bits, preserving FP32 down accumulators before weighting.
fn values(value: &Value) -> Vec<f32> {
    match value {
        Value::Host { values, .. } => values.clone(),
        Value::Tensor(t) => t
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap(),
    }
}

/// Project expert-major reference rows into canonical token/rank positions.
/// Metadata identity and every gate/activation/down value are checked exactly.
fn compare(block: &SparseMoeBlock, input: &Tensor, decode: bool) {
    let t = input.dim(1).unwrap();
    let h = input.dim(2).unwrap();
    let i = block.experts.packed_weights().unwrap().0.dim(1).unwrap() / 2;
    capture::begin(None);
    let expected = block
        .forward_phase(input, Execution::ReferencePrefill)
        .unwrap();
    let observed = capture::finish();
    let ids = values(&observed["ids"]);
    let mut canonical = BTreeMap::new();
    canonical.insert("ids", ids.clone());
    canonical.insert("weights", values(&observed["weights"]));
    for (stage, width) in [
        ("gate_up", 2 * i),
        ("activation", i),
        ("down", h),
        ("weighted_down", h),
    ] {
        let mut result = vec![0f32; t * 8 * width];
        let mut seen = vec![false; t * 8];
        for expert in 0..256 {
            let Some(tokens) = observed.get(&format!("expert-{expert}-tokens")) else {
                continue;
            };
            let rows = values(tokens);
            let data = values(&observed[&format!("expert-{expert}-{stage}")]);
            assert_eq!(data.len(), rows.len() * width);
            for (physical, token) in rows.iter().enumerate() {
                let token = *token as usize;
                let rank = (0..8)
                    .find(|r| ids[token * 8 + r] == expert as f32)
                    .unwrap();
                let slot = token * 8 + rank;
                assert!(!std::mem::replace(&mut seen[slot], true));
                result[slot * width..(slot + 1) * width]
                    .copy_from_slice(&data[physical * width..(physical + 1) * width]);
            }
        }
        assert!(seen.iter().all(|v| *v));
        canonical.insert(stage, result);
    }
    let actual = block
        .forward_phase(
            input,
            if decode {
                Execution::Decode
            } else {
                Execution::GroupedPrefill
            },
        )
        .unwrap();
    assert_eq!(fingerprint(&actual), fingerprint(&expected));
    let snapshot = block
        .fp8_runner
        .as_ref()
        .unwrap()
        .snapshot(t, decode)
        .unwrap();
    for (name, expected) in canonical {
        let actual = values(&snapshot[name]);
        assert_eq!(actual.len(), expected.len(), "{name}");
        for (index, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{name} at {index}: {a} vs {b}");
        }
    }
}

/// Every encoded expert and both scale axes contribute to this route-skew sweep.
/// Exact intermediate checks distinguish dispatch mistakes from final cancellation.
#[test]
fn grouped_fp8_moe_preserves_all_expert_intermediates() {
    let device = Device::new_cuda(0).unwrap();
    for profile in [
        crate::Fp8MoeKernel::Grouped32,
        crate::Fp8MoeKernel::Grouped64,
        crate::Fp8MoeKernel::Grouped128,
    ] {
        let block = synthetic_block(
            &device,
            Some(crate::Fp8MoeConfig {
                prefill: profile,
                decode: profile,
            }),
        );
        for (tokens, offset) in [(1, 0), (17, 129), (257, 11), (1, 255)] {
            let x = input(&device, tokens, offset);
            compare(&block, &x, false);
            if tokens == 1 {
                compare(&block, &x, true);
            }
        }
    }
}

/// Replay actual trained activation rows from the immutable SGLang block corpus
/// through each layer's original packed FP8 bank. Independent synthetic cases
/// cover all experts; these real rows cover trained dynamic ranges and scales.
#[test]
#[ignore = "requires FP8 model, trained input workload and explicit report path"]
fn trained_grouped_fp8_moe_preserves_every_stage() {
    let root = PathBuf::from(std::env::var("TAU_FP8_MOE_MODEL").unwrap());
    let workload: serde_json::Value = serde_json::from_slice(
        &std::fs::read(std::env::var("TAU_FP8_MOE_WORKLOAD").unwrap()).unwrap(),
    )
    .unwrap();
    let output = PathBuf::from(std::env::var("TAU_FP8_MOE_REPORT").unwrap());
    assert!(!output.exists());
    let (device, cfg, vb) = super::super::prefill::load_fixture(&root);
    let mut rows = Vec::new();
    for layer in 0..4 {
        let entries = workload["entries"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|e| e["layer"] == layer && e["kind"] == "natural")
            .collect::<Vec<_>>();
        assert!(!entries.is_empty());
        for profile in [
            crate::Fp8MoeKernel::Grouped32,
            crate::Fp8MoeKernel::Grouped64,
            crate::Fp8MoeKernel::Grouped128,
        ] {
            let options = crate::ModelLoadOptions::default()
                .with_model_dtype(crate::ModelDType::FP8)
                .with_fp8_prefill_kernel(crate::Fp8PrefillKernel::Baseline)
                .with_fp8_moe_config(crate::Fp8MoeConfig {
                    prefill: profile,
                    decode: profile,
                });
            let block = SparseMoeBlock::new(
                &cfg,
                options,
                vb.pp(format!("model.language_model.layers.{layer}.mlp")),
            )
            .unwrap();
            for entry in [
                entries[0],
                *entries
                    .iter()
                    .max_by_key(|e| e["tokens"].as_u64().unwrap())
                    .unwrap(),
            ] {
                let t = entry["tokens"].as_u64().unwrap() as usize;
                let bytes = std::fs::read(entry["input"].as_str().unwrap()).unwrap();
                assert_eq!(bytes.len(), t * cfg.hidden_size * 4);
                let values = bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect::<Vec<_>>();
                let x = Tensor::from_vec(values, (1, t, cfg.hidden_size), &device)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                compare(&block, &x, false);
                compare(
                    &block,
                    &x.narrow(1, t - 1, 1).unwrap().contiguous().unwrap(),
                    true,
                );
                rows.push(serde_json::json!({"layer":layer,"id":entry["id"],
                    "tokens":t,"profile":profile.to_string(),"passed":true}));
            }
        }
    }
    std::fs::write(output, serde_json::to_vec_pretty(&rows).unwrap()).unwrap();
}
