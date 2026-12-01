//! Complete-model equivalence for FP8 prefill and single-row kernel policies.
//!
//! The ordinary loader and decoder execute fixed token histories. Layer captures,
//! logits and all KV/GDN state are hashed before another step can overwrite them.
//! Models load serially, keeping the two 4B fixtures within the local VRAM budget.

use super::*;
use crate::test_support::tensor_capture::{self as capture, Value};
use crate::{
    CausalLanguageModel, Fp8DecodeKernel, Fp8PrefillKernel, LoadedModel, ModelDType,
};
use std::collections::BTreeMap;

/// Test-only access to the existing façade snapshot; production inference keeps
/// its ordinary public trait and ownership boundaries.
trait ObservedModel: CausalLanguageModel {
    fn state(&self) -> Vec<Tensor>;
}

impl ObservedModel for crate::Qwen3_5Model {
    fn state(&self) -> Vec<Tensor> {
        self.snapshot_current_state().unwrap()
    }
}
impl ObservedModel for crate::Qwen3_5MoeModel {
    fn state(&self) -> Vec<Tensor> {
        self.snapshot_current_state().unwrap()
    }
}

/// Canonical FP32 values and shapes compare both tensor and host observations.
/// This records data before scratch/state reuse, retaining no generated text.
fn fingerprint(value: Value) -> String {
    let (shape, values) = match value {
        Value::Tensor(t) => (
            t.dims().to_vec(),
            t.to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
        ),
        Value::Host { shape, values } => (shape, values),
    };
    let mut digest = Sha256::new();
    for dim in shape {
        digest.update((dim as u64).to_le_bytes());
    }
    for value in values {
        digest.update(value.to_bits().to_le_bytes());
    }
    format!("{:x}", digest.finalize())
}

/// Observes one normal model step, retaining numerical hashes and independently
/// checking the device-written kernel IDs. Receipt differences are not numerical
/// differences; every other observed layer boundary must match exactly.
fn step(
    model: &mut dyn ObservedModel,
    run: impl FnOnce(&mut dyn ObservedModel) -> Option<Tensor>,
    kernel: Fp8PrefillKernel,
) -> (BTreeMap<String, String>, usize, usize, usize) {
    capture::begin(None);
    let logits = run(model);
    let observed = capture::finish();
    let mut hashes = BTreeMap::new();
    let mut actual_tiled = 0;
    let mut actual_decode = 0;
    let mut actual_moe = 0;
    for (name, value) in observed {
        // Grouping replaces per-expert launches and their physical diagnostics.
        // Dedicated canonical stage gates compare every expert intermediate;
        // this model gate keeps shared layer/router/routed values and all state.
        let expert_diagnostic = name.split("expert-").skip(1).any(|tail| {
            tail.split('-').next().is_some_and(|id| {
                !id.is_empty() && id.chars().all(|c| c.is_ascii_digit())
            })
        });
        if name.ends_with("fp8-moe-kernels") {
            actual_moe += 1;
            continue;
        }
        if expert_diagnostic || name.contains("fp8-moe-grouped-") {
            continue;
        }
        if name.ends_with("fp8-prefill-kernels") {
            let Value::Host { values, .. } = value else {
                panic!("invalid receipt")
            };
            for row in values.chunks_exact(2) {
                let expected = if kernel == Fp8PrefillKernel::Auto {
                    // Linear's bridge checks the device receipt against its
                    // resolved N/K/row policy. This outer model observation
                    // counts exact compiled launches independently of numerics.
                    assert!(Fp8PrefillKernel::is_compiled_id(row[1] as i32));
                    row[1] as u32
                } else {
                    kernel.effective(row[0] as usize).id() as u32
                };
                assert_eq!(row[1] as u32, expected);
                actual_tiled += usize::from(expected != 0);
            }
        } else if name.ends_with("fp8-decode-kernels") {
            let Value::Host { values, .. } = value else {
                panic!("invalid decode receipt")
            };
            assert!(values.len().is_multiple_of(4));
            for row in values.chunks_exact(4) {
                assert_eq!(row[0], 1.);
                assert!(matches!(row[3] as u32, 18..=20));
                actual_decode += 1;
            }
        } else {
            hashes.insert(name, fingerprint(value));
        }
    }
    if let Some(logits) = logits {
        hashes.insert("logits".to_owned(), fingerprint(Value::Tensor(logits)));
    }
    for (index, tensor) in model.state().into_iter().enumerate() {
        hashes.insert(format!("state-{index}"), fingerprint(Value::Tensor(tensor)));
    }
    (hashes, actual_tiled, actual_decode, actual_moe)
}

/// Checks short/full/tail chunks, cached continuations and A/B/A reset. Each
/// family runs the same token histories for all kernel choices, with the baseline
/// completing first. This preserves existing cross-engine/quality contracts by
/// proving the optimization changes no observed model value.
#[test]
#[ignore = "requires explicit paired-model workload, report path and CUDA GPU 0"]
fn fp8_prefill_models_preserve_every_layer_logits_and_complete_state() {
    let input = PathBuf::from(std::env::var("TAU_FP8_PREFILL_MODEL_WORKLOAD").unwrap());
    let workload: serde_json::Value =
        serde_json::from_slice(&std::fs::read(input).unwrap()).unwrap();
    let device = Device::new_cuda(0).unwrap();
    let mut reports = Vec::new();
    for family in workload["families"].as_array().unwrap() {
        let mut baseline = Vec::new();
        let mut profiles = vec![(
            Some(Fp8PrefillKernel::Baseline),
            Some(Fp8DecodeKernel::Baseline),
            None,
        )];
        profiles.extend(
            super::prefill::selected_kernels()
                .into_iter()
                .filter(|p| *p != Fp8PrefillKernel::Baseline)
                .map(|p| (Some(p), Some(Fp8DecodeKernel::Baseline), None)),
        );
        if let Ok(value) = std::env::var("TAU_FP8_DECODE_PROFILES") {
            profiles.extend(
                value
                    .split(';')
                    .map(|s| s.parse::<Fp8DecodeKernel>().unwrap())
                    .filter(|p| *p != Fp8DecodeKernel::Baseline)
                    .map(|p| (Some(Fp8PrefillKernel::default()), Some(p), None)),
            );
        }
        if family["name"] == "moe" {
            for kernel in [
                crate::Fp8MoeKernel::Grouped32,
                crate::Fp8MoeKernel::Grouped64,
                crate::Fp8MoeKernel::Grouped128,
            ] {
                profiles.push((
                    Some(Fp8PrefillKernel::default()),
                    Some(Fp8DecodeKernel::Auto),
                    Some(kernel),
                ));
            }
        }
        profiles.push((None, None, None));
        for (profile_index, (requested, requested_decode, requested_moe)) in
            profiles.into_iter().enumerate()
        {
            let kernel = requested.unwrap_or_default();
            let root = std::path::Path::new(family["model"].as_str().unwrap());
            let mut options = crate::ModelLoadOptions::new();
            if family["name"] == "moe" && requested.is_some() {
                let kernel = requested_moe.unwrap_or(crate::Fp8MoeKernel::Reference);
                options = options.with_fp8_moe_config(crate::Fp8MoeConfig {
                    prefill: kernel,
                    decode: kernel,
                });
            }
            if let Some(kernel) = requested {
                options = options.with_fp8_prefill_kernel(kernel);
            }
            if let Some(kernel) = requested_decode {
                options = options.with_fp8_decode_kernel(kernel);
            }
            let mut model: Box<dyn ObservedModel> =
                match crate::load_model_with_options(
                    root,
                    &device,
                    ModelDType::FP8,
                    options,
                )
                .unwrap()
                {
                    LoadedModel::Qwen3_5(m) => Box::new(m.model),
                    LoadedModel::Qwen3_5Moe(m) => Box::new(m.model),
                    _ => panic!("expected a hybrid FP8 development model"),
                };
            let mut cases = Vec::new();
            let mut tiled_calls = 0;
            let mut decode_calls = 0;
            let mut moe_calls = 0;
            for case in family["cases"].as_array().unwrap() {
                model.clear_kv_cache();
                model.reserve_kv_cache(4096).unwrap();
                let ids = case["input_ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect::<Vec<_>>();
                let mut observed = Vec::new();
                for (index, chunk) in ids.chunks(256).enumerate() {
                    let input =
                        Tensor::new(chunk, &device).unwrap().unsqueeze(0).unwrap();
                    let (hashes, calls, decoded, grouped_moe) = step(
                        model.as_mut(),
                        |model| {
                            model
                                .forward_prefill_chunk(
                                    &input,
                                    index * 256,
                                    chunk.len() == 256,
                                    index * 256 + chunk.len() == ids.len(),
                                )
                                .unwrap()
                        },
                        kernel,
                    );
                    observed.push(hashes);
                    tiled_calls += calls;
                    decode_calls += decoded;
                    moe_calls += grouped_moe;
                }
                for (index, token) in case["continuation_ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .enumerate()
                {
                    let (hashes, calls, decoded, grouped_moe) = step(
                        model.as_mut(),
                        |model| {
                            Some(
                                model
                                    .forward_decode_token(
                                        token.as_u64().unwrap() as u32,
                                        ids.len() + index,
                                        &device,
                                    )
                                    .unwrap(),
                            )
                        },
                        kernel,
                    );
                    assert_eq!(calls, 0, "decode unexpectedly used a prefill tile");
                    if requested_decode == Some(Fp8DecodeKernel::Baseline) {
                        assert_eq!(decoded, 0, "explicit baseline was not retained");
                    }
                    decode_calls += decoded;
                    moe_calls += grouped_moe;
                    observed.push(hashes);
                }
                cases.push(observed);
            }
            assert_eq!(cases[0], cases[2], "A/B/A reset changed state or outputs");
            if requested_moe.is_some() {
                assert!(moe_calls > 0, "grouped FP8 MoE did not execute");
            }
            if profile_index == 0 {
                assert!(baseline.is_empty());
                baseline = cases.clone();
            } else {
                assert!(!baseline.is_empty(), "baseline must run first");
                assert_eq!(cases, baseline, "{kernel}: layer/logit/state drift");
                if requested.is_some_and(|p| p != Fp8PrefillKernel::Baseline) {
                    assert!(tiled_calls > 0, "prefill candidate did not execute");
                }
                if requested_decode.is_some_and(|p| {
                    !matches!(p, Fp8DecodeKernel::Baseline | Fp8DecodeKernel::Auto)
                }) {
                    assert!(decode_calls > 0, "decode candidate did not execute");
                }
            }
            reports.push(serde_json::json!({"family": family["name"],
                "kernel": kernel.to_string(), "uses_default": requested.is_none(),
                "decode": requested_decode.unwrap_or_default().to_string(),
                "moe": requested_moe.map(|k| k.to_string()),
                "decode_calls": decode_calls,
                "moe_calls": moe_calls,
                "cases": cases.len(),
                "observed_boundaries": cases.iter().flatten().map(|x| x.len())
                    .sum::<usize>(), "tiled_calls": tiled_calls, "passed": true}));
            drop(model);
            device.synchronize().unwrap();
        }
    }
    let path = PathBuf::from(std::env::var("TAU_FP8_PREFILL_MODEL_REPORT").unwrap());
    assert!(!path.exists());
    std::fs::write(path, serde_json::to_vec_pretty(&reports).unwrap()).unwrap();
}
