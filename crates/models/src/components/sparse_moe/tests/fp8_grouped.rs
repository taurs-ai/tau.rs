//! Frozen expert-loop controls established before grouped FP8 implementation.
//! Grouping batches independent experts' GEMMs; it does not imply that the whole
//! MoE block is fused into one CUDA kernel. Numerical and slot semantics gate it.

use super::*;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
mod stages;

/// Supplies native encoded banks with distinct expert/block scales. Identity
/// routing and changing input rows exercise every expert, ties and skewed loads.
fn synthetic_block(
    device: &Device,
    selection: Option<crate::Fp8MoeConfig>,
) -> SparseMoeBlock {
    let h = 256;
    let i = 256;
    let tensor = |data: Vec<f32>, shape: &[usize], dtype| {
        if dtype == DType::F8E4M3 {
            return Tensor::from_vec(
                data.into_iter()
                    .map(float8::F8E4M3::from_f32)
                    .collect::<Vec<_>>(),
                shape,
                device,
            )
            .unwrap();
        }
        Tensor::from_vec(data, shape, device)
            .unwrap()
            .to_dtype(dtype)
            .unwrap()
    };
    let bank = |n: usize, k: usize, seed| {
        tensor(
            (0..256 * n * k)
                .map(|x| (((x * 17 + x / (n * k) + seed) % 31) as f32 - 15.) / 8.)
                .collect(),
            &[256, n, k],
            DType::F8E4M3,
        )
    };
    let scales = |n: usize, k: usize, seed| {
        tensor(
            (0..256 * n.div_ceil(128) * (k / 128))
                .map(|x| (1. + ((x * 7 + seed) % 13) as f32) / 1024.)
                .collect(),
            &[256, n.div_ceil(128), k / 128],
            DType::F32,
        )
    };
    let tensors = HashMap::from([
        (
            "gate.weight".to_owned(),
            Tensor::eye(h, DType::BF16, device).unwrap(),
        ),
        ("experts.gate_up_proj".to_owned(), bank(2 * i, h, 1)),
        ("experts.down_proj".to_owned(), bank(h, i, 3)),
        (
            "experts.gate_up_proj_scale_inv".to_owned(),
            scales(2 * i, h, 1),
        ),
        ("experts.down_proj_scale_inv".to_owned(), scales(h, i, 3)),
    ]);
    let config = SparseMoeConfig {
        hidden_size: h,
        expert_intermediate_size: i,
        expert_activation: Activation::Silu,
        num_experts: 256,
        experts_per_token: 8,
        router_bias: false,
        router_score_function: RouterScoreFunction::Softmax,
        normalize_selected_weights: true,
        shared_expert: None,
        weight_layout: SparseMoeWeightLayout::Packed,
    };
    let mut options = crate::ModelLoadOptions::default()
        .with_model_dtype(crate::ModelDType::FP8)
        .with_fp8_prefill_kernel(crate::Fp8PrefillKernel::Baseline);
    if let Some(config) = selection {
        options = options.with_fp8_moe_config(config);
    }
    SparseMoeBlock::new(
        &config,
        options,
        VarBuilder::from_tensors(tensors, DType::BF16, device),
    )
    .unwrap()
}

/// Returns fixed histories with exact zero groups and nonuniform token rows.
fn input(device: &Device, tokens: usize, offset: usize) -> Tensor {
    let mut values = vec![0f32; tokens * 256];
    for token in 0..tokens {
        values[token * 256 + (token + offset) % 256] = 4.;
        values[token * 256 + (token * 7 + offset + 129) % 256] += 0.125;
    }
    Tensor::from_vec(values, (1, tokens, 256), device)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap()
}

/// Hash stored numerical bits rather than tolerating a changed reference path.
fn fingerprint(tensor: &Tensor) -> String {
    let mut digest = Sha256::new();
    for value in tensor
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
    {
        digest.update(value.to_bits().to_le_bytes());
    }
    format!("{:x}", digest.finalize())
}

/// Explicit freezing refuses existing destinations. The immutable expert loop,
/// already gated by SGLang/FP64 projection fixtures, supplies these block digests
/// before grouped kernels exist. Later candidates must consume, never refresh it.
#[test]
#[ignore = "requires explicit new baseline report path and CUDA GPU 0"]
fn freeze_fp8_moe_reference_before_grouped_kernels() {
    let path = PathBuf::from(std::env::var("TAU_FP8_MOE_FREEZE").unwrap());
    assert!(!path.exists());
    let device = Device::new_cuda(0).unwrap();
    let block = synthetic_block(&device, None);
    let mut rows = Vec::new();
    for (tokens, offset) in [(1, 0), (257, 11), (1, 0), (15, 0), (16, 129), (17, 255)] {
        let input = input(&device, tokens, offset);
        let output = block
            .forward_phase(&input, Execution::ReferencePrefill)
            .unwrap();
        rows.push(serde_json::json!({"tokens": tokens,"offset": offset,
            "sha256": fingerprint(&output)}));
    }
    assert_eq!(rows[0], rows[2]);
    std::fs::write(path, serde_json::to_vec_pretty(&rows).unwrap()).unwrap();
}

/// Every profile must execute and match both the frozen pre-implementation
/// digest and the retained expert loop. Growing then reusing scratch must not
/// overwrite a retained output or change a later short/decode request.
#[test]
#[ignore = "requires TAU_FP8_MOE_BASELINE and CUDA GPU 0"]
fn grouped_fp8_moe_preserves_frozen_outputs_and_dynamic_routes() {
    use crate::test_support::tensor_capture as capture;
    let baseline: Vec<serde_json::Value> = serde_json::from_slice(
        &std::fs::read(std::env::var("TAU_FP8_MOE_BASELINE").unwrap()).unwrap(),
    )
    .unwrap();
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
        assert!(block.fp8_runner.is_some());
        assert!(block.fused_moe_runner.is_none());
        let mut retained: Option<(Tensor, String)> = None;
        let mut prior = None;
        for case in &baseline {
            let tokens = case["tokens"].as_u64().unwrap() as usize;
            let x = input(&device, tokens, case["offset"].as_u64().unwrap() as usize);
            let expected = block
                .forward_phase(&x, Execution::ReferencePrefill)
                .unwrap();
            assert_eq!(fingerprint(&expected), case["sha256"].as_str().unwrap());
            for decode in [false, true] {
                if decode && tokens != 1 {
                    continue;
                }
                capture::begin(None);
                let actual = block
                    .forward_phase(
                        &x,
                        if decode {
                            Execution::Decode
                        } else {
                            Execution::GroupedPrefill
                        },
                    )
                    .unwrap();
                let mut observed = capture::finish();
                assert_eq!(fingerprint(&actual), fingerprint(&expected));
                let capture::Value::Host { values, .. } =
                    observed.remove("fp8-moe-kernels").unwrap()
                else {
                    panic!()
                };
                assert_eq!(values[3] as i32, profile as i32);
                assert_eq!(values[9] as i32, profile as i32);
                assert_eq!(values[4], f32::from(u8::from(decode)));
                if !decode {
                    let info = block.fp8_runner.as_ref().unwrap().workspace_info(false);
                    if let Some((old_tokens, old_capacity, old_bytes, old_pointer)) =
                        prior
                        && tokens <= old_tokens
                    {
                        assert_eq!(
                            info,
                            Some((old_tokens, old_capacity, old_bytes, old_pointer))
                        );
                    }
                    prior = info;
                }
                if let Some((tensor, hash)) = &retained {
                    assert_eq!(
                        &fingerprint(tensor),
                        hash,
                        "retained output overwritten"
                    );
                } else {
                    retained = Some((actual.clone(), fingerprint(&actual)));
                }
            }
        }
    }
}

/// Invalid rows must reach the normal invalid-logit gate without reading an
/// invalid expert ID or stale contribution slot. CUDA tools exercise this case.
#[test]
fn grouped_fp8_moe_propagates_invalid_routing_without_unsafe_indices() {
    let device = Device::new_cuda(0).unwrap();
    let block = synthetic_block(
        &device,
        Some(crate::Fp8MoeConfig {
            prefill: crate::Fp8MoeKernel::Grouped64,
            decode: crate::Fp8MoeKernel::Grouped64,
        }),
    );
    assert!(
        block
            .forward_phase(&input(&device, 2, 0), Execution::Decode)
            .is_err(),
        "explicit grouped decode silently fell back for multiple token rows"
    );
    let x = Tensor::full(f32::NAN, (1, 1, 256), &device)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    for phase in [Execution::GroupedPrefill, Execution::Decode] {
        let out = block
            .forward_phase(&x, phase)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(out.iter().all(|v| v.is_nan()));
    }
}

/// The prepared routed region owns fixed output/scratch independently from
/// eager execution. Changing input and top-k routes in one graph must agree with
/// the original expert loop, with no device allocation nodes during capture.
#[test]
fn prepared_fp8_moe_replays_changing_routes_without_allocations() {
    use crate::components::{CapturedGraph, PreparedProgram};
    // SAFETY: All tensors and graph updates stay on this private stream/thread.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let block = synthetic_block(
        &device,
        Some(crate::Fp8MoeConfig {
            prefill: crate::Fp8MoeKernel::Grouped64,
            decode: crate::Fp8MoeKernel::Grouped64,
        }),
    );
    let input_var = candle::Var::zeros((1, 256), DType::BF16, &device).unwrap();
    let logits_var = candle::Var::zeros((1, 256), DType::BF16, &device).unwrap();
    let mut program = PreparedProgram::new(&device).unwrap();
    let output = block
        .fp8_runner
        .as_ref()
        .unwrap()
        .prepare(&mut program, &input_var, &logits_var)
        .unwrap();
    program.run().unwrap();
    device.synchronize().unwrap();
    // SAFETY: The program retains every packet allocation through graph replay;
    // input updates and output readbacks are serialized on the same stream.
    let mut graph =
        unsafe { CapturedGraph::capture(&device, || program.run()) }.unwrap();
    assert_eq!(graph.allocation_nodes().unwrap(), 0);
    let mut hashes = Vec::new();
    for offset in [0, 129, 255, 11, 0] {
        let x = input(&device, 1, offset).squeeze(0).unwrap();
        input_var.set(&x).unwrap();
        logits_var.set(&x).unwrap();
        graph.replay().unwrap();
        let actual = fingerprint(&output);
        let plan = block.router.reference_plan(&logits_var).unwrap();
        let expected = block.experts.forward_reference(&input_var, &plan).unwrap();
        assert_eq!(actual, fingerprint(&expected));
        program.run().unwrap();
        assert_eq!(actual, fingerprint(&output));
        hashes.push(actual);
    }
    assert_eq!(hashes.first(), hashes.last());
}
