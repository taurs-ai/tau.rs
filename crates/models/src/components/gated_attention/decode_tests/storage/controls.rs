//! Frozen real decode boundaries, actual-path receipts and independent references.

use super::*;
use crate::components::gated_attention::cuda::decode_storage::{
    AttentionControlScope, PreparedDecodeAttention, selected, selected_profile,
};
use std::{collections::BTreeMap, path::PathBuf};
use tau_cuda_kernels::DecodeAttentionExecution as Mode;

/// Records actual fused stages only after proving observed output matches the
/// pre-edit trained contexts. Candidate checking reads these immutable files and
/// requires every intermediate bit to match; it cannot refresh the reference.
#[test]
#[ignore = "requires frozen trained decode operands, stage evidence and CUDA 0"]
fn decode_attention_replays_frozen_stages_and_independent_math() {
    let _scope = AttentionControlScope::from_environment().unwrap();
    let mode = selected().unwrap_or(Mode::ObservedFused);
    let record = std::env::var_os("TAU_DECODE_ATTENTION_STAGE_RECORD").is_some();
    let input = PathBuf::from(std::env::var("TAU_DECODE_ATTENTION_OPERANDS").unwrap());
    let output = PathBuf::from(std::env::var("TAU_DECODE_ATTENTION_STAGES").unwrap());
    if record {
        assert_eq!(
            mode,
            Mode::ObservedFused,
            "only retained fused stages are golden"
        );
        std::fs::create_dir(&output).unwrap();
    }
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(input.join("manifest.json")).unwrap())
            .unwrap();
    // SAFETY: This test owns every input, buffer and graph on one private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let mut checked = Vec::new();
    for case in manifest["cases"].as_array().unwrap() {
        let prefix = case["prefix"].as_u64().unwrap();
        let step = case["step"].as_u64().unwrap();
        let tensors = candle::safetensors::load(
            input.join(format!("p{prefix}-s{step}.safetensors")),
            &device,
        )
        .unwrap();
        for layer in manifest["layers"].as_array().unwrap() {
            let layer = layer.as_u64().unwrap();
            let get = |name| &tensors[&format!("layer-{layer}-attention-{name}")];
            let query = get("query");
            let source_key = get("key");
            let source_value = get("value");
            let (heads, kv_heads, length, dim) = (
                query.dim(1).unwrap(),
                source_key.dim(1).unwrap(),
                source_key.dim(2).unwrap(),
                query.dim(3).unwrap(),
            );
            let capacity = 8192;
            let cache = || {
                Tensor::full(f32::NAN, (1, kv_heads, capacity, dim), &device)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap()
            };
            let (key, value) = (cache(), cache());
            key.slice_set(source_key, 2, 0).unwrap();
            value.slice_set(source_value, 2, 0).unwrap();
            let metadata = Tensor::new(&[0u32, length as u32 - 1], &device).unwrap();
            let mut program = PreparedProgram::new(&device).unwrap();
            let control = PreparedDecodeAttention::with_profile(
                &mut program,
                query,
                &key,
                &value,
                &metadata,
                heads,
                kv_heads,
                dim,
                capacity,
                false,
                mode,
                true,
                selected_profile(),
            )
            .unwrap();
            assert_eq!(control.workspace_bytes(), heads * capacity * 4);
            program.run().unwrap();
            assert_eq!(
                bits(&control.context),
                bits(get("context")),
                "pre-edit context p{prefix} s{step} layer {layer}"
            );
            let observed = control.tensors(length).unwrap();
            let path = output.join(format!("p{prefix}-s{step}-l{layer}.safetensors"));
            if record {
                assert!(!path.exists());
                let saved = observed
                    .iter()
                    .map(|(name, tensor)| (name.clone(), tensor.clone()))
                    .collect::<std::collections::HashMap<_, _>>();
                candle::safetensors::save(&saved, &path).unwrap();
            } else {
                let frozen = candle::safetensors::load(path, &device).unwrap();
                for (name, tensor) in &observed {
                    assert_eq!(tensor.dtype(), frozen[name].dtype());
                    assert_eq!(tensor.dims(), frozen[name].dims());
                    assert_eq!(
                        bits(tensor),
                        bits(&frozen[name]),
                        "{name}: p{prefix} s{step} layer {layer}"
                    );
                }
            }
            let reference_error =
                independent_math(query, source_key, source_value, &observed);
            let frozen_bits = observed
                .iter()
                .map(|(name, tensor)| (name.clone(), bits(tensor)))
                .collect::<BTreeMap<_, _>>();
            device.synchronize().unwrap();
            // SAFETY: All input/stage/diagnostic buffers outlive this graph.
            let mut graph =
                unsafe { CapturedGraph::capture(&device, || program.run()) }.unwrap();
            assert_eq!(graph.allocation_nodes().unwrap(), 0);
            assert_eq!(
                *crate::components::graph_node_types(&graph).get(
                    &candle::cuda_backend::cudarc::driver::sys::CUgraphNodeType::
                        CU_GRAPH_NODE_TYPE_KERNEL).unwrap_or(&0),
                if mode == Mode::ObservedFused { 1 } else { 3 }
            );
            let mut launches = crate::components::graph_kernel_dimensions(&graph);
            launches.sort();
            assert_eq!(
                launches,
                expected_launches(heads, dim, capacity, mode, selected_profile())
            );
            for _ in 0..2 {
                graph.replay().unwrap();
                assert_eq!(bits(&control.context), bits(get("context")));
                let replayed = control.tensors(length).unwrap();
                for (name, expected) in &frozen_bits {
                    assert_eq!(bits(&replayed[name]), *expected);
                }
            }
            checked.push(serde_json::json!({"prefix":prefix,"step":step,
                "layer":layer,"bf16_reference_relative_rms":reference_error}));
        }
    }
    assert!(!checked.is_empty());
    let name = if record {
        "baseline-checks.json"
    } else {
        "candidate-checks.json"
    };
    std::fs::write(
        output.join(name),
        serde_json::to_vec_pretty(&checked).unwrap(),
    )
    .unwrap();
}

/// Checks full BF16-reference attention and independent FP64 arithmetic. Raw dot
/// and PV samples obey the standard FP32 roundoff bound; every normalization row
/// and every stored rounding boundary is checked. This qualifies the baseline
/// mathematically; candidate equivalence above remains exact at every coordinate.
fn independent_math(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    observed: &BTreeMap<String, Tensor>,
) -> f64 {
    let (heads, kv_heads, length, dim) = (
        query.dim(1).unwrap(),
        key.dim(1).unwrap(),
        key.dim(2).unwrap(),
        query.dim(3).unwrap(),
    );
    let k = candle_transformers::utils::repeat_kv(key.clone(), heads / kv_heads)
        .unwrap()
        .transpose(2, 3)
        .unwrap()
        .contiguous()
        .unwrap();
    let v = candle_transformers::utils::repeat_kv(value.clone(), heads / kv_heads)
        .unwrap()
        .contiguous()
        .unwrap();
    let scale = 1. / (dim as f64).sqrt();
    let scores = (query.matmul(&k).unwrap() * scale).unwrap();
    let probability =
        candle_nn::ops::softmax_last_dim(&scores.to_dtype(DType::F32).unwrap())
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
    let expected = values(&probability.matmul(&v).unwrap());
    let actual = values(&observed["context"]);
    let relative = (actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| f64::from(a - b).powi(2))
        .sum::<f64>()
        / expected
            .iter()
            .map(|v| f64::from(*v).powi(2))
            .sum::<f64>()
            .max(1e-30))
    .sqrt();
    assert!(
        relative <= 1e-3,
        "existing trained BF16-reference bound: {relative}"
    );
    let (q, k, v) = (values(query), values(key), values(value));
    let raw = values(&observed["qk_f32"]);
    let rounded = values(&observed["qk_bf16"]);
    let scaled = values(&observed["scaled_scores"]);
    let probabilities = values(&observed["probabilities"]);
    let statistics = values(&observed["statistics"]);
    let context = values(&observed["context_f32"]);
    let scale = half::bf16::from_f64(scale).to_f32();
    let sample_tokens = [0, 1, 7, 31, length / 2, length - 1];
    let sample_features = [0, 1, 7, dim / 2, dim - 1];
    for head in 0..heads {
        let kh = head / (heads / kv_heads);
        for &token in &sample_tokens {
            if token >= length {
                continue;
            }
            let products = (0..dim)
                .map(|d| {
                    f64::from(q[head * dim + d])
                        * f64::from(k[(kh * length + token) * dim + d])
                })
                .collect::<Vec<_>>();
            bounded_dot(raw[head * length + token], &products);
        }
        let row = &scaled[head * length..(head + 1) * length];
        let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert_eq!(statistics[head * 3].to_bits(), maximum.to_bits());
        let exponentials = row
            .iter()
            .map(|x| f64::from(*x - maximum).exp())
            .collect::<Vec<_>>();
        let denominator = exponentials.iter().sum::<f64>();
        let budget = 2. * (length + 32) as f64 * f64::from(f32::EPSILON);
        assert!(
            (f64::from(statistics[head * 3 + 1]) - denominator).abs()
                <= budget * denominator
        );
        let probability_budget = 1. / 256. + 2. * budget;
        for (token, exponential) in exponentials.iter().enumerate() {
            let i = head * length + token;
            assert_eq!(
                half::bf16::from_f32(raw[i]).to_f32().to_bits(),
                rounded[i].to_bits()
            );
            assert_eq!(
                half::bf16::from_f32(rounded[i] * scale).to_f32().to_bits(),
                scaled[i].to_bits()
            );
            let expected = exponential / denominator;
            assert!(
                (f64::from(probabilities[i]) - expected).abs()
                    <= probability_budget * expected + 1e-37
            );
        }
        for &feature in &sample_features {
            let products = (0..length)
                .map(|token| {
                    f64::from(probabilities[head * length + token])
                        * f64::from(v[(kh * length + token) * dim + feature])
                })
                .collect::<Vec<_>>();
            bounded_dot(context[head * dim + feature], &products);
        }
    }
    for (a, b) in context.iter().zip(&actual) {
        assert_eq!(half::bf16::from_f32(*a).to_f32().to_bits(), b.to_bits());
    }
    relative
}

/// Uses a conservative serial FP32 error envelope around an FP64 dot product.
/// BF16 products are exact in FP32 for these finite trained operands; this also
/// covers the actual shorter per-lane sums and fixed balanced reductions.
fn bounded_dot(actual: f32, products: &[f64]) {
    let n = (products.len() + 2) as f64;
    let eps = f64::from(f32::EPSILON);
    let gamma = n * eps / (1. - n * eps);
    let expected = products.iter().sum::<f64>();
    let bound = gamma * products.iter().map(|v| v.abs()).sum::<f64>()
        + f64::from(f32::MIN_POSITIVE);
    assert!(
        (f64::from(actual) - expected).abs() <= bound,
        "FP32 dot {actual}, FP64 {expected}, envelope {bound}"
    );
}
