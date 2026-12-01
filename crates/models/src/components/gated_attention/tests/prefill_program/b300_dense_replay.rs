//! Model-free RTX replay of trained B300 dense prefill operators.

use super::PreparedProgram;
pub(super) use crate::components::cuda::program::test_support::b300_prefill::{
    Span, bits, compare,
};
use crate::components::{CapturedGraph, new_capture_device};
use candle::cuda_backend::cudarc::driver::sys::CUevent_flags;
use candle::{Device, IndexOp, Tensor};
use half::bf16;
use serde_json::json;
use std::path::PathBuf;

/// The graph runs the unchanged prepared operators. Event timing measures GPU
/// replay after warm-up and the test checks that graph capture preserves bits.
fn graph_probe(
    device: &Device,
    program: &PreparedProgram,
    output: &Tensor,
    replays: usize,
    reset: impl Fn(),
) -> (Vec<bf16>, Vec<f64>) {
    reset();
    program.run().unwrap();
    let baseline = bits(output);
    device.synchronize().unwrap();
    // SAFETY: The graph borrows fixed buffers on the test's private stream.
    let mut graph =
        unsafe { CapturedGraph::capture(device, || program.run()) }.unwrap();
    assert_eq!(graph.allocation_nodes().unwrap(), 0);
    for _ in 0..4 {
        reset();
        graph.replay().unwrap();
    }
    let replayed = bits(output);
    assert!(
        replayed
            .iter()
            .zip(&baseline)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "graph replay changed the prepared output"
    );
    let stream = device.as_cuda_device().unwrap().cuda_stream();
    let event = || {
        stream
            .context()
            .new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
            .unwrap()
    };
    let start = event();
    let end = event();
    let mut times = Vec::new();
    for _ in 0..5 {
        reset();
        start.record(&stream).unwrap();
        for _ in 0..replays {
            graph.replay().unwrap();
        }
        end.record(&stream).unwrap();
        end.synchronize().unwrap();
        times.push(f64::from(start.elapsed_ms(&end).unwrap()) / replays as f64);
    }
    (replayed, times)
}

fn sample(probability: &Tensor) -> Tensor {
    let last = probability.dim(2).unwrap();
    let head = probability.narrow(1, 0, 1).unwrap();
    Tensor::cat(
        &[
            &head.narrow(2, 0, 2).unwrap(),
            &head.narrow(2, last - 2, 2).unwrap(),
        ],
        2,
    )
    .unwrap()
}

/// Checks PV on selected causal rows against independent FP64 dots. The FP32
/// accumulation interval includes the final conversion to BF16.
fn verify_context(probs: &Tensor, value: &Tensor, output: &Tensor) {
    let n = probs.dim(3).unwrap();
    let err = (n as f64) * f64::from(f32::EPSILON) / 2.;
    let gamma = err / (1. - err);
    for (head, row, channel) in [(0, 0, 0), (7, 1024, 91), (23, 2047, 255)] {
        let p = bits(&probs.i((0, head, row)).unwrap());
        let v = bits(&value.i((0, head / 6, .., channel)).unwrap());
        assert_eq!((p.len(), v.len()), (n, n));
        let mut sum = 0.;
        let mut magnitude = 0.;
        for (p, v) in p.into_iter().zip(v) {
            let term = p.to_f64() * v.to_f64();
            sum += term;
            magnitude += term.abs();
        }
        let actual = bits(&output.i((0, head, row, channel)).unwrap())[0];
        let low = bf16::from_f64(sum - gamma * magnitude);
        let high = bf16::from_f64(sum + gamma * magnitude);
        assert!(
            actual >= low && actual <= high,
            "PV sample {head}/{row}/{channel}"
        );
    }
}

#[test]
#[ignore = "requires the B300 dense operand archive and an idle CUDA device"]
fn replay_b300_dense_prefill_operators() {
    let root = PathBuf::from(std::env::var("TAU_DENSE_PREFILL_REPLAY").unwrap());
    let output =
        PathBuf::from(std::env::var("TAU_DENSE_PREFILL_REPLAY_RECEIPT").unwrap());
    // SAFETY: The test owns its stream, graph buffers and fixture lifetime.
    let device = unsafe { new_capture_device(0) }.unwrap();
    let mut spans = Vec::new();
    for offset in [0, 2048] {
        let data = Span {
            tensors: candle::safetensors::load(
                root.join(format!("span-{offset}.safetensors")),
                &Device::Cpu,
            )
            .unwrap(),
        };
        let live = offset + 2048;
        let mut result =
            json!({"offset":offset,"query_tokens":2048,"live_kv_tokens":live});
        if offset == 0 {
            let input = data.get("swiglu-input").to_device(&device).unwrap();
            assert_eq!(input.dims(), &[1, 2048, 34816]);
            let mut mlp = PreparedProgram::new(&device).unwrap();
            let activated = mlp.silu(&input).unwrap();
            let (actual, times) = graph_probe(&device, &mlp, &activated, 20, || {});
            let precision = compare(&actual, data.get("swiglu-output"));
            assert_eq!(precision["beyond_adjacent"], 0);
            result["swiglu"] = json!({"gpu_ms":times,"vs_b300":precision});
        }

        let query = data.get("query").to_device(&device).unwrap();
        assert_eq!(query.dims(), &[1, 24, 2048, 256]);
        assert_eq!(query.stride(), data.strides("query"));
        let key = data.kv("key", &device);
        let value = data.kv("value", &device);
        let mask = data.get("mask").to_device(&device).unwrap();
        assert_eq!(mask.dims(), &[1, 1, 2048, live]);
        let mut attention = PreparedProgram::new(&device).unwrap();
        let scores = attention
            .grouped_matmul(&query, &key.transpose(2, 3).unwrap())
            .unwrap();
        let probabilities = attention
            .prefill_attention_probabilities_in_place(&scores, &mask, 1. / 16.)
            .unwrap();
        let context = attention.grouped_matmul(&probabilities, &value).unwrap();
        let (actual, times) = graph_probe(&device, &attention, &context, 20, || {});
        verify_context(&probabilities, &value, &context);
        result["attention"] = json!({
            "context_gpu_ms":times,
            "context_vs_b300":compare(&actual,data.get("context")),
            "probability_sample_vs_b300":compare(&bits(&sample(&probabilities)),
                data.get("probability-sample")),
            "key_strides":key.stride(),
            "value_strides":value.stride(),
        });

        if offset == 2048 {
            let exact_scores = data.get("scores").to_device(&device).unwrap();
            let scratch = exact_scores.copy().unwrap();
            let mut p = PreparedProgram::new(&device).unwrap();
            let fixed = p
                .prefill_attention_probabilities_in_place(&scratch, &mask, 1. / 16.)
                .unwrap();
            let (_, times) = graph_probe(&device, &p, &fixed, 1, || {
                PreparedProgram::copy_now(&exact_scores, &scratch).unwrap();
            });
            let quality =
                compare(&bits(&sample(&fixed)), data.get("probability-sample"));
            assert_eq!(quality["beyond_adjacent"], 0);
            result["fixed_score_softmax"] =
                json!({"gpu_ms":times,"vs_b300":quality,"storage":"in-place"});
        }
        eprintln!("{}", serde_json::to_string_pretty(&result).unwrap());
        spans.push(result);
    }
    let capability = device
        .as_cuda_device()
        .unwrap()
        .cuda_stream()
        .context()
        .compute_capability()
        .unwrap();
    let report =
        json!({"passed":true,"gpu_compute_capability":capability,"spans":spans});
    std::fs::write(output, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
}
