//! Contract checks for the single-launch BF16 prefill context.
use super::PreparedProgram;
use super::b300_dense_replay::{Span, bits, compare};
use crate::components::{CapturedGraph, new_capture_device};
use candle::{DType, Device, IndexOp, Tensor};
use half::bf16;
use serde_json::json;
use std::path::PathBuf;

pub(super) const WIDTH: usize = 256;

pub(super) fn check_replay(
    device: &Device,
    program: &PreparedProgram,
    output: &Tensor,
) -> Vec<bf16> {
    program.run().unwrap();
    let expected = bits(output);
    // SAFETY: The graph borrows fixed buffers owned by the prepared program.
    let mut graph =
        unsafe { CapturedGraph::capture(device, || program.run()) }.unwrap();
    assert_eq!(graph.allocation_nodes().unwrap(), 0);
    PreparedProgram::zero_now(output).unwrap();
    graph.replay().unwrap();
    graph.synchronize().unwrap();
    assert!(
        bits(output)
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    expected
}

#[test]
#[ignore = "requires the installed FlashInfer attention bundle and CUDA GPU 0"]
fn flashinfer_causal_context_and_gate_replay_token_major_output() {
    // SAFETY: The test holds one private capture stream and all plan buffers.
    let device = unsafe { new_capture_device(0) }.unwrap();
    let stream = device.as_cuda_device().unwrap().cuda_stream();
    let context = stream.context();
    context.bind_to_thread().unwrap();
    let (major, minor) = context.compute_capability().unwrap();
    let backend = tau_cuda_kernels::FlashInferAttention::required_for(
        u32::try_from(10 * major + minor).unwrap(),
    )
    .unwrap();

    // Uniform scores and a single value change at the end of the live prefix
    // make the bottom-right causal boundary observable for every GQA group.
    let (rows, live, capacity) = (512, 1024, 1088);
    let key = Tensor::zeros((1, 4, capacity, WIDTH), DType::BF16, &device)
        .unwrap()
        .narrow(2, 0, live)
        .unwrap();
    let values: Vec<_> = (0..4 * capacity * WIDTH)
        .map(|index| {
            let head = (index / (capacity * WIDTH) + 1) as f32;
            let token = index / WIDTH % capacity;
            bf16::from_f32(if token >= live {
                1024.
            } else if token == live - 1 {
                129. * head
            } else {
                head
            })
        })
        .collect();
    let value = Tensor::from_vec(values, (1, 4, capacity, WIDTH), &device)
        .unwrap()
        .narrow(2, 0, live)
        .unwrap();
    for heads in [16, 24] {
        let query =
            Tensor::zeros((1, heads, rows, WIDTH), DType::BF16, &device).unwrap();
        let packed =
            Tensor::zeros((1, rows, heads, 2 * WIDTH), DType::BF16, &device).unwrap();
        let mut program = PreparedProgram::new(&device).unwrap();
        let output = program
            .flashinfer_prefill_attention(backend, &query, &key, &value)
            .unwrap()
            .unwrap();
        assert!(output.transpose(1, 2).unwrap().is_contiguous());
        let gated = program.attention_gate_bf16(&output, &packed).unwrap();
        let actual = check_replay(&device, &program, &gated);
        for (index, value) in actual.into_iter().enumerate() {
            let token = index / (heads * WIDTH);
            let head = (index / WIDTH % heads / (heads / 4) + 1) as f32;
            let expected = bf16::from_f32(if token == rows - 1 {
                head * 0.5625
            } else {
                head * 0.5
            });
            assert_eq!(value.to_bits(), expected.to_bits(), "{heads}/{index}");
        }
    }
}

#[test]
fn fused_causal_attention_prefill_matches_exact_grouped_head_and_tail_cases() {
    // SAFETY: This test owns its device stream and the slots used in capture.
    let device = unsafe { new_capture_device(0) }.unwrap();
    for share in [false, true] {
        for (rows, live) in [(2, 2), (17, 17), (17, 65), (32, 65), (33, 97)] {
            let query =
                Tensor::zeros((1, 16, rows, WIDTH), DType::BF16, &device).unwrap();
            let key = Tensor::zeros((1, 4, live, WIDTH), DType::BF16, &device).unwrap();
            let value_of =
                |head, token, feature| ((head + token + feature) % 9) as f64 - 4.;
            let host = (0..4 * live * WIDTH)
                .map(|index| {
                    bf16::from_f64(value_of(
                        index / (live * WIDTH),
                        index / WIDTH % live,
                        index % WIDTH,
                    ))
                })
                .collect::<Vec<_>>();
            let value = Tensor::from_vec(host, (1, 4, live, WIDTH), &device).unwrap();
            let mut program = PreparedProgram::new(&device).unwrap();
            let output = program
                .fused_bf16_prefill_attention(&query, &key, &value, share)
                .unwrap()
                .unwrap();
            let actual = check_replay(&device, &program, &output);
            for head in 0..16 {
                for row in 0..rows {
                    let count = live - rows + row + 1;
                    let probability = bf16::from_f64(1. / count as f64).to_f64();
                    for feature in 0..WIDTH {
                        let sum = (0..count)
                            .map(|token| value_of(head / 4, token, feature))
                            .sum::<f64>();
                        let expected = bf16::from_f64(probability * sum);
                        let result = actual[(head * rows + row) * WIDTH + feature];
                        assert_eq!(
                            result.to_bits(),
                            expected.to_bits(),
                            "shared={share}, head={head}, row={row}, feature={feature}, live={live}"
                        );
                    }
                }
            }
            // The final KV slot is visible only to the last query row.
            let tail = Tensor::ones((1, 4, 1, WIDTH), DType::BF16, &device).unwrap();
            let changed_key =
                Tensor::cat(&[&key.narrow(2, 0, live - 1).unwrap(), &tail], 2).unwrap();
            let changed_value =
                Tensor::cat(&[&value.narrow(2, 0, live - 1).unwrap(), &tail], 2)
                    .unwrap();
            let mut probe = PreparedProgram::new(&device).unwrap();
            let changed = probe
                .fused_bf16_prefill_attention(
                    &query,
                    &changed_key,
                    &changed_value,
                    share,
                )
                .unwrap()
                .unwrap();
            probe.run().unwrap();
            let changed = bits(&changed);
            for head in 0..16 {
                let start = head * rows * WIDTH;
                let end = start + (rows - 1) * WIDTH;
                assert!(
                    actual[start..end]
                        .iter()
                        .zip(&changed[start..end])
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
            let mut unsupported = PreparedProgram::new(&device).unwrap();
            assert!(
                unsupported
                    .fused_bf16_prefill_attention(
                        &query,
                        &key,
                        &value.transpose(2, 3).unwrap(),
                        share,
                    )
                    .unwrap()
                    .is_none()
            );
        }
    }
}

/// Bounds rounding in a sequential FP32 reduction of finite terms. The
/// denominator and PV use the visible prefix length, including a tail tile.
fn gamma(terms: usize) -> f64 {
    let scaled = terms as f64 * f64::from(f32::EPSILON) / 2.;
    scaled / (1. - scaled)
}

/// Independently checks full rows with FP64 dots and the BF16 score, scale,
/// probability and output stores. FP32 reduction bounds are carried through
/// probability normalization so BF16 midpoint crossings remain observable.
fn check_oracle(span: &Span, output: &[bf16], offset: usize) {
    let query = span.get("query");
    let keys = span.get("key");
    let values = span.get("value");
    let (_, heads, rows, _) = query.dims4().unwrap();
    for (head, row) in [(0, 0), (5, 64), (6, 1017), (11, 2046), (heads - 1, 2047)] {
        let count = offset + row + 1;
        let kv_head = head / (heads / 4);
        let q = bits(&query.i((0, head, row)).unwrap());
        let k = bits(&keys.i((0, kv_head, 0..count)).unwrap());
        let v = bits(&values.i((0, kv_head, 0..count)).unwrap());
        let round_score =
            |value| bf16::from_f64(bf16::from_f64(value).to_f64() / 16.).to_f64();
        let mut lo = Vec::with_capacity(count);
        let mut hi = Vec::with_capacity(count);
        for key in k.chunks_exact(WIDTH) {
            let mut sum = 0.;
            let mut magnitude = 0.;
            for (&q, &k) in q.iter().zip(key) {
                let product = q.to_f64() * k.to_f64();
                sum += product;
                magnitude += product.abs();
            }
            let radius = gamma(WIDTH) * magnitude;
            lo.push(round_score(sum - radius));
            hi.push(round_score(sum + radius));
        }

        let maximum = hi.iter().copied().reduce(f64::max).unwrap();
        for score in &mut lo {
            *score = (*score - maximum).exp();
        }
        for score in &mut hi {
            *score = (*score - maximum).exp();
        }
        let lo_sum: f64 = lo.iter().sum();
        let hi_sum: f64 = hi.iter().sum();
        let normalization = gamma(2 * count + WIDTH);
        for (lower, upper) in lo.iter_mut().zip(&mut hi) {
            let p_low = *lower / (hi_sum - *upper + *lower);
            let p_high = *upper / (lo_sum - *lower + *upper);
            *lower = bf16::from_f64(p_low * (1. - normalization)).to_f64();
            *upper = bf16::from_f64(p_high * (1. + normalization)).to_f64();
        }
        for feature in 0..WIDTH {
            let mut minimum = 0.;
            let mut maximum = 0.;
            let mut magnitude = 0.;
            for token in 0..count {
                let value = v[token * WIDTH + feature].to_f64();
                let a = lo[token] * value;
                let b = hi[token] * value;
                minimum += a.min(b);
                maximum += a.max(b);
                magnitude += a.abs().max(b.abs());
            }
            let radius = gamma(count) * magnitude;
            let low = bf16::from_f64(minimum - radius);
            let high = bf16::from_f64(maximum + radius);
            let actual = output[(head * rows + row) * WIDTH + feature];
            assert!(
                actual >= low && actual <= high,
                "FP64 interval {head}/{row}/{feature} prefix={offset}: {actual} outside [{low}, {high}]"
            );
        }
    }
}

#[test]
#[ignore = "requires the private B300 attention operands and CUDA GPU 0"]
fn replay_b300_fused_prefill_attention_context() {
    let root = PathBuf::from(std::env::var_os("TAU_DENSE_PREFILL_REPLAY").unwrap());
    let receipt =
        PathBuf::from(std::env::var_os("TAU_DENSE_PREFILL_REPLAY_RECEIPT").unwrap());
    // SAFETY: The device and its prepared storage belong to this test.
    let device = unsafe { new_capture_device(0) }.unwrap();
    let mut spans = Vec::new();
    for offset in [0, 2048] {
        let span = Span {
            tensors: candle::safetensors::load(
                root.join(format!("span-{offset}.safetensors")),
                &Device::Cpu,
            )
            .unwrap(),
        };
        let query = span.get("query").to_device(&device).unwrap();
        let key = span.kv("key", &device);
        let value = span.kv("value", &device);
        let [fused, shared] = [false, true].map(|share| {
            let mut program = PreparedProgram::new(&device).unwrap();
            let output = program
                .fused_bf16_prefill_attention(&query, &key, &value, share)
                .unwrap()
                .unwrap();
            check_replay(&device, &program, &output)
        });
        assert!(
            fused
                .iter()
                .zip(&shared)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        check_oracle(&span, &fused, offset);
        let difference = compare(&fused, span.get("context"));
        // A full-tensor screen in addition to the independent sampled bounds.
        assert!(difference["relative_l2"].as_f64().unwrap() <= 1. / 256.);
        let result = json!({
            "offset":offset, "live_kv_tokens":offset + 2048,
            "fused_vs_grouped":difference, "sampled_oracle_values":5 * WIDTH,
            "graph_bitwise":true, "shared_vs_single_bitwise":true,
        });
        eprintln!("{result}");
        spans.push(result);
    }
    let pending = receipt.with_extension("part");
    std::fs::write(
        &pending,
        serde_json::to_vec_pretty(&json!({"passed":true,"spans":spans})).unwrap(),
    )
    .unwrap();
    std::fs::rename(pending, receipt).unwrap();
}

/// Measures completed contexts on the same private CUDA stream and operands.
/// Callers qualify the compiled candidate with the oracle and model gates first.
#[test]
#[ignore = "requires the verified B300 attention operands and CUDA GPU 0"]
fn measure_b300_fused_prefill_attention_context() {
    use candle::cuda_backend::cudarc::driver::sys::CUevent_flags;

    let root = PathBuf::from(std::env::var_os("TAU_DENSE_PREFILL_REPLAY").unwrap());
    let receipt =
        PathBuf::from(std::env::var_os("TAU_DENSE_PREFILL_REPLAY_RECEIPT").unwrap());
    // SAFETY: Warm-up, capture, replay and readback use this serialized stream.
    let device = unsafe { new_capture_device(0) }.unwrap();
    let stream = device.as_cuda_device().unwrap().cuda_stream();
    let event = || {
        stream
            .context()
            .new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
            .unwrap()
    };
    let (start, end) = (event(), event());
    let mut results = Vec::new();
    for offset in [0, 2048] {
        let span = Span {
            tensors: candle::safetensors::load(
                root.join(format!("span-{offset}.safetensors")),
                &Device::Cpu,
            )
            .unwrap(),
        };
        let query = span.get("query").to_device(&device).unwrap();
        let key = span.kv("key", &device);
        let values = span.kv("value", &device);
        let mask = span.get("mask").to_device(&device).unwrap();
        let mut control = PreparedProgram::new(&device).unwrap();
        let scores = control
            .grouped_matmul(&query, &key.transpose(2, 3).unwrap())
            .unwrap();
        let p = control
            .prefill_attention_probabilities_in_place(&scores, &mask, 1. / 16.)
            .unwrap();
        let grouped = control.grouped_matmul(&p, &values).unwrap();
        let [(single, fused), (shared, four_head)] = [false, true].map(|share| {
            let mut program = PreparedProgram::new(&device).unwrap();
            let output = program
                .fused_bf16_prefill_attention(&query, &key, &values, share)
                .unwrap()
                .unwrap();
            (program, output)
        });
        control.run().unwrap();
        single.run().unwrap();
        shared.run().unwrap();
        for output in [&fused, &four_head] {
            assert_eq!(compare(&bits(output), &grouped)["different_bits"], 0);
        }

        let mut graphs = [&control, &single, &shared].map(|program| {
            // SAFETY: Each program retains its addresses until its graph is dropped.
            unsafe { CapturedGraph::capture(&device, move || program.run()) }.unwrap()
        });
        for graph in &mut graphs {
            assert_eq!(graph.allocation_nodes().unwrap(), 0);
            for _ in 0..5 {
                graph.replay().unwrap();
            }
            graph.synchronize().unwrap();
        }
        const REPLAYS: usize = 12;
        let mut samples = [Vec::new(), Vec::new(), Vec::new()];
        for order in [
            [0, 1, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
            [1, 0, 2],
            [0, 2, 1],
        ] {
            for index in order {
                start.record(&stream).unwrap();
                for _ in 0..REPLAYS {
                    graphs[index].replay().unwrap();
                }
                end.record(&stream).unwrap();
                end.synchronize().unwrap();
                samples[index]
                    .push(f64::from(start.elapsed_ms(&end).unwrap()) / REPLAYS as f64);
            }
        }
        results.push(json!({"offset":offset,"live_kv_tokens":offset + 2048,
            "shared_tile_selected":query.dim(1).unwrap() == 16,
            "replays_per_sample":REPLAYS,"grouped_gpu_ms":samples[0],
            "fused_gpu_ms":samples[1], "shared_gpu_ms":samples[2]}));
    }
    let pending = receipt.with_extension("part");
    std::fs::write(
        &pending,
        serde_json::to_vec_pretty(&json!({"passed":true,"spans":results})).unwrap(),
    )
    .unwrap();
    std::fs::rename(pending, receipt).unwrap();
}
