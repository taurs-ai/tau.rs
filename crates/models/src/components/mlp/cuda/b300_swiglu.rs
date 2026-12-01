//! RTX replay of B300 SwiGLU operands with scalar and vector dispatch.

use crate::components::cuda::program::NativeOpKind;
use crate::components::cuda::program::test_support::b300_prefill::{
    Span, bits, compare,
};
use crate::components::{CapturedGraph, PreparedProgram, new_capture_device};
use candle::cuda_backend::cudarc::driver::sys::CUevent_flags;
use candle::{Device, Tensor};
use half::bf16;
use serde_json::{Value, json};
use std::path::PathBuf;
use tau_cuda_kernels::SiluAndMulBf16Prefill::{Vector8, Vector16};

const SWIGLU_ROWS: usize = 2048;
const SWIGLU_WIDTH: usize = 17408;

/// Reads back an output slot before another graph can overwrite it.
fn assert_swiglu_bits(output: &Tensor, expected: &[bf16], label: impl std::fmt::Debug) {
    let actual = bits(output);
    assert_eq!(actual.len(), expected.len());
    if let Some(index) = actual
        .iter()
        .zip(expected)
        .position(|(a, b)| a.to_bits() != b.to_bits())
    {
        assert_eq!(
            actual[index].to_bits(),
            expected[index].to_bits(),
            "SwiGLU variant {label:?} at output index {index}"
        );
    }
}

/// Replays the captured B300 geometry on every CUDA test run. Six captured
/// groups preserve trained input and output bits without the private archive.
/// Patterned values elsewhere let the scalar reference check every row.
#[test]
fn b300_dense_swiglu_shape_matches_captured_samples_and_scalar() {
    const LANES: usize = 16;
    const SAMPLES: [(usize, usize); 6] = [
        (0, 0),
        (1, 240),
        (255, 1008),
        (256, 1088),
        (1023, SWIGLU_WIDTH - LANES),
        (SWIGLU_ROWS - 1, SWIGLU_WIDTH - LANES),
    ];
    // Each group stores the original gate, up and output vectors as LE BF16.
    let captured = include_bytes!("b300_dense_swiglu.bin");
    assert_eq!(captured.len(), SAMPLES.len() * LANES * 3 * 2);
    let mut seed = 1u32;
    let mut input = (0..SWIGLU_ROWS * 2 * SWIGLU_WIDTH)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            bf16::from_bits(0x3f00 | ((seed >> 16) as u16 & 0x807f))
        })
        .collect::<Vec<_>>();
    let groups = captured.chunks_exact(LANES * 3 * 2);
    for ((row, column), group) in SAMPLES.into_iter().zip(groups.clone()) {
        let gate = row * 2 * SWIGLU_WIDTH + column;
        for (start, values) in [gate, gate + SWIGLU_WIDTH]
            .into_iter()
            .zip(group.chunks_exact(LANES * 2))
        {
            for (slot, pair) in input[start..start + LANES]
                .iter_mut()
                .zip(values.chunks_exact(2))
            {
                *slot = bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]]));
            }
        }
    }

    // SAFETY: The test owns its stream and all buffers referenced by the graphs.
    let device = unsafe { new_capture_device(0) }.unwrap();
    let input =
        Tensor::from_vec(input, (1, SWIGLU_ROWS, 2 * SWIGLU_WIDTH), &device).unwrap();
    let mut scalar = PreparedProgram::new(&device).unwrap();
    let output = scalar.silu(&input).unwrap();
    scalar.run().unwrap();
    let expected = bits(&output);
    for ((row, column), group) in SAMPLES.into_iter().zip(groups) {
        for (lane, pair) in group.chunks_exact(2).skip(2 * LANES).enumerate() {
            assert_eq!(
                expected[row * SWIGLU_WIDTH + column + lane].to_bits(),
                u16::from_le_bytes([pair[0], pair[1]]),
                "captured SwiGLU row {row}, column {}",
                column + lane
            );
        }
    }

    for preference in [Vector8, Vector16] {
        let mut program = PreparedProgram::new(&device).unwrap();
        let output = program
            .silu_with_prefill_vector(&input, Some(preference))
            .unwrap();
        program.run().unwrap();
        assert_swiglu_bits(&output, &expected, preference);

        // SAFETY: The program and its buffers outlive this graph on the test stream.
        let mut graph =
            unsafe { CapturedGraph::capture(&device, || program.run()) }.unwrap();
        assert_eq!(graph.allocation_nodes().unwrap(), 0);
        PreparedProgram::zero_now(&output).unwrap();
        graph.replay().unwrap();
        graph.synchronize().unwrap();
        assert_swiglu_bits(&output, &expected, preference);
    }
}

/// Checks same-device bitwise parity and measures all three launchers on the
/// full saved B300 operands with interleaved CUDA Graph replays.
#[test]
#[ignore = "requires CUDA GPU 0 and the private B300 dense prefill operand fixture"]
fn replay_b300_dense_swiglu_widths() {
    let root = PathBuf::from(std::env::var("TAU_DENSE_PREFILL_REPLAY").unwrap());
    let receipt =
        PathBuf::from(std::env::var("TAU_DENSE_PREFILL_REPLAY_RECEIPT").unwrap());
    let data = Span {
        tensors: candle::safetensors::load(
            root.join("span-0.safetensors"),
            &Device::Cpu,
        )
        .unwrap(),
    };
    // SAFETY: The test owns the stream and retains the slots through every replay.
    let device = unsafe { new_capture_device(0) }.unwrap();
    let input = data.get("swiglu-input").to_device(&device).unwrap();
    assert_eq!(input.dims(), &[1, SWIGLU_ROWS, 2 * SWIGLU_WIDTH]);
    let mut scalar = PreparedProgram::new(&device).unwrap();
    let output = scalar.silu(&input).unwrap();
    scalar.run().unwrap();
    let expected = bits(&output);
    let capture_precision = compare(&expected, data.get("swiglu-output"));
    assert_eq!(capture_precision["beyond_adjacent"], 0);

    let variants = [
        ("scalar", None),
        ("vector8", Some(Vector8)),
        ("vector16", Some(Vector16)),
    ];
    let mut graphs = Vec::new();
    for (label, prefill_vector) in variants {
        let mut program = PreparedProgram::new(&device).unwrap();
        program
            .operation(
                output.clone(),
                &[&input],
                NativeOpKind::Silu {
                    rows: SWIGLU_ROWS as i32,
                    width: SWIGLU_WIDTH as i32,
                    prefill_vector,
                },
            )
            .unwrap();
        program.run().unwrap();
        assert_swiglu_bits(&output, &expected, label);
        // SAFETY: The program owns the buffers through capture and each graph replay.
        let mut graph =
            unsafe { CapturedGraph::capture(&device, move || program.run()) }.unwrap();
        assert_eq!(graph.allocation_nodes().unwrap(), 0);
        PreparedProgram::zero_now(&output).unwrap();
        for _ in 0..6 {
            graph.replay().unwrap();
        }
        graph.synchronize().unwrap();
        assert_swiglu_bits(&output, &expected, label);
        graphs.push(graph);
    }

    let stream = device.as_cuda_device().unwrap().cuda_stream();
    let event = || {
        stream
            .context()
            .new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
            .unwrap()
    };
    let (start, end) = (event(), event());
    let mut samples = [Vec::new(), Vec::new(), Vec::new()];
    let mut orders = Vec::new();
    const REPLAYS: usize = 20;
    for order in [
        [0, 1, 2],
        [2, 0, 1],
        [1, 2, 0],
        [2, 1, 0],
        [1, 0, 2],
        [0, 2, 1],
    ] {
        orders.push(order.map(|index| variants[index].0));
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
    let measurements: Vec<Value> = variants
        .iter()
        .zip(samples)
        .map(|((label, _), raw)| {
            let mut sorted = raw.clone();
            sorted.sort_by(f64::total_cmp);
            let median = (sorted[2] + sorted[3]) / 2.;
            json!({"path":label,"gpu_ms":raw,"median_gpu_ms":median,"different_bits":0})
        })
        .collect();
    let result = json!({"passed":true,"rows":SWIGLU_ROWS,"width":SWIGLU_WIDTH,
        "replays_per_sample":REPLAYS,"orders":orders,"measurements":measurements,
        "scalar_vs_b300":capture_precision});
    let temporary = receipt.with_extension("json.part");
    std::fs::write(&temporary, serde_json::to_vec_pretty(&result).unwrap()).unwrap();
    std::fs::rename(temporary, receipt).unwrap();
}
