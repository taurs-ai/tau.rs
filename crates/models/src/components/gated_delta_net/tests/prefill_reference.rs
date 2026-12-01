//! Weight-free regression from actual first-GDN operands on the H200 node.
//! The 12.5 KiB fixture retains sixteen tokens of one head, before normalization;
//! its source identities and reduction scope live beside the safetensors data.

mod flashinfer;

use super::super::cuda;
use super::*;
use crate::components::rms_norm::GatedRmsNorm;

fn operands(device: &Device) -> HashMap<String, Tensor> {
    candle::safetensors::load_buffer(
        include_bytes!("fixtures/gdn_prefill_sm90_head0.safetensors"),
        device,
    )
    .unwrap()
}

fn reference(
    values: &HashMap<String, Tensor>,
    initial: &Tensor,
    round_normalized: bool,
) -> (Tensor, Tensor) {
    let forward = if round_normalized {
        super::super::golden::recurrence_with_bf16_normalized_qk
    } else {
        super::super::golden::recurrence
    };
    forward(
        &values["q"],
        &values["k"],
        &values["v"],
        &values["g"],
        &values["beta"],
        initial,
    )
    .unwrap()
}

fn flat(tensor: &Tensor) -> Vec<f32> {
    tensor.flatten_all().unwrap().to_vec1().unwrap()
}

/// Checks the B200-discovered rounding boundaries on any local test device.
/// The fixture freezes the reference's isolated convolution and norm outputs.
/// Each alternate precision must change a result on the same inputs.
fn check_bf16_reference_storage(device: &Device) {
    let tensors = candle::safetensors::load_buffer(
        include_bytes!("fixtures/gdn_bf16_sglang_sm100.safetensors"),
        device,
    )
    .unwrap();
    let bits = |tensor: &Tensor| {
        tensor
            .flatten_all()
            .unwrap()
            .to_vec1::<half::bf16>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    let input = &tensors["conv_input"];
    let history = &tensors["conv_history"];
    let weight = &tensors["conv_weight"];
    let optimize = device.is_cuda();
    if optimize {
        assert!(cuda::supports_reference_convolution(input, history, weight));
    }
    let (convolved, next) = super::super::convolution::forward_with_precision(
        input,
        weight,
        Some(history),
        Activation::Silu,
        optimize,
        true,
        false,
    )
    .unwrap();
    assert_eq!(bits(&convolved), bits(&tensors["conv_output"]));
    assert_eq!(bits(&next), bits(&tensors["conv_next"]));
    // Use F32 for the alternate-precision control on both devices. CPU grouped
    // convolution requires F32, which also avoids any product storage round.
    let (full_precision, _) = super::super::convolution::forward_with_precision(
        &input.to_dtype(DType::F32).unwrap(),
        &weight.to_dtype(DType::F32).unwrap(),
        Some(&history.to_dtype(DType::F32).unwrap()),
        Activation::Silu,
        false,
        false,
        false,
    )
    .unwrap();
    assert_ne!(
        bits(&full_precision.to_dtype(DType::BF16).unwrap()),
        bits(&convolved)
    );

    let readout = tensors["norm_readout"].to_dtype(DType::F32).unwrap();
    let gate = &tensors["norm_gate"];
    let gain = &tensors["norm_gain_f32"];
    let bf16_gain = gain.to_dtype(DType::BF16).unwrap();
    if optimize {
        assert!(cuda::supports_prefill_norm(
            &readout, gate, &bf16_gain, 1e-6
        ));
    }
    let normalize = |gain| {
        GatedRmsNorm::from_weight(gain, 1e-6)
            .forward_prefill(&readout, gate, &Activation::Silu, optimize)
            .unwrap()
    };
    let normalized = normalize(bf16_gain);
    assert_eq!(bits(&normalized), bits(&tensors["norm_output"]));
    assert_ne!(bits(&normalize(gain.clone())), bits(&normalized));
}

#[test]
fn bf16_reference_storage_boundaries_match_frozen_operands_on_cpu() {
    check_bf16_reference_storage(&Device::Cpu);
}

#[test]
fn bf16_reference_storage_boundaries_match_frozen_operands_on_cuda() {
    check_bf16_reference_storage(&Device::new_cuda(0).unwrap());
}

/// Exercises the ordinary dense BF16 gate with trained logits from the two
/// H200 prefixes. Both logits expose premature BF16 rounding in the sigmoid.
#[test]
fn dense_bf16_prefill_stores_beta_after_fp32_sigmoid() {
    use crate::test_support::tensor_capture::{self as capture, Value};
    use half::bf16;

    let device = Device::new_cuda(0).unwrap();
    let mut config = cuda_test_config();
    config.key_head_dim = 128;
    config.value_head_dim = 128;
    let logits = [2.609375_f32, 3.609375];
    let basis = |leading: [f32; 2]| {
        let rows = leading.len();
        let mut values = vec![0.0; rows * config.hidden_size];
        for (row, value) in values.chunks_mut(config.hidden_size).zip(leading) {
            row[0] = value;
        }
        Tensor::from_vec(values, (rows, config.hidden_size), &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap()
    };
    let mut tensors = test_tensors(&config, &device);
    tensors.insert("in_proj_b.weight".to_owned(), basis(logits));
    let input = basis([1.0, -1.0]).unsqueeze(0).unwrap();
    let expected = [logits[0], logits[1], -logits[0], -logits[1]]
        .map(|logit| bf16::from_f32(1.0 / (1.0 + (-logit).exp())));
    assert_eq!(expected[0], bf16::from_f32(0.9296875));
    assert_eq!(expected[1], bf16::from_f32(0.97265625));

    for optimize in [false, true] {
        let mut layer = GatedDeltaNet::new(
            &config,
            optimize,
            VarBuilder::from_tensors(tensors.clone(), DType::BF16, &device),
        )
        .unwrap();
        assert!(!layer.reference_precision);
        capture::begin_selected(vec!["gdn-beta".to_owned()]);
        let observed = layer.forward(&input).unwrap();
        let stages = capture::finish();
        let Value::Tensor(beta) = &stages["gdn-beta"] else {
            panic!("prefill beta must be a tensor");
        };
        assert_eq!(beta.dtype(), DType::BF16);
        assert_eq!(beta.dims(), &[1, 2, 2]);
        assert_eq!(
            beta.flatten_all().unwrap().to_vec1::<bf16>().unwrap(),
            expected
        );

        let conv = layer.conv_state.clone().unwrap();
        let recurrent = layer.recurrent_state.clone().unwrap();
        layer.clear_cache();
        assert_tensor_exact(&observed, &layer.forward(&input).unwrap());
        assert_tensor_exact(&conv, layer.conv_state.as_ref().unwrap());
        assert_tensor_exact(&recurrent, layer.recurrent_state.as_ref().unwrap());
    }
}

#[test]
fn real_operands_expose_normalized_qk_storage_rounding() {
    let values = operands(&Device::Cpu);
    let initial = Tensor::zeros((1, 1, 128, 128), DType::F32, &Device::Cpu).unwrap();
    let rounded = flat(&reference(&values, &initial, true).0);
    let unrounded = flat(&reference(&values, &initial, false).0);
    let failures = rounded
        .iter()
        .zip(&unrounded)
        .filter(|(a, b)| (*a - *b).abs() > 2e-5 + 2e-4 * a.abs())
        .count();
    assert!(
        failures > 0,
        "fixture must reject the missing BF16 boundary under the native FP32 budget"
    );
}

/// Independent higher-precision math checks both the stored-Q/K prefill policy
/// and the FP32-normalized control on real operands, including nonzero memory.
#[test]
fn real_operands_match_independent_fp64_with_explicit_state() {
    let values = operands(&Device::Cpu);
    for seeded in [false, true] {
        let initial_values = (0..128 * 128)
            .map(|i| {
                if seeded {
                    ((i % 31) as f32 - 15.) * 0.0001
                } else {
                    0.
                }
            })
            .collect::<Vec<_>>();
        let initial =
            Tensor::from_vec(initial_values.clone(), (1, 1, 128, 128), &Device::Cpu)
                .unwrap();
        for rounded in [false, true] {
            let (output, state) = reference(&values, &initial, rounded);
            let expected = super::prefill_recurrence::oracle(
                &flat(&values["q"].to_dtype(DType::F32).unwrap()),
                &flat(&values["k"].to_dtype(DType::F32).unwrap()),
                &flat(&values["v"].to_dtype(DType::F32).unwrap()),
                &flat(&values["g"]),
                &flat(&values["beta"].to_dtype(DType::F32).unwrap()),
                &initial_values,
                super::prefill_recurrence::Fp64Config {
                    tokens: values["q"].dim(1).unwrap(),
                    heads: 1,
                    round_normalized_qk: rounded,
                },
            );
            for (actual, expected) in
                [(flat(&output), expected.0), (flat(&state), expected.1)]
            {
                for (a, e) in actual.iter().zip(expected) {
                    assert!(
                        a.is_finite() && (a - e).abs() <= 2e-5 + 2e-4 * e.abs(),
                        "real-operand FP64 seeded={seeded} rounded={rounded}: {a} versus {e}"
                    );
                }
            }
        }
    }
}

#[test]
fn native_prefill_retains_real_operand_bf16_qk_boundary() {
    let device = Device::new_cuda(0).unwrap();
    let values = operands(&device);
    let initial = Tensor::zeros((1, 1, 128, 128), DType::F32, &device).unwrap();
    let expected = reference(&values, &initial, true);
    let tokens = values["q"].dim(1).unwrap();
    let mixed = Tensor::cat(&[&values["q"], &values["k"], &values["v"]], 3)
        .unwrap()
        .reshape((1, tokens, 384))
        .unwrap();
    let (output, state) = cuda::mixed_prefill_cuda(
        &mixed,
        &values["g"].exp().unwrap(),
        &values["beta"].to_dtype(DType::BF16).unwrap(),
        &initial,
        1,
        1,
        true,
        crate::GdnPrefillWarps::One,
    )
    .unwrap();
    super::super::golden::assert_close(
        &output,
        &expected.0,
        2e-5,
        2e-4,
        "real-operand MoE prefill output",
    );
    super::super::golden::assert_close(
        &state,
        &expected.1,
        2e-5,
        2e-4,
        "real-operand MoE prefill state",
    );
    let (without_rounding, _) = cuda::mixed_prefill_cuda(
        &mixed,
        &values["g"].exp().unwrap(),
        &values["beta"].to_dtype(DType::BF16).unwrap(),
        &initial,
        1,
        1,
        false,
        crate::GdnPrefillWarps::One,
    )
    .unwrap();
    assert!(
        flat(&without_rounding)
            .iter()
            .zip(flat(&expected.0))
            .any(|(a, b)| (a - b).abs() > 2e-5 + 2e-4 * b.abs()),
        "native negative control did not expose the missing BF16 boundary"
    );
}

/// Replays one complete trained GDN layer on the recorded H200 input. The
/// standalone artifact contains only this layer's weights and reference tensors,
/// so no full checkpoint or full-model GPU allocation is needed.
#[test]
#[ignore = "requires validation/artifacts/h200-gdn-layer0.safetensors; fits RTX 16GB"]
fn replay_same_input_real_gdn_layer() {
    use crate::test_support::tensor_capture::{self as capture, Value};
    let path = std::env::var("TAU_GDN_LAYER_FIXTURE").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../validation/artifacts/h200-gdn-layer0.safetensors"
        )
        .to_owned()
    });
    let device = Device::new_cuda(0).unwrap();
    let mut tensors = candle::safetensors::load(path, &device).unwrap();
    let input = tensors.remove("fixture.input").unwrap();
    let expected = tensors.remove("fixture.cpu_fp32").unwrap();
    let sglang = tensors.remove("fixture.sglang").unwrap();
    let tau_h200 = tensors.remove("fixture.tau_h200").unwrap();
    let config = GatedDeltaNetConfig {
        hidden_size: 2048,
        conv_kernel_size: 4,
        key_head_dim: 128,
        value_head_dim: 128,
        num_key_heads: 16,
        num_value_heads: 32,
        norm_eps: 1e-6,
        conv_activation: Activation::Silu,
        gate_activation: Activation::Silu,
    };
    let mut observations = HashMap::new();
    let mut outputs = HashMap::new();
    for (name, optimize, qk_rounding) in [
        ("native", true, None),
        ("portable", false, None),
        ("native_fp32_qk", true, Some(false)),
    ] {
        let mut layer = GatedDeltaNet::new(
            &config,
            optimize,
            VarBuilder::from_tensors(tensors.clone(), DType::BF16, &device),
        )
        .unwrap()
        .with_reference_precision(true);
        layer.prefill_qk_rounding_override = qk_rounding;
        capture::begin(None);
        let actual = layer.forward(&input).unwrap();
        let stages = capture::finish();
        layer.clear_cache();
        let repeated = layer.forward(&input).unwrap();
        assert_tensor_exact(&actual, &repeated);
        // Retain the existing complete-path GDN absolute output budget. The
        // recurrence-only test above independently uses the tight FP32 budget.
        assert_bf16_close(&actual, &expected, 3e-2, name);
        assert_bf16_close(&actual, &sglang, 3e-2, "recorded SGLang layer");
        let error = |reference: &Tensor| {
            let a = actual
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let b = reference
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let mut square = 0f64;
            let mut maximum = 0f32;
            for (a, b) in a.iter().zip(b) {
                maximum = maximum.max((a - b).abs());
                square += f64::from(a - b).powi(2);
            }
            (maximum, (square / a.len() as f64).sqrt())
        };
        eprintln!(
            "SAME_INPUT_GDN {name} vs_cpu_fp32={:?} vs_sglang={:?} vs_tau_h200={:?}",
            error(&expected),
            error(&sglang),
            error(&tau_h200)
        );
        outputs.insert(name, actual);
        observations.insert(name, stages);
    }
    assert_tensor_exact(&outputs["native"], &outputs["portable"]);
    for (stage, a) in &observations["native"] {
        let Value::Tensor(a) = a else { continue };
        let Value::Tensor(b) = &observations["portable"][stage] else {
            continue;
        };
        let a = a
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let b = b
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let maximum = a
            .iter()
            .zip(&b)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let changed = a
            .iter()
            .zip(&b)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        eprintln!(
            "SAME_INPUT_GDN stage={stage} native_vs_portable_max={maximum:e} changed={changed}/{}",
            a.len()
        );
    }
}
