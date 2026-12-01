//! Frozen M=1 controls and the real eager projection path, shared across shapes.
//! Production launchers must prove exact native output and selected profile before
//! any timing result is accepted. Numerical references are never rewritten here.
use super::*;
use crate::{Fp8DecodeKernel, Fp8PrefillKernel};

/// Retain baseline first so all candidates compare the same immutable operands.
fn profiles() -> Vec<Fp8DecodeKernel> {
    std::env::var("TAU_FP8_DECODE_PROFILES")
        .unwrap_or_else(|_| "baseline".to_owned())
        .split(';')
        .map(|v| v.parse().unwrap())
        .collect()
}

/// Device output bytes are compared at FP32, before the caller's BF16 round.
fn values(t: &Tensor) -> Vec<f32> {
    t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
}

/// Every output-column boundary borrows aligned nonzero-offset operands. These
/// cases catch padded-row reads, wrong scale rows and omitted mask stores even
/// when a production matrix happens to be aligned to the chosen tile width.
#[test]
fn fp8_decode_masks_tails_and_preserves_offset_views() {
    let device = Device::new_cuda(0).unwrap();
    let case = fixture(1, "sglang_w8a8", &device);
    let input = case["input"].narrow(0, 0, 1).unwrap();
    let q = quantize(&input).unwrap();
    let q_values = Tensor::cat(&[&q.values, &q.values], 0).unwrap();
    let q_scales = Tensor::cat(&[&q.scales, &q.scales], 0).unwrap();
    let quantized = QuantizedActivations {
        values: q_values.narrow(0, 1, 1).unwrap(),
        scales: q_scales.narrow(0, 1, 1).unwrap(),
    };
    let weight = Tensor::cat(&[&case["weight"]; 4], 0).unwrap();
    let scales = Tensor::cat(&[&case["weight_scale"]; 4], 0).unwrap();
    for n in [
        1usize, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 513,
    ] {
        let weight = weight.narrow(0, 128, n).unwrap();
        let scales = scales.narrow(0, 1, n.div_ceil(128)).unwrap();
        for mode in [ScaleAccumulation::Separate, ScaleAccumulation::Combined] {
            let baseline = project_with_mode(&quantized, &weight, &scales, false, mode)
                .unwrap()
                .values;
            for requested in profiles() {
                let plan = DecodePlan::new(&weight, requested).unwrap();
                let actual = project_with_kernels(
                    &quantized,
                    &weight,
                    &scales,
                    true,
                    mode,
                    Fp8PrefillKernel::default(),
                    plan.effective,
                )
                .unwrap();
                assert_eq!(
                    values(&actual.values),
                    values(&baseline),
                    "N={n}, {requested}"
                );
            }
        }
    }
}

/// Aligned-vector decode must reject unsupported views before enqueue. Invalid
/// activations must still reach the normal invalid-logit gate as nonfinite data.
#[test]
fn fp8_decode_rejects_unaligned_views_and_propagates_nonfinite() {
    let device = Device::new_cuda(0).unwrap();
    let case = fixture(1, "sglang_w8a8", &device);
    let q = quantize(&case["input"].narrow(0, 0, 1).unwrap()).unwrap();
    let bad = case["weight"]
        .flatten_all()
        .unwrap()
        .narrow(0, 1, 129 * 384)
        .unwrap()
        .reshape((129, 384))
        .unwrap();
    assert!(
        project_with_kernels(
            &q,
            &bad,
            &case["weight_scale"],
            false,
            ScaleAccumulation::Separate,
            Fp8PrefillKernel::default(),
            Fp8DecodeKernel::Pipeline64
        )
        .is_err()
    );
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut raw = vec![0.25f32; 384];
        raw[3] = invalid;
        let input = Tensor::from_vec(raw, (1, 384), &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let q = quantize(&input).unwrap();
        for requested in profiles() {
            let plan = DecodePlan::new(&case["weight"], requested).unwrap();
            let output = project_with_kernels(
                &q,
                &case["weight"],
                &case["weight_scale"],
                false,
                ScaleAccumulation::Separate,
                Fp8PrefillKernel::default(),
                plan.effective,
            )
            .unwrap()
            .values;
            assert!(values(&output).iter().all(|x| !x.is_finite()));
        }
    }
}

/// Full trained projections gate every output against frozen SGLang and FP64,
/// and candidates against the exact original accumulator for both scale orders.
#[test]
#[ignore = "requires frozen M=1 reference root and explicit new report path"]
fn trained_fp8_decode_matches_frozen_math_and_baseline() {
    let root = PathBuf::from(std::env::var("TAU_FP8_DECODE_FIXTURE").unwrap());
    let device = Device::new_cuda(0).unwrap();
    let cases = trained_cases(&root, &device);
    let mut rows = Vec::new();
    for (index, case) in cases.iter().enumerate() {
        assert_eq!(case["input"].dim(0).unwrap(), 1);
        let quantized = quantize(&case["input"]).unwrap();
        let bytes = |t: &Tensor| {
            t.flatten_all()
                .unwrap()
                .to_vec1::<F8E4M3>()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bytes(&quantized.values), bytes(&case["quantized_input"]));
        assert_eq!(values(&quantized.scales), values(&case["input_scale"]));
        for mode in [ScaleAccumulation::Separate, ScaleAccumulation::Combined] {
            let expected = project_with_mode(
                &quantized,
                &case["weight"],
                &case["weight_scale"],
                false,
                mode,
            )
            .unwrap()
            .values;
            let baseline = values(&expected);
            let exact = values(&case["exact"]);
            let bound = values(&case["bound"]);
            assert!(
                baseline
                    .iter()
                    .zip(exact.iter().zip(&bound))
                    .all(|(a, (e, b))| (a - e).abs() <= *b)
            );
            let rounded = values(
                &expected
                    .to_dtype(DType::BF16)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap(),
            );
            let golden = values(&case["output"].to_dtype(DType::F32).unwrap());
            assert!(
                rounded
                    .iter()
                    .zip(golden.iter().zip(&bound))
                    .all(|(a, (e, b))| (a - e).abs() <= 2. * b)
            );
            for requested in profiles() {
                let plan = DecodePlan::new(&case["weight"], requested).unwrap();
                let output = project_with_kernels(
                    &quantized,
                    &case["weight"],
                    &case["weight_scale"],
                    true,
                    mode,
                    Fp8PrefillKernel::default(),
                    plan.effective,
                )
                .unwrap();
                let observed = values(&output.values);
                assert_eq!(
                    observed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    baseline.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
                let receipt = output.receipt.unwrap().to_vec1::<u32>().unwrap();
                assert_eq!(
                    receipt,
                    [
                        0x4650384d,
                        1,
                        case["weight"].dim(0).unwrap() as u32,
                        case["input"].dim(1).unwrap() as u32,
                        mode as u32,
                        plan.effective as u32
                    ]
                );
                rows.push(
                    serde_json::json!({"case": index,"mode": format!("{mode:?}"),
                    "requested": requested.to_string(),
                    "effective": plan.effective.to_string(),
                    "passed": true}),
                );
            }
        }
    }
    let report = serde_json::json!({"passed": true,"rows": rows});
    let path = PathBuf::from(std::env::var("TAU_FP8_DECODE_REPORT").unwrap());
    assert!(!path.exists());
    std::fs::write(path, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
}

/// Replays the first attention-context discrepancy through the identical FP32
/// sigmoid gate, actual E4M3 quantizer and output projection. This causal control
/// separates small accumulation roundoff from later FP8-code amplification.
#[test]
#[ignore = "requires explicit trained model/trace paths and CUDA 0"]
fn diagnoses_attention_quantization_amplification() {
    use crate::components::gated_attention::sigmoid_mul_fp32;
    use candle::Module;
    // SAFETY: All retained operands and launches stay on this private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let root = PathBuf::from(std::env::var("TAU_NUMERICS_MODEL").unwrap());
    let trace = PathBuf::from(std::env::var("TAU_NUMERICS_TRACE").unwrap());
    let eager =
        candle::safetensors::load(trace.join("eager-step-16.safetensors"), &device)
            .unwrap();
    let prepared =
        candle::safetensors::load(trace.join("prepared-step-16.safetensors"), &device)
            .unwrap();
    let raw = &eager["layer-27-attention-query-gate"];
    let dim = raw.dim(3).unwrap() / 2;
    let gate = raw
        .narrow(3, dim, dim)
        .unwrap()
        .reshape((1, 1, raw.elem_count() / 2))
        .unwrap()
        .contiguous()
        .unwrap();
    let context = |t: &std::collections::HashMap<String, Tensor>| {
        t["layer-27-attention-context"].contiguous().unwrap()
    };
    let a = sigmoid_mul_fp32(&context(&eager), &gate).unwrap();
    let b = sigmoid_mul_fp32(&context(&prepared), &gate).unwrap();
    let width = a.elem_count();
    let qa = quantize(&a.reshape((1, width)).unwrap()).unwrap();
    let qb = quantize(&b.reshape((1, width)).unwrap()).unwrap();
    let (av, bv) = (
        qa.values.to_vec2::<F8E4M3>().unwrap(),
        qb.values.to_vec2::<F8E4M3>().unwrap(),
    );
    let bytes = |v: &Vec<Vec<F8E4M3>>| {
        v.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>()
    };
    let (av, bv) = (bytes(&av), bytes(&bv));
    let different = av.iter().zip(&bv).filter(|(a, b)| a != b).count();
    let checkpoint = crate::loader::checkpoint::ModelCheckpoint::open(&root).unwrap();
    let hidden = eager["layer-27-input"].elem_count();
    let linear = crate::components::Linear::load(
        width,
        hidden,
        false,
        true,
        Fp8PrefillKernel::default(),
        Fp8DecodeKernel::Auto,
        checkpoint
            .var_builder(DType::BF16, &device)
            .pp("model.language_model.layers.27.self_attn.o_proj"),
    )
    .unwrap();
    let outa = linear.forward(&a).unwrap();
    let outb = linear.forward(&b).unwrap();
    let read = |t: &Tensor| {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    assert_eq!(read(&outa), read(&eager["layer-27-mixer"]));
    assert_eq!(read(&outb), read(&prepared["layer-27-mixer"]));
    assert!(different > 0, "FP8 amplification hypothesis not reproduced");
    let changed = read(&outa)
        .iter()
        .zip(read(&outb))
        .filter(|(a, b)| **a != *b)
        .count();
    let report = serde_json::json!({"different_fp8_codes":different,
        "different_gate_values":read(&a).iter().zip(read(&b))
            .filter(|(a,b)|**a!=*b).count(),
        "different_scales":read(&qa.scales).iter().zip(read(&qb.scales))
            .filter(|(a,b)|**a!=*b).count(),
        "different_projection_outputs":changed,
        "both_saved_mixer_outputs_reproduced_exactly":true});
    eprintln!("FP8 amplification proof: {report}");
    std::fs::write(
        trace.join("fp8-amplification.json"),
        serde_json::to_vec_pretty(&report).unwrap(),
    )
    .unwrap();
}
