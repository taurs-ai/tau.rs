//! Frozen SGLang W8A8 and independent FP64 gates, established before integration.

use super::*;
use candle::Device;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::PathBuf;

mod decode;
mod prefill;
mod prepared;
mod storage;

/// Reads explicitly selected immutable artifacts and verifies each payload hash.
fn trained_cases(
    root: &std::path::Path,
    device: &Device,
) -> Vec<HashMap<String, Tensor>> {
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("reference.json")).unwrap())
            .unwrap();
    manifest["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| {
            let path = root.join(case["file"].as_str().unwrap());
            assert_eq!(
                format!("{:x}", Sha256::digest(std::fs::read(&path).unwrap())),
                case["sha256"].as_str().unwrap()
            );
            candle::safetensors::load(path, device).unwrap()
        })
        .collect()
}

mod prefill_model;

/// Loads immutable reference payloads; their identities are checked before CUDA
/// execution so corrupt goldens cannot make a candidate appear correct.
fn fixture(
    index: usize,
    directory: &str,
    device: &Device,
) -> std::collections::HashMap<String, Tensor> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src/components/linear/fixtures")
        .join(directory);
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("reference.json")).unwrap())
            .unwrap();
    let case = &manifest["cases"][index];
    let path = root.join(case["file"].as_str().unwrap());
    let digest = format!("{:x}", Sha256::digest(std::fs::read(&path).unwrap()));
    assert_eq!(digest, case["sha256"].as_str().unwrap());
    candle::safetensors::load(path, device).unwrap()
}

/// Quantizer bits and scale grids are exact contracts, independently of GEMM
/// tolerance. Zero groups, row tails and production K=2560 are represented.
#[test]
fn fp8_dynamic_quantization_matches_sglang_bits_and_scales() {
    let device = Device::new_cuda(0).unwrap();
    for (directory, index) in [("sglang_w8a8", 4), ("sglang_w8a8_trained", 6)]
        .into_iter()
        .flat_map(|(name, count)| (0..count).map(move |i| (name, i)))
    {
        let tensors = fixture(index, directory, &device);
        let quantized = quantize(&tensors["input"]).unwrap();
        let bytes = |tensor: &Tensor| {
            tensor
                .flatten_all()
                .unwrap()
                .to_vec1::<float8::F8E4M3>()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        let actual = bytes(&quantized.values);
        let expected = bytes(&tensors["quantized_input"]);
        let mismatches = actual
            .iter()
            .zip(&expected)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .take(5)
            .collect::<Vec<_>>();
        assert!(mismatches.is_empty(), "case {index}: {mismatches:?}");
        assert_eq!(
            quantized
                .scales
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            tensors["input_scale"]
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        );
    }
}

/// Device receipts prove FP8 MMA ran. Every output is bounded against an
/// independent FP64 result, and against SGLang's BF16 output boundary.
#[test]
fn fp8_mma_matches_sglang_and_independent_math_without_weight_expansion() {
    let device = Device::new_cuda(0).unwrap();
    for (directory, index) in [("sglang_w8a8", 4), ("sglang_w8a8_trained", 6)]
        .into_iter()
        .flat_map(|(name, count)| (0..count).map(move |i| (name, i)))
    {
        let tensors = fixture(index, directory, &device);
        let quantized = quantize(&tensors["input"]).unwrap();
        let output = project(
            &quantized,
            &tensors["weight"],
            &tensors["weight_scale"],
            true,
        )
        .unwrap();
        let receipt = output.receipt.unwrap().to_vec1::<u32>().unwrap();
        let (m, k) = tensors["input"].dims2().unwrap();
        let n = tensors["weight"].dim(0).unwrap();
        assert_eq!(receipt, [0x4650_384d, m as u32, n as u32, k as u32, 0, 0]);
        let values = |t: &Tensor| {
            t.to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        let actual = values(&output.values);
        let expected = values(&tensors["exact"]);
        let sglang = values(&tensors["output"]);
        let bounds = values(&tensors["bound"]);
        let rounded = values(&output.values.to_dtype(DType::BF16).unwrap());
        assert!(
            rounded.iter().zip(&sglang).all(|(a, b)| a == b),
            "{directory}/{index}: BF16 storage differs from frozen SGLang"
        );
        for i in 0..actual.len() {
            assert!(
                (actual[i] - expected[i]).abs() <= bounds[i],
                "case {index}, output {i}: {} vs {}",
                actual[i],
                expected[i]
            );
            assert!(
                (rounded[i] - sglang[i]).abs() <= 2. * bounds[i],
                "case {index}, SGLang output {i}"
            );
        }
    }
}

/// Missing scales, incorrect block axes and an unsupported activation width
/// must fail before enqueue; an ordinary BF16 GEMM cannot hide a failed FP8 path.
#[test]
fn fp8_projection_rejects_incompatible_storage_and_scale_geometry() {
    let device = Device::new_cuda(0).unwrap();
    let tensors = fixture(1, "sglang_w8a8", &device);
    let quantized = quantize(&tensors["input"]).unwrap();
    let wrong_scale = Tensor::zeros((3, 2), DType::F32, &device).unwrap();
    assert!(project(&quantized, &tensors["weight"], &wrong_scale, false).is_err());
    assert!(
        project(
            &quantized,
            &Tensor::zeros(tensors["weight"].shape(), DType::BF16, &device).unwrap(),
            &tensors["weight_scale"],
            false
        )
        .is_err()
    );
    let tail = Tensor::zeros((1, 129), DType::BF16, &device).unwrap();
    assert!(quantize(&tail).is_err());
}

/// A wrong scale grid must produce a detectable mathematical failure; stable
/// A/B/A replay must preserve every input/weight/scale byte and bounded residency.
#[test]
fn fp8_replay_is_immutable_bounded_and_rejects_corrupted_scales() {
    let device = Device::new_cuda(0).unwrap();
    let tensors = fixture(1, "sglang_w8a8", &device);
    let input = &tensors["input"];
    let weight = &tensors["weight"];
    let scale = &tensors["weight_scale"];
    let values = |t: &Tensor| {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let weight_before = weight
        .flatten_all()
        .unwrap()
        .to_vec1::<float8::F8E4M3>()
        .unwrap();
    let input_before = values(input);
    let scale_before = values(scale);
    let quantized = quantize(input).unwrap();
    let wrong =
        project(&quantized, weight, &scale.affine(2., 0.).unwrap(), false).unwrap();
    let exact = values(&tensors["exact"]);
    let bounds = values(&tensors["bound"]);
    assert!(
        values(&wrong.values)
            .iter()
            .zip(exact.iter().zip(&bounds))
            .any(|(a, (b, bound))| (a - b).abs() > *bound)
    );
    drop(wrong);
    let baseline = values(&linear_fp8(input, weight, scale).unwrap());
    let other = fixture(3, "sglang_w8a8", &device);
    let context = device
        .as_cuda_device()
        .unwrap()
        .cuda_stream()
        .context()
        .clone();
    for kernel in prefill::selected_kernels() {
        let run = |input: &Tensor, weight: &Tensor, scale: &Tensor| {
            linear_fp8_with_kernel(
                input,
                weight,
                scale,
                ScaleAccumulation::Separate,
                kernel,
            )
            .unwrap()
        };
        let run_other =
            || run(&other["input"], &other["weight"], &other["weight_scale"]);
        for _ in 0..8 {
            drop(run_other());
            drop(run(input, weight, scale));
        }
        device.synchronize().unwrap();
        let before = context.mem_get_info().unwrap().0;
        for _ in 0..128 {
            drop(run_other());
            assert_eq!(values(&run(input, weight, scale)), baseline);
        }
        device.synchronize().unwrap();
        let after = context.mem_get_info().unwrap().0;
        assert!(
            after + 2 * 1024 * 1024 >= before,
            "{kernel}: repeated FP8 projections grew residency: {before} -> {after}"
        );
    }
    assert_eq!(values(input), input_before);
    assert_eq!(values(scale), scale_before);
    assert_eq!(
        weight
            .flatten_all()
            .unwrap()
            .to_vec1::<float8::F8E4M3>()
            .unwrap(),
        weight_before
    );
}

/// Fused gate/up owns concatenated native weights/scales, avoiding a permanent
/// expanded-weight copy while preserving each output block's original bytes.
#[test]
fn fp8_native_output_row_packing_preserves_projection_values() {
    let device = Device::new_cuda(0).unwrap();
    let tensors = fixture(3, "sglang_w8a8", &device);
    let layer = crate::components::Linear::from_parts(
        tensors["weight"].clone(),
        Some(tensors["weight_scale"].clone()),
        None,
    )
    .unwrap()
    .with_fp8_prefill_kernel(crate::Fp8PrefillKernel::Baseline)
    .unwrap();
    let packed = crate::components::Linear::concatenate(&layer, &layer).unwrap();
    assert_eq!(packed.weight().dtype(), DType::F8E4M3);
    let (first, second) = packed.split_output(128).unwrap();
    assert!(packed.split_output(129).is_err());
    let output = packed.forward_fp32(&tensors["input"]).unwrap();
    let original = layer.forward_fp32(&tensors["input"]).unwrap();
    for offset in [0, 128] {
        assert_eq!(
            output
                .narrow(1, offset, 128)
                .unwrap()
                .contiguous()
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            original.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
    }
    drop(packed);
    assert_eq!(first.weight().dims(), second.weight().dims());
    assert_eq!(
        first
            .forward_fp32(&tensors["input"])
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap(),
        original.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    );
}

/// Unsupported nonfinite activations must propagate an invalid result to the
/// model's existing logit validation, never a plausible saturated finite answer.
#[test]
fn fp8_nonfinite_activations_remain_invalid() {
    let device = Device::new_cuda(0).unwrap();
    let tensors = fixture(2, "sglang_w8a8", &device);
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut input = vec![0.25f32; 256];
        input[3] = invalid;
        let input = Tensor::from_vec(input, (1, 256), &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let output =
            linear_fp8(&input, &tensors["weight"], &tensors["weight_scale"]).unwrap();
        assert!(
            output
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .iter()
                .all(|value| !value.is_finite())
        );
    }
}

/// A legal partial output block must mask N tails without reading another scale
/// row or writing padded columns. Repeating one known row gives an independent
/// exact answer while retaining a real production activation width.
#[test]
fn fp8_projection_masks_partial_output_blocks() {
    let device = Device::new_cuda(0).unwrap();
    let tensors = fixture(3, "sglang_w8a8", &device);
    let weight = Tensor::cat(
        &[
            &tensors["weight"],
            &tensors["weight"].narrow(0, 0, 1).unwrap(),
        ],
        0,
    )
    .unwrap();
    let scales =
        Tensor::cat(&[&tensors["weight_scale"], &tensors["weight_scale"]], 0).unwrap();
    let expected = linear_fp8(
        &tensors["input"],
        &tensors["weight"],
        &tensors["weight_scale"],
    )
    .unwrap();
    let actual = linear_fp8(&tensors["input"], &weight, &scales).unwrap();
    assert_eq!(actual.dims(), [3, 129]);
    let values = |t: Tensor| {
        t.contiguous()
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    assert_eq!(
        values(actual.narrow(1, 0, 128).unwrap()),
        values(expected.clone())
    );
    assert_eq!(
        values(actual.narrow(1, 128, 1).unwrap()),
        values(expected.narrow(1, 0, 1).unwrap())
    );
}
