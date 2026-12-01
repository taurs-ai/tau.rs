//! Independent oracles for the decoder's retained FP32 residual policy.

use super::CenteredRmsNorm;
use super::cuda::{
    fp32_residual_add_cuda, fp32_residual_norm_cuda, supports_fp32_residual_norm,
};
use crate::components::{PreparedExecution, PreparedProgram, new_capture_device};
use candle::{DType, Device, Tensor, Var};
use half::bf16;
use tau_cuda_kernels::RmsNormVectorBytes;

const EPSILON: f64 = 1e-6;

fn f32_values(tensor: &Tensor) -> Vec<f32> {
    tensor
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

fn assert_sum(tensor: &Tensor, expected: &[f32]) {
    assert_eq!(tensor.dtype(), DType::F32);
    assert_eq!(tensor.elem_count(), expected.len());
    for (index, (actual, reference)) in
        f32_values(tensor).iter().zip(expected).enumerate()
    {
        assert_eq!(actual.to_bits(), reference.to_bits(), "carry at {index}");
    }
}

/// Evaluate the centered norm in FP64 and round directly to BF16. A one-ULP
/// output difference allows legitimate FP32 reduction-order variation.
fn assert_norm(tensor: &Tensor, residual: &[f32], weight: &[f32]) {
    assert_eq!(tensor.dtype(), DType::BF16);
    assert_eq!(tensor.dims().last(), Some(&weight.len()));
    let actual = f32_values(tensor);
    assert_eq!(actual.len(), residual.len());
    for (row_index, (row, actual)) in residual
        .chunks_exact(weight.len())
        .zip(actual.chunks_exact(weight.len()))
        .enumerate()
    {
        let power = row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
        let rms = (power / weight.len() as f64 + EPSILON).sqrt();
        for (column, ((&x, &gain), &actual)) in
            row.iter().zip(weight).zip(actual).enumerate()
        {
            let reference =
                bf16::from_f64(f64::from(x) / rms * (1.0 + f64::from(gain)));
            assert!(
                actual.is_finite()
                    && (actual == reference.to_f32()
                        || bf16::from_f32(actual)
                            .to_bits()
                            .abs_diff(reference.to_bits())
                            <= 1),
                "norm at {row_index}/{column}: {actual} != {}",
                reference.to_f32(),
            );
        }
    }
}

fn oracle_add(residual: &[f32], branch: &[f32]) -> Vec<f32> {
    assert_eq!(residual.len(), branch.len());
    // BF16 operands are already widened exactly on readback.
    residual.iter().zip(branch).map(|(&x, &b)| x + b).collect()
}

fn patterned(
    count: usize,
    offset: usize,
    phase: usize,
    dtype: DType,
    device: &Device,
) -> Tensor {
    let values = (0..count + offset)
        .map(|i| ((i * 37 + phase) % 113) as f32 / 59.0 - 0.85)
        .collect::<Vec<_>>();
    Tensor::new(values, device)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
        .narrow(0, offset, count)
        .unwrap()
}

#[test]
fn fp32_residual_precision_preserves_sub_bf16_bits_across_both_adds_on_cpu() {
    let device = &Device::Cpu;
    let residual = Tensor::new(&[1.0f32, -1.0, 1.0, 2.0], device).unwrap();
    let mixer = Tensor::new(&[0.00390625f32, -0.00390625, -1.0, 0.0], device)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let ffn = Tensor::new(&[-1.0f32, 1.0, 0.0625, -0.5], device)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let weight = Tensor::new(&[0.25f32, 0.125, -0.25, 0.5], device)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let norm = CenteredRmsNorm::from_weight_for_test(weight.clone(), EPSILON, false);

    let (post_mixer, mlp_input) = norm
        .add_fp32_residual_and_normalize(&residual, &mixer)
        .unwrap();
    // Exact BF16 midpoint, retained as FP32 rather than rounded by a short
    // decimal spelling. Keep the original oracle value's bit pattern.
    let midpoint = f32::from_bits(0x3f80_8000);
    let expected = [midpoint, -midpoint, 0.0, 2.0];
    assert_sum(&post_mixer, &expected);
    assert_norm(&mlp_input, &expected, &f32_values(&weight));
    let post_ffn = norm.add_fp32_residual(&post_mixer, &ffn).unwrap();
    let expected = [0.00390625, -0.00390625, 0.0625, 1.5];
    assert_sum(&post_ffn, &expected);

    let hidden = norm.normalize_fp32_residual(&post_ffn).unwrap();
    assert_norm(&hidden, &expected, &f32_values(&weight));
    let bf16_store = f32_values(&post_mixer.to_dtype(DType::BF16).unwrap());
    let rounded_control = oracle_add(&bf16_store, &f32_values(&ffn));
    assert_eq!(rounded_control[..2], [0.0, 0.0]);
    assert_ne!(f32_values(&hidden)[0], 0.0);
}

#[test]
fn fp32_residual_precision_matches_frozen_b200_norm_on_cpu() {
    let tensors = candle::safetensors::load_buffer(
        include_bytes!("fixtures/bf16_residual_norm_sm100.safetensors"),
        &Device::Cpu,
    )
    .unwrap();
    let weight = tensors["gain"].clone();
    let norm = CenteredRmsNorm::from_weight_for_test(weight.clone(), EPSILON, false);
    let residual = tensors["residual"].to_dtype(DType::F32).unwrap();
    let branch = &tensors["branch"];
    let (sum, normalized) = norm
        .add_fp32_residual_and_normalize(&residual, branch)
        .unwrap();
    let expected_sum = oracle_add(&f32_values(&residual), &f32_values(branch));
    assert_sum(&sum, &expected_sum);
    assert_norm(&normalized, &expected_sum, &f32_values(&weight));
    assert_eq!(f32_values(&normalized), f32_values(&tensors["expected"]));
    assert_eq!(
        f32_values(&sum.to_dtype(DType::BF16).unwrap()),
        f32_values(&tensors["stored_sum"]),
    );
}

#[test]
fn fp32_residual_precision_native_handles_scalar_vector_and_sliced_rows() {
    let device = Device::new_cuda(0).unwrap();
    for (rows, width) in [(1, 37), (3, 2048), (1, 2560), (5, 5120)] {
        for (offset, vector) in [
            (0, RmsNormVectorBytes::Scalar),
            (0, RmsNormVectorBytes::Bytes4),
            (0, RmsNormVectorBytes::Bytes8),
            (0, RmsNormVectorBytes::Bytes16),
            (1, RmsNormVectorBytes::Bytes16),
        ] {
            let shape = (1, rows, width);
            let input = patterned(rows * width, offset, 2, DType::F32, &device)
                .reshape(shape)
                .unwrap();
            let branch = patterned(rows * width, offset, 53, DType::BF16, &device)
                .reshape(shape)
                .unwrap();
            let weight = patterned(width, offset, 97, DType::BF16, &device);
            let operands =
                [f32_values(&input), f32_values(&branch), f32_values(&weight)];
            let expected = oracle_add(&operands[0], &operands[1]);
            assert!(supports_fp32_residual_norm(
                &input,
                Some(&branch),
                &weight,
                EPSILON
            ));
            let run = |access| {
                fp32_residual_norm_cuda(&input, Some(&branch), &weight, EPSILON, access)
            };
            let result = run(vector);
            let access = if vector != RmsNormVectorBytes::Scalar
                && (offset != 0 || width == 37)
            {
                assert!(
                    result.is_err(),
                    "exact vector request must reject unsupported layout"
                );
                RmsNormVectorBytes::Auto
            } else {
                vector
            };
            let (sum, normalized) = if access == vector {
                result.unwrap()
            } else {
                run(access).unwrap()
            };
            assert_eq!(sum.dims(), input.dims());
            assert_sum(&sum, &expected);
            assert_norm(&normalized, &expected, &operands[2]);
            let post_ffn = fp32_residual_add_cuda(&sum, &branch).unwrap();
            let expected = oracle_add(&expected, &operands[1]);
            assert_sum(&post_ffn, &expected);
            let (carried, hidden) =
                fp32_residual_norm_cuda(&post_ffn, None, &weight, EPSILON, access)
                    .unwrap();
            assert_sum(&carried, &expected);
            assert_norm(&hidden, &expected, &operands[2]);
            assert_eq!(
                [f32_values(&input), f32_values(&branch), f32_values(&weight)],
                operands,
            );
        }
    }
}

#[test]
fn fp32_residual_precision_prepared_cuda_graph_replays_both_adds_and_final_norm() {
    // SAFETY: Every allocation and replay remains on the serialized private stream.
    let device = unsafe { new_capture_device(0) }.unwrap();
    let shape = (1, 3, 2560);
    let residual = Var::zeros(shape, DType::F32, &device).unwrap();
    let mixer = Var::zeros(shape, DType::BF16, &device).unwrap();
    let ffn = Var::zeros(shape, DType::BF16, &device).unwrap();
    let gain = patterned(shape.2, 0, 61, DType::BF16, &device);
    let vector = RmsNormVectorBytes::Bytes16;
    let mut program = PreparedProgram::new(&device).unwrap();
    let (post_mixer, mlp_input) = program
        .fp32_residual_norm(&residual, Some(&mixer), &gain, EPSILON, vector)
        .unwrap();
    let post_ffn = program.fp32_residual_add(&post_mixer, &ffn).unwrap();
    let (_, final_hidden) = program
        .fp32_residual_norm(&post_ffn, None, &gain, EPSILON, vector)
        .unwrap();
    let mut execution = PreparedExecution::new(program);
    execution.run().unwrap();
    device.synchronize().unwrap();
    assert!(execution.ensure_capture().unwrap());
    assert_eq!(execution.allocation_nodes().unwrap(), 0);
    assert!(!execution.ensure_capture().unwrap());

    let gain = f32_values(&gain);
    let mut first = None;
    for phase in [3, 71, 3] {
        let count = shape.0 * shape.1 * shape.2;
        for (slot, offset, dtype) in [
            (&residual, 0, DType::F32),
            (&mixer, 11, DType::BF16),
            (&ffn, 29, DType::BF16),
        ] {
            let input = patterned(count, 0, phase + offset, dtype, &device)
                .reshape(shape)
                .unwrap();
            slot.set(&input).unwrap();
        }
        let expected = oracle_add(&f32_values(&residual), &f32_values(&mixer));
        execution.replay().unwrap();
        device.synchronize().unwrap();
        assert_sum(&post_mixer, &expected);
        assert_norm(&mlp_input, &expected, &gain);
        let expected = oracle_add(&expected, &f32_values(&ffn));
        assert_sum(&post_ffn, &expected);
        assert_norm(&final_hidden, &expected, &gain);
        let observed = f32_values(&final_hidden);
        match &first {
            None => first = Some(observed),
            Some(first) if phase == 3 => assert_eq!(&observed, first),
            Some(first) => assert_ne!(&observed, first),
        }
    }
}

#[test]
fn fp32_residual_precision_rejects_broadcasting_and_mismatched_branches() {
    let device = Device::Cpu;
    let x = Tensor::zeros((1, 1, 32), DType::F32, &device).unwrap();
    let weight = Tensor::zeros(32, DType::BF16, &device).unwrap();
    let norm = CenteredRmsNorm::from_weight_for_test(weight, EPSILON, false);
    let wrong_shape = Tensor::zeros((1, 1, 1), DType::BF16, &device).unwrap();
    assert!(
        norm.add_fp32_residual_and_normalize(&x, &wrong_shape)
            .is_err()
    );
    assert!(norm.add_fp32_residual_and_normalize(&x, &x).is_err());
    let wrong_weight = Tensor::zeros(1, DType::BF16, &device).unwrap();
    let wrong_norm =
        CenteredRmsNorm::from_weight_for_test(wrong_weight, EPSILON, false);
    assert!(wrong_norm.normalize_fp32_residual(&x).is_err());
}
