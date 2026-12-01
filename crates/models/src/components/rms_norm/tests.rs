use super::*;
use candle::Device;
use std::collections::HashMap;

/// Replays a trained BF16 residual from the B200 trace on any local device.
/// The expected norm is the observed reference MLP input; the stored sum
/// still uses BF16. The rounded-sum control exposes the precision boundary.
fn check_residual_norm_fp32_sum(device: &Device) {
    let tensors = candle::safetensors::load_buffer(
        include_bytes!("fixtures/bf16_residual_norm_sm100.safetensors"),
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
    let residual = tensors["residual"].to_dtype(DType::F32).unwrap();
    let branch = tensors["branch"].to_dtype(DType::F32).unwrap();
    let sum = (&residual + &branch).unwrap();
    let stored_sum = sum.to_dtype(DType::BF16).unwrap();
    assert_eq!(bits(&stored_sum), bits(&tensors["stored_sum"]));

    let norm =
        CenteredRmsNorm::from_weight_for_test(tensors["gain"].clone(), 1e-6, false);
    let expected = bits(&tensors["expected"]);
    let normalized = norm.forward(&sum).unwrap().to_dtype(DType::BF16).unwrap();
    assert_eq!(bits(&normalized), expected);
    assert_ne!(bits(&norm.forward(&stored_sum).unwrap()), expected);
}

#[test]
fn residual_norm_fp32_sum_matches_frozen_reference_on_cpu() {
    check_residual_norm_fp32_sum(&Device::Cpu);
}

#[test]
fn residual_norm_fp32_sum_matches_frozen_reference_on_cuda() {
    check_residual_norm_fp32_sum(&Device::new_cuda(0).unwrap());
}

/// Loading resolves the policy before any forward/capture, without timing GPU
/// work. CPU/reference execution does not need a CUDA vector preference.
#[test]
fn vector_policy_is_resolved_during_layer_construction() {
    for device in [Device::Cpu, Device::new_cuda(0).unwrap()] {
        for size in [1, 2, 3, 4, 256, 2560, 5120] {
            let weight = Tensor::zeros(size, DType::F32, &device).unwrap();
            let vb = VarBuilder::from_tensors(
                HashMap::from([("weight".to_owned(), weight)]),
                DType::F32,
                &device,
            );
            let layer = CenteredRmsNorm::new(size, 1e-6, true, vb).unwrap();
            let expected = if device.is_cuda() {
                RmsNormVectorBytes::Auto
            } else {
                RmsNormVectorBytes::Scalar
            };
            assert_eq!(layer.preferred_vector_bytes, expected);
            assert_eq!(layer.clone().preferred_vector_bytes, expected);
        }
    }
}
