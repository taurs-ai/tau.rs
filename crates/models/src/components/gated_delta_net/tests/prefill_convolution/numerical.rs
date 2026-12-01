//! BF16 convolution accuracy against the unoptimized native FP32 expression.

use super::*;
use crate::components::gated_delta_net::cuda::prefill_convolution_cuda;

/// Bound each rounding stage rather than comparing two BF16 reduction orders.
fn assert_matches_fp32(
    input: &Tensor,
    history: &Tensor,
    weights: &Tensor,
    output: &Tensor,
    next: &Tensor,
) {
    let (batch, channels, tokens) = input.dims3().unwrap();
    assert_eq!(batch, 1);
    let (golden, golden_next) = convolved(
        &input.to_dtype(DType::F32).unwrap(),
        &history.to_dtype(DType::F32).unwrap(),
        &weights.to_dtype(DType::F32).unwrap(),
    );
    assert_eq!(golden.dtype(), DType::F32);
    let native =
        prefill_convolution_cuda(input, history, weights, false, false).unwrap();
    let activated =
        prefill_convolution_cuda(input, history, weights, true, false).unwrap();
    // The activation and history handoff still obey exact invariants.
    assert_tensor_exact(output, &activated);
    assert_eq!(next.dtype(), history.dtype());
    assert_tensor_exact(&next.to_dtype(DType::F32).unwrap(), &golden_next);
    let x = values(input);
    let h = values(history);
    let w = values(weights);
    let raw = values(&native);
    let expected_raw = values(&golden);
    let actual = values(output);
    let expected = values(&golden.silu().unwrap());
    let u = bf16::EPSILON.to_f32() / 2.;
    // FP32 SiLU implementations can round their exponent and division
    // differently. The only BF16 rounding of the activated value is its store.
    let activation_roundoff = 8. * f32::EPSILON;
    let subnormal_roundoff = f32::from_bits(1 << 15); // Half of 2^-133.
    let mut max_raw_error = 0f32;
    let mut max_output_error = 0f32;
    for i in 0..channels * tokens {
        let channel = i / tokens;
        let token = i % tokens;
        let sum_abs_products: f32 = (0..4)
            .map(|tap| {
                let position = token + 1 + tap;
                let sample = if position < 4 {
                    h[channel * 4 + position]
                } else {
                    x[channel * tokens + position - 4]
                };
                (sample * w[channel * 4 + tap]).abs()
            })
            .sum();
        // BF16 products are exactly representable in FP32 for these fixtures.
        // Two four-term FP32 sums can use different trees. 4*epsilon*sum|p|
        // bounds both trees' accumulation error; u bounds the BF16 cast.
        let accumulation = 4. * f32::EPSILON * sum_abs_products;
        let raw_bound =
            u * expected_raw[i].abs() + (1. + u) * accumulation + subnormal_roundoff;
        let raw_error = (raw[i] - expected_raw[i]).abs();
        // |SiLU'| < 1.1. Propagate the FP32 accumulation difference and
        // activation roundoff through one BF16 store.
        let output_bound = (1. + u)
            * (1.1 * accumulation + activation_roundoff * expected[i].abs())
            + u * expected[i].abs()
            + subnormal_roundoff;
        let output_error = (actual[i] - expected[i]).abs();
        assert!(
            raw[i].is_finite() && expected_raw[i].is_finite() && raw_error <= raw_bound,
            "convolution[{i}]: {} versus FP32 {}, error={raw_error}, \
             bound={raw_bound}",
            raw[i],
            expected_raw[i]
        );
        assert!(
            actual[i].is_finite()
                && expected[i].is_finite()
                && output_error <= output_bound,
            "activated convolution[{i}]: {} versus FP32 {}, \
             error={output_error}, bound={output_bound}",
            actual[i],
            expected[i]
        );
        max_raw_error = max_raw_error.max(raw_error);
        max_output_error = max_output_error.max(output_error);
    }
    eprintln!(
        "FP32_CONVOLUTION tokens={tokens} max_raw_error={max_raw_error:e} \
         max_output_error={max_output_error:e}"
    );
}

#[test]
fn prefill_convolution_matches_native_fp32_with_mixed_magnitudes() {
    let device = Device::new_cuda(0).unwrap();
    let channels = 8192;
    let mut state = 42u64;
    let mut random = |count| -> Vec<bf16> {
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let mantissa = (state >> 32) as i32 as f32 / i32::MAX as f32;
                bf16::from_f32(mantissa * 2f32.powi(((state >> 55) % 12) as i32 - 8))
            })
            .collect()
    };
    for tokens in [2, 3, 4, 27, 511, 512, 513] {
        let mut layer = layer(channels, 4, &device);
        layer.conv_weight =
            Tensor::from_vec(random(channels * 4), (channels, 1, 4), &device).unwrap();
        let input =
            Tensor::from_vec(random(channels * tokens), (1, tokens, channels), &device)
                .unwrap()
                .transpose(1, 2)
                .unwrap();
        let history =
            Tensor::from_vec(random(channels * 4), (1, channels, 4), &device).unwrap();
        let saved_input = input.copy().unwrap();
        let saved_history = history.copy().unwrap();
        let saved_weights = layer.conv_weight.copy().unwrap();
        layer.conv_state = Some(history.clone());
        let actual = layer.causal_convolution(&input).unwrap();
        assert_tensor_exact(&input, &saved_input);
        assert_tensor_exact(&history, &saved_history);
        assert_tensor_exact(&layer.conv_weight, &saved_weights);
        assert_matches_fp32(
            &input,
            &history,
            &layer.conv_weight,
            &actual,
            layer.conv_state.as_ref().unwrap(),
        );
    }
}

#[test]
fn prefill_convolution_matches_fp32_at_bf16_midpoints() {
    let device = Device::new_cuda(0).unwrap();
    // Reduced from B200's 8192-channel, 511-token failure. Pairwise FP32 lands
    // above the BF16 midpoint; another FP32 tree lands exactly on the midpoint.
    let samples = [185f32 / 512., -75. / 65536., -45. / 1024., 1.2890625];
    let weights = [73f32 / 8388608., 45. / 16384., -167. / 128., -23. / 1024.];
    let products = std::array::from_fn::<_, 4, _>(|i| samples[i] * weights[i]);
    let pairwise = (products[0] + products[1]) + (products[2] + products[3]);
    let sequential = products.iter().sum::<f32>();
    assert_ne!(bf16::from_f32(pairwise), bf16::from_f32(sequential));
    let mut layer = layer(1, 4, &device);
    layer.conv_weight = Tensor::from_vec(weights.to_vec(), (1, 1, 4), &device)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let history = Tensor::new(&[[[0., samples[0], samples[1], samples[2]]]], &device)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    for tokens in [2, 3, 4, 27, 511, 512, 513] {
        let mut data = vec![bf16::ZERO; tokens];
        data[0] = bf16::from_f32(samples[3]);
        let input = Tensor::from_vec(data, (1, 1, tokens), &device).unwrap();
        layer.conv_state = Some(history.clone());
        let actual = layer.causal_convolution(&input).unwrap();
        assert_matches_fp32(
            &input,
            &history,
            &layer.conv_weight,
            &actual,
            layer.conv_state.as_ref().unwrap(),
        );
    }
}

/// Physical token-major storage must preserve the logical convolution contract,
/// explicit BF16 products and immutable strided inputs, including one-token tails.
#[test]
fn reference_convolution_token_major_matches_portable_product_rounding() {
    let device = Device::new_cuda(0).unwrap();
    for (channels, tokens) in [(3, 1), (129, 2), (384, 17), (384, 65), (384, 256)] {
        let input = strided(channels, tokens, 3, &device);
        let history = strided(channels, 4, 7, &device);
        let weight = patterned((channels, 1, 4), 11, &device);
        let saved_input = input.copy().unwrap();
        let saved_history = history.copy().unwrap();
        let expected = convolution::forward_with_precision(
            &input,
            &weight,
            Some(&history),
            Activation::Silu,
            false,
            true,
            false,
        )
        .unwrap();
        let actual =
            cuda::reference_convolution_cuda(&input, &history, &weight).unwrap();
        assert_eq!(actual.dims(), [1, channels, tokens]);
        assert_eq!(actual.stride(), [channels * tokens, 1, channels]);
        assert_tensor_exact(&actual, &expected.0);
        assert_tensor_exact(&input, &saved_input);
        assert_tensor_exact(&history, &saved_history);
    }
}

/// Exercises physical layout, FP32 SiLU and raw-history immutability against
/// the existing CUDA implementation over nonzero input and history offsets.
#[test]
fn legacy_token_major_convolution_matches_channel_major_bits() {
    let device = Device::new_cuda(0).unwrap();
    let cases: &[(usize, usize)] =
        if std::env::var_os("TAU_TEST_GDN_LEGACY_SMALL").is_some() {
            &[(129, 2), (384, 17)]
        } else {
            &[(129, 2), (384, 17), (8192, 256)]
        };
    for &(channels, tokens) in cases {
        let input = strided(channels, tokens, 3, &device);
        let history = strided(channels, 4, 7, &device);
        let weight = patterned((channels, 1, 4), 11, &device);
        let saved_input = input.copy().unwrap();
        let saved_history = history.copy().unwrap();
        let expected =
            cuda::prefill_convolution_cuda(&input, &history, &weight, true, false)
                .unwrap();
        let filtered =
            cuda::prefill_convolution_cuda(&input, &history, &weight, true, true)
                .unwrap();
        assert_eq!(filtered.dims(), [1, tokens, channels]);
        assert!(filtered.is_contiguous());
        let activated = filtered.transpose(1, 2).unwrap();
        assert_eq!(activated.stride(), [tokens * channels, 1, channels]);
        assert_tensor_exact(&activated, &expected);
        if (channels, tokens) == (8192, 256) {
            for (qualified, expected_stride) in
                [(false, expected.stride()), (true, activated.stride())]
            {
                let (actual, raw) = convolution::forward_with_precision(
                    &input,
                    &weight,
                    Some(&history),
                    Activation::Silu,
                    true,
                    false,
                    qualified,
                )
                .unwrap();
                assert_eq!(actual.stride(), expected_stride);
                assert_tensor_exact(&actual, &expected);
                assert_tensor_exact(&raw, &input.narrow(2, tokens - 4, 4).unwrap());
            }
        }
        assert_tensor_exact(&input, &saved_input);
        assert_tensor_exact(&history, &saved_history);
    }
}

#[test]
fn prefill_convolution_matches_scalar_and_fp32_reference() {
    let device = Device::new_cuda(0).unwrap();
    for channels in [1, 7, 33, 8192, 10240] {
        let mut layer = layer(channels, 4, &device);
        let lengths: &[usize] = if channels > 33 {
            &[2, 27, 512, 513]
        } else {
            &[1, 2, 3, 4, 27, 511, 512, 513]
        };
        for &tokens in lengths {
            let input = strided(channels, tokens, tokens, &device);
            let history = strided(channels, 4, 5, &device);
            check(&mut layer, &input, &history);
        }
    }
}

#[test]
fn prefill_convolution_preserves_tap_order_and_keeps_fp32_through_silu() {
    let device = Device::new_cuda(0).unwrap();
    let mut layer = layer(1, 4, &device);
    let input = Tensor::zeros((1, 1, 5), DType::BF16, &device).unwrap();
    let history = Tensor::new(&[[[0f32, 1.0, 1.0 / 256.0, 0.0]]], &device)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    layer.conv_weight = Tensor::new(&[[[1f32, 1.0, 0.0, 0.0]]], &device)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    check(&mut layer, &input, &history);
    let (rounded, _) = convolved(&input, &history, &layer.conv_weight);
    let legacy = rounded.silu().unwrap();
    let unrounded = 1.0f32 + 1.0 / 256.0;
    let decode_rounding = bf16::from_f32(unrounded / (1.0 + (-unrounded).exp()));
    assert_ne!(values(&legacy)[0], decode_rounding.to_f32());
    layer.conv_state = Some(history.clone());
    assert_eq!(
        values(&layer.causal_convolution(&input).unwrap())[0],
        decode_rounding.to_f32()
    );
    for tap in 0..4 {
        let mut weights = vec![bf16::ZERO; 4];
        weights[tap] = bf16::ONE;
        layer.conv_weight = Tensor::from_vec(weights, (1, 1, 4), &device).unwrap();
        check(&mut layer, &strided(1, 7, 11, &device), &history);
    }
    layer.conv_weight =
        Tensor::new(&[[[16f32, -16.0, 1.0 / 128.0, -1.0 / 64.0]]], &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
    check(
        &mut layer,
        &strided(1, 27, 9, &device),
        &strided(1, 4, 3, &device),
    );
    // A production-width failure reduced to one channel: pairwise FP32 addition
    // crosses a BF16 rounding boundary that sequential accumulation does not.
    // Exercise every relevant token-count regime, including two-token tails.
    let history = Tensor::new(&[[[0f32, 1.484375, -1.5859375, -0.65234375]]], &device)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    layer.conv_weight = Tensor::new(
        &[[[-3.265625f32, -1.3984375, -4.03125, 0.001663208]]],
        &device,
    )
    .unwrap()
    .to_dtype(DType::BF16)
    .unwrap();
    for tokens in [2, 3, 4, 27, 511, 512, 513] {
        let mut data = vec![bf16::ZERO; tokens];
        data[0] = bf16::from_f32(0.003112793);
        let input = Tensor::from_vec(data, (1, 1, tokens), &device).unwrap();
        let initial = values(&history);
        let filter = values(&layer.conv_weight);
        let p = [
            initial[1] * filter[0],
            initial[2] * filter[1],
            initial[3] * filter[2],
            values(&input)[0] * filter[3],
        ];
        let sum = (p[0] + p[1]) + (p[2] + p[3]);
        let expected = bf16::from_f32(sum / (1. + (-sum).exp())).to_f32();
        let (_, next) = reference(&input, &history, &layer.conv_weight);
        layer.conv_state = Some(history.clone());
        assert_eq!(
            values(&layer.causal_convolution(&input).unwrap())[0],
            expected
        );
        assert_tensor_exact(layer.conv_state.as_ref().unwrap(), &next);
    }
}

/// Pins the distinct FP8 prefill arithmetic against actual trained SGLang
/// convolution outputs. Raw history and every tail value remain exact.
#[test]
fn fp8_prefill_convolution_matches_sglang_product_storage_contract() {
    use sha2::{Digest, Sha256};
    let device = Device::new_cuda(0).unwrap();
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src/components/gated_delta_net/fixtures/sglang_fp8_convolution");
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("reference.json")).unwrap())
            .unwrap();
    for case in manifest["cases"].as_array().unwrap() {
        let path = root.join(case["file"].as_str().unwrap());
        assert_eq!(
            format!("{:x}", Sha256::digest(std::fs::read(&path).unwrap())),
            case["sha256"].as_str().unwrap()
        );
        let tensors = candle::safetensors::load(path, &device).unwrap();
        let (actual, next) = convolution::forward_with_precision(
            &tensors["input"],
            &tensors["weight"],
            Some(&tensors["history"]),
            Activation::Silu,
            true,
            true,
            false,
        )
        .unwrap();
        let values = |tensor: &Tensor| {
            tensor
                .flatten_all()
                .unwrap()
                .to_vec1::<half::bf16>()
                .unwrap()
        };
        assert_eq!(values(&actual), values(&tensors["output"]));
        assert_eq!(
            values(&next.narrow(2, 1, 3).unwrap().contiguous().unwrap()),
            values(&tensors["final_state"])
        );
    }
}
