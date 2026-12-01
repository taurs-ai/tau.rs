use super::*;

/// Checks the ordinary BF16 producer against separate native convolution,
/// activation and preparation across dense/MoE Q/K policies and graph replays.
#[test]
fn legacy_projected_gdn_matches_separate_bf16_producer_bits() {
    use crate::components::CapturedGraph;
    // SAFETY: Inputs and the captured output are all owned on this private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let cases: &[(usize, usize, usize)] =
        if std::env::var_os("TAU_TEST_GDN_LEGACY_SMALL").is_some() {
            &[(13, 2, 4)]
        } else {
            &[(13, 2, 4), (256, 16, 32)]
        };
    for &(tokens, kh, vh) in cases {
        let channels = (2 * kh + vh) * 128;
        let tensor = |shape: (usize, usize, usize), seed: usize, denom: f32| {
            let len = shape.0 * shape.1 * shape.2;
            let data = (0..len)
                .map(|i| (((i * 41 + i / 113 + seed * 23) % 251) as f32 - 125.) / denom)
                .collect::<Vec<_>>();
            Tensor::from_vec(data, shape, &device)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
        };
        let raw = tensor((1, tokens + 2, channels + 13), 5, 59.)
            .narrow(1, 1, tokens)
            .unwrap()
            .narrow(2, 3, channels)
            .unwrap()
            .transpose(1, 2)
            .unwrap();
        let history = tensor((1, channels + 2, 4), 13, 79.)
            .narrow(1, 1, channels)
            .unwrap();
        let weights = tensor((channels + 2, 1, 4), 19, 109.)
            .narrow(0, 1, channels)
            .unwrap();
        let alpha = Tensor::full(0.74f32, (1, tokens, vh), &device).unwrap();
        let beta = tensor((1, tokens, vh), 29, 127.);
        let saved =
            [&raw, &history, &weights, &alpha, &beta].map(|t| t.copy().unwrap());
        for round in [false, true] {
            let filtered =
                prefill_convolution_cuda(&raw, &history, &weights, true, true).unwrap();
            let mut separate = PreparedProgram::new(&device).unwrap();
            let expected = separate
                .gdn_prepare(&filtered, &alpha, &beta, kh, vh, round)
                .unwrap();
            let mut fused = PreparedProgram::new(&device).unwrap();
            let actual = fused
                .gdn_legacy_convolution_prepare(
                    &raw,
                    &history,
                    &weights,
                    [&alpha, &beta],
                    (kh, vh),
                    round,
                )
                .unwrap();
            separate.run().unwrap();
            fused.run().unwrap();
            exact(&actual, &expected);
            // SAFETY: Replay reuses fixed buffer addresses on the same stream.
            let mut graph =
                unsafe { CapturedGraph::capture(&device, || fused.run()) }.unwrap();
            assert_eq!(graph.allocation_nodes().unwrap(), 0);
            for gain in [0.32f32, 0.67, 0.32] {
                let value = Tensor::full(gain, alpha.shape(), &device).unwrap();
                PreparedProgram::copy_now(&value, &alpha).unwrap();
                separate.run().unwrap();
                graph.replay().unwrap();
                exact(&actual, &expected);
            }
            PreparedProgram::copy_now(&saved[3], &alpha).unwrap();
        }
        for (actual, expected) in [&raw, &history, &weights, &alpha, &beta]
            .into_iter()
            .zip(&saved)
        {
            exact(actual, expected);
        }
    }
}

/// Fused filtering/grouped normalization must preserve every packed element and
/// all sources across replay, offset views, normalized-Q/K policies and tails.
#[test]
fn projected_gdn_preparation_matches_separate_stages_on_dynamic_inputs() {
    // SAFETY: Programs and all input updates are serialized on this stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    for (tokens, kh, vh) in [(2, 1, 1), (17, 2, 4), (65, 16, 32), (257, 16, 48)] {
        let channels = (2 * kh + vh) * 128;
        let values = (0..(tokens + 2) * (channels + 13))
            .map(|i| ((i * 17 % 127) as f32 - 63.) / 64.)
            .collect::<Vec<_>>();
        let input = Tensor::from_vec(values, (1, tokens + 2, channels + 13), &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap()
            .narrow(1, 1, tokens)
            .unwrap()
            .narrow(2, 3, channels)
            .unwrap()
            .transpose(1, 2)
            .unwrap();
        let history = Tensor::full(0.03f32, (1, channels, 4), &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let weight = Tensor::full(-0.07f32, (channels, 1, 4), &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let alpha = Tensor::full(0.83f32, (1, tokens, vh), &device).unwrap();
        let beta = Tensor::full(0.47f32, (1, tokens, vh), &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let saved = [
            input.copy().unwrap(),
            history.copy().unwrap(),
            weight.copy().unwrap(),
            alpha.copy().unwrap(),
            beta.copy().unwrap(),
        ];
        for round in [false, true] {
            let mut separate = PreparedProgram::new(&device).unwrap();
            let mixed = separate
                .gdn_convolution(&input, &history, &weight, true)
                .unwrap()
                .transpose(1, 2)
                .unwrap();
            let expected = separate
                .gdn_prepare(&mixed, &alpha, &beta, kh, vh, round)
                .unwrap();
            let mut fused = PreparedProgram::new(&device).unwrap();
            let actual = fused
                .gdn_convolution_prepare(
                    &input,
                    &history,
                    &weight,
                    [&alpha, &beta],
                    (kh, vh),
                    round,
                )
                .unwrap();
            for value in [0.47f32, 0.21, 0.47] {
                let next = Tensor::full(value, beta.shape(), &device)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                PreparedProgram::copy_now(&next, &beta).unwrap();
                separate.run().unwrap();
                fused.run().unwrap();
                exact(&actual, &expected);
            }
        }
        for (actual, expected) in
            [input, history, weight, alpha, beta].iter().zip(&saved)
        {
            exact(actual, expected);
        }
    }
}

/// Raw projected gates must reproduce the tensor expression's FP32 operations
/// and BF16 beta boundary for changing data, both gain storage dtypes and both
/// Q/K policies. Reusing programs checks that gates are not cached after setup.
#[test]
fn projected_gdn_gates_match_reference_expressions_on_dynamic_inputs() {
    // SAFETY: The test serializes all updates and programs on its private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    for (tokens, kh, vh) in [(2, 1, 1), (17, 2, 4), (65, 16, 32)] {
        let channels = (kh * 2 + vh) * 128;
        let input = Tensor::full(0.3f32, (1, tokens, channels), &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap()
            .transpose(1, 2)
            .unwrap();
        let history = Tensor::full(-0.1f32, (1, channels, 4), &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let weight = Tensor::full(0.1f32, (channels, 1, 4), &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let ba = Tensor::zeros((1, tokens, vh * 2), DType::BF16, &device).unwrap();
        let a_log = Tensor::from_vec(
            (0..vh)
                .map(|i| (i % 11) as f32 / 3. - 2.)
                .collect::<Vec<_>>(),
            vh,
            &device,
        )
        .unwrap();
        for dtype in [DType::BF16, DType::F32] {
            let bias = Tensor::from_vec(
                (0..vh)
                    .map(|i| (i % 7) as f32 / 3. - 1.)
                    .collect::<Vec<_>>(),
                vh,
                &device,
            )
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
            for round in [false, true] {
                let alpha =
                    Tensor::zeros((1, tokens, vh), DType::F32, &device).unwrap();
                let beta =
                    Tensor::zeros((1, tokens, vh), DType::BF16, &device).unwrap();
                let mut separate = PreparedProgram::new(&device).unwrap();
                let expected = separate
                    .gdn_convolution_prepare(
                        &input,
                        &history,
                        &weight,
                        [&alpha, &beta],
                        (kh, vh),
                        round,
                    )
                    .unwrap();
                let mut fused = PreparedProgram::new(&device).unwrap();
                let actual = fused
                    .gdn_projected_gates(
                        &input,
                        &history,
                        &weight,
                        [&ba, &bias, &a_log],
                        (kh, vh),
                        round,
                    )
                    .unwrap();
                for seed in [17, 31, 17] {
                    let next = Tensor::from_vec(
                        (0..tokens * vh * 2)
                            .map(|i| ((i * seed % 127) as f32 - 63.) / 4.)
                            .collect::<Vec<_>>(),
                        (1, tokens, vh * 2),
                        &device,
                    )
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                    PreparedProgram::copy_now(&next, &ba).unwrap();
                    let b = ba.narrow(2, 0, vh).unwrap().to_dtype(DType::F32).unwrap();
                    let expected_beta = candle_nn::ops::sigmoid(&b)
                        .unwrap()
                        .to_dtype(DType::BF16)
                        .unwrap();
                    let a = ba
                        .narrow(2, vh, vh)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap()
                        .broadcast_add(&bias.to_dtype(DType::F32).unwrap())
                        .unwrap();
                    let correction = (a.abs().unwrap().neg().unwrap().exp().unwrap()
                        + 1.)
                        .unwrap()
                        .log()
                        .unwrap();
                    let step = (a.maximum(0.).unwrap() + correction).unwrap();
                    let gain = a_log
                        .exp()
                        .unwrap()
                        .neg()
                        .unwrap()
                        .reshape((1, 1, vh))
                        .unwrap();
                    let expected_alpha =
                        step.broadcast_mul(&gain).unwrap().exp().unwrap();
                    PreparedProgram::copy_now(&expected_alpha, &alpha).unwrap();
                    PreparedProgram::copy_now(&expected_beta, &beta).unwrap();
                    separate.run().unwrap();
                    fused.run().unwrap();
                    exact(&actual, &expected);
                    exact(&ba, &next);
                }
            }
        }
    }
}

/// Invalid metadata or placement must fail before a partial program can enqueue
/// native writes. A valid append after each rejection still executes correctly.
#[test]
fn projected_gdn_gates_reject_invalid_sources_before_recording() {
    // SAFETY: This test owns all operations on one private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let input = Tensor::zeros((1, 384, 2), DType::BF16, &device)
        .unwrap()
        .transpose(1, 2)
        .unwrap()
        .contiguous()
        .unwrap()
        .transpose(1, 2)
        .unwrap();
    let history = Tensor::zeros((1, 384, 4), DType::BF16, &device).unwrap();
    let weight = Tensor::zeros((384, 1, 4), DType::BF16, &device).unwrap();
    let ba = Tensor::zeros((1, 2, 2), DType::BF16, &device).unwrap();
    let bias = Tensor::zeros(1, DType::F32, &device).unwrap();
    let a_log = Tensor::zeros(1, DType::F32, &device).unwrap();
    let wrong_shape = Tensor::zeros((1, 2, 3), DType::BF16, &device).unwrap();
    let wrong_dtype = ba.to_dtype(DType::F32).unwrap();
    let wrong_log = a_log.to_dtype(DType::BF16).unwrap();
    let cpu_bias = Tensor::zeros(1, DType::F32, &candle::Device::Cpu).unwrap();
    let mut program = PreparedProgram::new(&device).unwrap();
    for gates in [
        [&wrong_shape, &bias, &a_log],
        [&wrong_dtype, &bias, &a_log],
        [&ba, &bias, &wrong_log],
        [&ba, &cpu_bias, &a_log],
    ] {
        let count = program.operation_count();
        assert!(
            program
                .gdn_projected_gates(&input, &history, &weight, gates, (1, 1), true,)
                .is_err()
        );
        assert_eq!(program.operation_count(), count);
    }
    let output = program
        .gdn_projected_gates(
            &input,
            &history,
            &weight,
            [&ba, &bias, &a_log],
            (1, 1),
            true,
        )
        .unwrap();
    program.run().unwrap();
    assert!(
        output
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .all(|value| value.is_finite())
    );
}
