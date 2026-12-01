use super::*;

/// Exercise all three merge levels with a populated state and independent
/// token-ordered FP64 arithmetic on the active key/value coordinates.
#[test]
#[ignore = "requires a CUDA GPU with the BF16 B64 prefill kernel"]
fn hierarchical_b64_factors_match_ordered_fp64_across_merge_boundaries() {
    use crate::components::CapturedGraph;

    const TOKENS: usize = 256;
    const HEADS: usize = 32;
    const WIDTH: usize = 128;
    const PACKED: usize = 3 * WIDTH + 2;
    const FEATURES: [usize; 4] = [0, 19, 65, 127];
    let sample = |index: usize, divisor: f32| ((index % 31) as f32 - 15.) / divisor;
    let mut packed = vec![0.; TOKENS * HEADS * PACKED];
    let mut logs = vec![0.; TOKENS * HEADS];
    let mut initial = vec![0.; HEADS * WIDTH * WIDTH];
    let mut expected_readout = vec![0.; TOKENS * HEADS * WIDTH];
    let mut expected_state = vec![0.; HEADS * WIDTH * WIDTH];
    for head in 0..HEADS {
        let mut state = [[0.; FEATURES.len()]; FEATURES.len()];
        let index = |key: usize, value: usize| (head * WIDTH + key) * WIDTH + value;
        for (k, &key) in FEATURES.iter().enumerate() {
            for (v, &value) in FEATURES.iter().enumerate() {
                let start = sample(17 * head + 13 * k + 23 * v, 1100.);
                initial[index(key, value)] = start;
                state[k][v] = f64::from(start);
            }
        }
        for token in 0..TOKENS {
            let position = token * HEADS + head;
            let row = &mut packed[position * PACKED..(position + 1) * PACKED];
            let beta = 0.5 + sample(29 * token + 23 * head, 83.);
            let log = -0.013 + sample(13 * token + 29 * head, 1900.);
            logs[position] = log;
            row[PACKED - 2] = log.exp();
            row[PACKED - 1] = beta;
            let alpha = f64::from(log).exp();
            for (coordinate, &feature) in FEATURES.iter().enumerate() {
                let group = head / 2;
                row[feature] = sample(11 * token + 7 * group + 23 * coordinate, 760.);
                row[WIDTH + feature] =
                    0.17 + sample(17 * token + 3 * group + 19 * coordinate, 190.);
                row[2 * WIDTH + feature] =
                    sample(13 * token + 17 * head + 11 * coordinate, 41.);
            }
            for (v, &value) in FEATURES.iter().enumerate() {
                let mut predicted = 0.;
                for (k, &key) in FEATURES.iter().enumerate() {
                    state[k][v] *= alpha;
                    predicted += state[k][v] * f64::from(row[WIDTH + key]);
                }
                let residual =
                    f64::from(beta) * (f64::from(row[2 * WIDTH + value]) - predicted);
                let mut result = 0.;
                for (k, &key) in FEATURES.iter().enumerate() {
                    state[k][v] += residual * f64::from(row[WIDTH + key]);
                    result += state[k][v] * f64::from(row[key]);
                }
                expected_readout[position * WIDTH + value] = result;
            }
        }
        for (k, &key) in FEATURES.iter().enumerate() {
            for (v, &value) in FEATURES.iter().enumerate() {
                expected_state[index(key, value)] = state[k][v];
            }
        }
    }
    // SAFETY: The operands and output of both programs remain on this private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let packed = Tensor::from_vec(packed, (1, TOKENS, HEADS, PACKED), &device).unwrap();
    let logs = Tensor::from_vec(logs, (1, TOKENS, HEADS), &device).unwrap();
    let initial = Tensor::from_vec(initial, (1, HEADS, WIDTH, WIDTH), &device).unwrap();
    let mut program = PreparedProgram::new(&device).unwrap();
    let (readout, state) = program
        .gdn_bf16_b64_recurrence(&packed, &logs, &initial, false)
        .unwrap();
    program.run().unwrap();
    let check = |actual: &Tensor, expected: &[f64]| {
        let actual = actual.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(actual.len(), expected.len());
        for (i, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
            let error = (f64::from(actual) - expected).abs();
            assert!(
                error <= 2e-5 + 2e-4 * expected.abs(),
                "{i}: {actual} vs {expected}"
            );
        }
    };
    check(&readout, &expected_readout);
    check(&state, &expected_state);
    let eager_readout = readout.copy().unwrap();
    let eager_state = state.copy().unwrap();
    // SAFETY: The warmed program keeps its operands and scratch alive across replay.
    let mut graph =
        unsafe { CapturedGraph::capture(&device, || program.run()) }.unwrap();
    assert_eq!(graph.allocation_nodes().unwrap(), 0);
    PreparedProgram::zero_now(&readout).unwrap();
    PreparedProgram::zero_now(&state).unwrap();
    graph.replay().unwrap();
    graph.synchronize().unwrap();
    exact(&readout, &eager_readout);
    exact(&state, &eager_state);
}

/// Exercises the BF16 producer and TMA recurrence on the qualified C256 path.
/// Changing gates between replays requires the graph to consume the new panel.
#[test]
#[ignore = "requires the qualified SM120 BF16 GDN TMA path"]
fn ordered_gdn_panels_preserve_complete_state_and_replay() {
    use crate::GdnPrefillWarps::Two;
    use crate::components::CapturedGraph;
    use crate::test_support::tensor_capture::{self as capture, Value};

    // SAFETY: Operands and captured outputs stay on this private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let tensor = |shape: (usize, usize, usize), seed: usize, denom: f32| {
        let count = shape.0 * shape.1 * shape.2;
        let data = (0..count)
            .map(|i| (((i * 41 + i / 113 + seed * 23) % 251) as f32 - 125.) / denom)
            .collect::<Vec<_>>();
        Tensor::from_vec(data, shape, &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap()
    };
    let raw = tensor((1, 256, 8192), 5, 127.).transpose(1, 2).unwrap();
    let history = tensor((1, 8192, 4), 13, 251.);
    let weights = tensor((8192, 1, 4), 19, 251.);
    let alpha = Tensor::full(0.74f32, (1, 256, 32), &device).unwrap();
    let beta = tensor((1, 256, 32), 29, 127.);
    let initial = Tensor::full(0.001f32, (1, 32, 128, 128), &device).unwrap();
    let mut stock = PreparedProgram::new(&device).unwrap();
    let packed = stock
        .gdn_legacy_convolution_prepare(
            &raw,
            &history,
            &weights,
            [&alpha, &beta],
            (16, 32),
            false,
        )
        .unwrap();
    let expected = stock.gdn_recurrence(&packed, &initial, Two, false).unwrap();

    let mut candidate = PreparedProgram::new(&device).unwrap();
    let tail = raw.narrow(2, 0, 255).unwrap();
    assert!(
        candidate
            .try_gdn_tma_prefill(
                &tail,
                &history,
                &weights,
                [&alpha, &beta],
                (16, 32),
                false,
                &initial,
            )
            .unwrap()
            .is_none()
    );
    assert_eq!(candidate.operation_count(), 0);

    capture::begin_selected(vec!["gdn-tma-packed".to_owned()]);
    let actual = candidate.try_gdn_tma_prefill(
        &raw,
        &history,
        &weights,
        [&alpha, &beta],
        (16, 32),
        false,
        &initial,
    );
    let observations = capture::finish();
    let actual = actual.unwrap().expect("the qualified TMA maps must bind");
    let Value::Tensor(aligned) = &observations["gdn-tma-packed"] else {
        panic!("missing packed GDN panel observation");
    };
    stock.run().unwrap();
    candidate.run().unwrap();
    exact(&aligned.narrow(3, 0, 386).unwrap(), &packed);
    let padding = aligned.narrow(3, 386, 2).unwrap();
    exact(&padding, &padding.zeros_like().unwrap());
    exact(&actual.0, &expected.0);
    exact(&actual.1, &expected.1);

    // SAFETY: Capture references the same fixed views and bound descriptors.
    let mut graph =
        unsafe { CapturedGraph::capture(&device, || candidate.run()) }.unwrap();
    assert_eq!(graph.allocation_nodes().unwrap(), 0);
    for scale in [0.92f32, 0.56, 0.92] {
        let updated = Tensor::full(scale, alpha.shape(), &device).unwrap();
        PreparedProgram::copy_now(&updated, &alpha).unwrap();
        stock.run().unwrap();
        PreparedProgram::zero_now(&actual.0).unwrap();
        PreparedProgram::zero_now(&actual.1).unwrap();
        graph.replay().unwrap();
        exact(&actual.0, &expected.0);
        exact(&actual.1, &expected.1);
    }
}

/// A larger native planning shape must own enough storage for a subsequent
/// full 256-row block. Binding a live plan to the sealed bank cannot allocate.
#[test]
fn binds_compensated_chunk_after_larger_native_reservation() {
    use crate::components::{ProgramBuffers, ProgramResources};
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let resources = ProgramResources::for_execution(&device).unwrap();
    let bank = ProgramBuffers::new(&device);
    let input = Tensor::zeros((1, 512, 32, 386), DType::F32, &device).unwrap();
    let state = Tensor::zeros((1, 32, 128, 128), DType::F32, &device).unwrap();
    let logs = Tensor::zeros((1, 256, 32), DType::F32, &device).unwrap();
    let mut plan = PreparedProgram::with_buffers(resources.clone(), bank.clone());
    plan.gdn_recurrence(&input, &state, crate::GdnPrefillWarps::Two, true)
        .unwrap();
    drop(plan);
    let reserved = bank.borrow().tensor_bytes();
    bank.borrow_mut().rewind(false);
    let mut live = PreparedProgram::with_buffers(resources, bank.clone());
    let (readout, final_state) = live
        .gdn_block_recurrence(
            &input.narrow(1, 0, 256).unwrap(),
            &state,
            BlockDecay::Logs(&logs),
        )
        .unwrap();
    assert_eq!(readout.dims(), [1, 256, 32, 128]);
    assert_eq!(final_state.dims(), state.dims());
    assert_eq!(bank.borrow().tensor_bytes(), reserved);
}
