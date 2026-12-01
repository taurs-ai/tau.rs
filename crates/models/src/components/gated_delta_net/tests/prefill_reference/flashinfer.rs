use super::*;

/// Checks live input replacement and state publication through Tau's prepared
/// launcher across short, fixed and long live spans of the SM120 image.
#[test]
#[ignore = "requires the variable-length FlashInfer SM120 bundle and CUDA GPU 0"]
fn flashinfer_variable_span_replays_with_fresh_operands_and_carried_state() {
    use crate::components::PreparedProgram;
    use crate::components::cuda::program::PreparedExecution;

    // SAFETY: This test owns the non-tracked CUDA device and serializes
    // initialization, input writes, eager calls and replay on its stream.
    let device = unsafe { crate::new_capture_device(0) }.unwrap();
    use candle::cuda_backend::cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT;

    let multiprocessors = device
        .as_cuda_device()
        .unwrap()
        .cuda_stream()
        .context()
        .attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        .unwrap();
    let backend = tau_cuda_kernels::FlashInferGdn::configured_for(
        120,
        32,
        usize::try_from(multiprocessors).unwrap(),
    )
    .expect("set TAU_FLASHINFER_LIBRARY to the SM120 test bundle");
    assert!(
        backend.supports_tokens(2),
        "requires short spans in the variable-length bundle"
    );

    let channels = 64 * 128;
    let history = patterned_bf16((1, channels, 4), 7, 0.01, &device);
    let weight = patterned_bf16((channels, 1, 4), 23, 0.03, &device);
    let state_shape = (1, 32, 128, 128);
    let seed = |phase| {
        patterned_bf16(state_shape, phase, 0.002, &device)
            .to_dtype(DType::F32)
            .unwrap()
    };

    for tokens in [2, 3, 65, 193, 255, 256, 257, 1036, 2047, 2048] {
        let make_input =
            |phase| patterned_bf16((1, tokens, channels + 16), phase, 0.02, &device);
        let packed = Var::from_tensor(&make_input(3)).unwrap();
        let input = packed
            .narrow(2, 8, channels)
            .unwrap()
            .transpose(1, 2)
            .unwrap();
        let initial = Var::from_tensor(&seed(7)).unwrap();
        let alpha = Tensor::full(0.98_f32, (1, tokens, 32), &device).unwrap();
        let beta = Tensor::full(0.25_f32, (1, tokens, 32), &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let mut program = PreparedProgram::new(&device).unwrap();
        let (readout, final_state) = program
            .gdn_flashinfer_direct(
                backend,
                &input,
                &history,
                &weight,
                [&alpha, &beta],
                &initial,
                true,
                false,
            )
            .unwrap();
        assert_eq!(readout.dims(), [1, tokens, 32, 128]);
        let mut execution = PreparedExecution::new(program);
        execution.run().unwrap();
        device.synchronize().unwrap();
        execution.ensure_capture().unwrap();
        assert_eq!(execution.allocation_nodes().unwrap(), 0);

        let mut first_output = None;
        for (phase, seed_phase) in [(3, 7), (19, 11), (3, 7)] {
            packed.set(&make_input(phase)).unwrap();
            let expected_initial = seed(seed_phase);
            initial.set(&expected_initial).unwrap();
            execution.run().unwrap();
            let expected_readout = readout.copy().unwrap();
            let expected_state = final_state.copy().unwrap();

            let poison =
                Tensor::full(f32::NAN, readout.shape().clone(), &device).unwrap();
            PreparedProgram::copy_now(&poison, &readout).unwrap();
            let poison =
                Tensor::full(f32::NAN, final_state.shape().clone(), &device).unwrap();
            PreparedProgram::copy_now(&poison, &final_state).unwrap();
            execution.replay().unwrap();
            assert_tensor_exact(&readout, &expected_readout);
            assert_tensor_exact(&final_state, &expected_state);
            assert_tensor_exact(&initial, &expected_initial);

            match &first_output {
                None => first_output = Some(expected_readout),
                Some(first) if phase == 3 => assert_tensor_exact(&readout, first),
                Some(first) => assert_ne!(flat(&readout), flat(first)),
            }
        }
    }
}
