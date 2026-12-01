use super::*;

/// Checks the separate reduction handle and a graph replay of the BF16 GEMM.
#[test]
fn prepared_bf16_gemm_retains_the_fp32_reduction_policy_across_replay() {
    use super::super::blas::Bf16Reduction;
    use candle::cuda_backend::cudarc::cublas::sys::{cublasGetMathMode, cublasMath_t};

    // SAFETY: The test owns every operation on the private serialized stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let resources = ProgramResources::new(&device).unwrap();
    let standard = resources.blas().unwrap();
    let mode = |blas: &PreparedBlas| {
        let mut result = cublasMath_t::CUBLAS_DEFAULT_MATH;
        // SAFETY: The test retains a live handle and supplies writable storage.
        unsafe { cublasGetMathMode(*blas.handle.handle(), &mut result) }
            .result()
            .unwrap();
        result
    };
    let standard_mode = mode(&standard);
    let fp32 = resources.blas_with_reduction(Bf16Reduction::Fp32).unwrap();
    assert!(!Rc::ptr_eq(&standard, &fp32));
    assert!(Rc::ptr_eq(
        &fp32,
        &resources.blas_with_reduction(Bf16Reduction::Fp32).unwrap()
    ));
    assert_eq!(
        mode(&fp32),
        cublasMath_t::CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION
    );
    assert_eq!(mode(&standard), standard_mode);

    let input = Tensor::ones((257, 32), DType::BF16, &device).unwrap();
    let weight = Tensor::ones((32, 64), DType::BF16, &device).unwrap();
    let mut program = PreparedProgram::with_resources(resources);
    let output = program.matmul_fp32_reduction(&input, &weight).unwrap();
    assert_eq!(output.dtype(), DType::BF16);
    program.run().unwrap();
    let eager = values(&output);
    assert_eq!(eager, vec![32.; 257 * 64]);

    let mut execution = PreparedExecution::new(program);
    assert!(execution.ensure_capture().unwrap());
    assert_eq!(execution.allocation_nodes().unwrap(), 0);
    drop(fp32);
    execution.replay().unwrap();
    assert_eq!(values(&output), eager);
}

/// Independent operation lists share one library owner while retaining disjoint
/// output slots. Replaying A/B/A through both graphs proves the second capture
/// cannot replace or corrupt the workspace referenced by the first graph.
#[test]
fn prepared_programs_share_one_blas_workspace_across_capture_and_teardown() {
    // SAFETY: The test owns every operation on the private serialized stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let resources = ProgramResources::new(&device).unwrap();
    assert!(resources.blas_identity().is_none());
    let input = candle::Var::zeros((1, 1, 16), DType::BF16, &device).unwrap();
    let weight = Tensor::ones((24, 16), DType::BF16, &device).unwrap();
    let mut first = PreparedProgram::with_resources(Rc::clone(&resources));
    let mut second = PreparedProgram::with_resources(Rc::clone(&resources));
    let a = first.linear_weights(&input, &weight, None).unwrap();
    let b = second.linear_weights(&input, &weight, None).unwrap();
    assert!(Rc::ptr_eq(
        &first.prepared_blas().unwrap(),
        &second.prepared_blas().unwrap()
    ));
    assert_ne!(
        crate::components::graph_tensor_address(&a),
        crate::components::graph_tensor_address(&b)
    );
    first.run().unwrap();
    second.run().unwrap();
    device.synchronize().unwrap();
    let mut first = PreparedExecution::new(first);
    let mut second = PreparedExecution::new(second);
    assert!(first.replay().is_err());
    assert!(first.ensure_capture().unwrap());
    assert!(second.ensure_capture().unwrap());
    assert!(!first.ensure_capture().unwrap());
    assert_eq!(first.allocation_nodes().unwrap(), 0);
    assert_eq!(second.allocation_nodes().unwrap(), 0);
    drop(resources);
    for value in [1f32, -3., 0., 1.] {
        input
            .set(
                &Tensor::full(value, input.shape(), &device)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap(),
            )
            .unwrap();
        first.replay().unwrap();
        second.replay().unwrap();
        assert_eq!(values(&a), vec![value * 16.; 24]);
        assert_eq!(values(&a), values(&b));
    }
    drop(first);
    second.replay().unwrap();
    assert_eq!(values(&b), vec![16.; 24]);
}

/// Stream policy is checked before any library workspace or graph is created.
#[test]
fn prepared_resources_reject_cpu_and_tracked_devices() {
    assert!(ProgramResources::new(&candle::Device::Cpu).is_err());
    let device = candle::Device::new_cuda(0).unwrap();
    assert!(ProgramResources::new(&device).is_err());
}

/// Uncaptured execution supports the caller's tracked CUDA stream without
/// mutating its policy. Its buffers/guards remain valid across repeated writes;
/// capture on that same tracked device must still be rejected.
#[test]
fn uncaptured_program_keeps_tracking_and_rejects_capture() {
    let device = candle::Device::new_cuda(0).unwrap();
    assert!(device.as_cuda_device().unwrap().is_event_tracking());
    let resources = ProgramResources::for_execution(&device).unwrap();
    let input = candle::Var::zeros((1, 1, 16), DType::BF16, &device).unwrap();
    let weight = Tensor::ones((24, 16), DType::BF16, &device).unwrap();
    let mut program = PreparedProgram::with_resources(resources);
    let output = program.linear_weights(&input, &weight, None).unwrap();
    // Exercise the native operation bridge as well as cuBLAS: its retained read
    // guards must remain live until the queued output write has been submitted.
    let doubled = program.add(&output, &output).unwrap();
    let mut execution = PreparedExecution::new(program);
    for value in [1f32, -2., 0., 3., 1.] {
        input
            .set(
                &Tensor::full(value, input.shape(), &device)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap(),
            )
            .unwrap();
        execution.run().unwrap();
        assert_eq!(values(&output), vec![value * 16.; 24]);
        assert_eq!(values(&doubled), vec![value * 32.; 24]);
    }
    assert!(execution.ensure_capture().is_err());
    assert!(device.as_cuda_device().unwrap().is_event_tracking());
}
