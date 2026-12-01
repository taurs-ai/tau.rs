use super::*;

/// Both production Z strides must match the packed control through eager and
/// graph execution, including replay after the original projection is updated.
#[test]
fn strided_gdn_z_matches_packed_norm_and_replays_without_copy() {
    use crate::components::{CapturedGraph, graph_node_types};
    use candle::cuda_backend::cudarc::driver::sys;
    use half::bf16;

    // SAFETY: The test owns all operands and work on this private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let gain = Tensor::from_vec(
        (0..128)
            .map(|col| 0.2 + col as f32 * 0.01491)
            .collect::<Vec<_>>(),
        128,
        &device,
    )
    .unwrap();
    let gains = [gain.clone(), gain.to_dtype(DType::BF16).unwrap()];
    for heads in [32, 48] {
        let gate_width = heads * 128;
        let offset = (32 + heads) * 128;
        let stride = offset + gate_width;
        for tokens in [256, 2, 255, 3, 12, 54, 63, 64, 65] {
            let packed = |phase| {
                let mut values = vec![bf16::NAN; (tokens + 1) * stride];
                for (token, row) in values.chunks_exact_mut(stride).skip(1).enumerate()
                {
                    for (col, value) in row[offset..].iter_mut().enumerate() {
                        let pattern = (23 * token + 13 * col + phase) % 193;
                        *value = bf16::from_f32((pattern as f32 - 96.0) * 0.03719);
                    }
                }
                Tensor::from_vec(values, (1, tokens + 1, stride), &device).unwrap()
            };
            let raw = packed(7);
            let gate = raw
                .narrow(1, 1, tokens)
                .unwrap()
                .narrow(2, offset, gate_width)
                .unwrap();
            let shape = (1, tokens, heads, 128);
            let input = Tensor::from_vec(
                (0..tokens * gate_width)
                    .map(|i| ((i * 43 % 201) as f32 - 100.0) * 0.00837)
                    .collect::<Vec<_>>(),
                shape,
                &device,
            )
            .unwrap();

            for weight in &gains {
                let mut before = PreparedProgram::new(&device).unwrap();
                let compact =
                    before.materialize(&gate).unwrap().reshape(shape).unwrap();
                let expected = before.gdn_norm(&input, &compact, weight, 1e-6).unwrap();
                let mut after = PreparedProgram::new(&device).unwrap();
                let actual = after
                    .gdn_norm_strided_z(&input, &gate, weight, 1e-6)
                    .unwrap();
                assert_eq!(before.operation_count(), 2);
                assert_eq!(after.operation_count(), 1);
                PreparedProgram::copy_now(&packed(7), &raw).unwrap();
                before.run().unwrap();
                after.run().unwrap();
                exact(&expected, &actual);

                // SAFETY: The warmed program retains its operands for the graph's lifetime.
                let mut graph =
                    unsafe { CapturedGraph::capture(&device, || after.run()) }.unwrap();
                assert_eq!(graph.allocation_nodes().unwrap(), 0);
                assert_eq!(
                    graph_node_types(&graph)
                        [&sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL],
                    1
                );
                for phase in [41, 7] {
                    let next = packed(phase);
                    PreparedProgram::copy_now(&next, &raw).unwrap();
                    before.run().unwrap();
                    graph.replay().unwrap();
                    graph.synchronize().unwrap();
                    exact(&expected, &actual);
                    exact(&next, &raw);
                }
            }
        }
    }
}

/// Invalid projected views and scratch aliases must fail during binding.
#[test]
fn strided_gdn_z_rejects_invalid_operands_before_enqueue() {
    use candle::op::BackpropOp;
    use candle::{CudaStorage, Device, Storage};
    use half::bf16;

    // SAFETY: The test owns the private stream and never enqueues invalid views.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let x = Tensor::zeros((1, 2, 1, 128), DType::F32, &device).unwrap();
    let z = Tensor::zeros((1, 2, 128), DType::BF16, &device).unwrap();
    let gain = Tensor::ones(128, DType::F32, &device).unwrap();
    let resources = ProgramResources::new(&device).unwrap();
    let buffers = ProgramBuffers::new(&device);
    let mut program = PreparedProgram::with_buffers(resources, buffers.clone());

    let bad_feature_stride = z.reshape((1, 128, 2)).unwrap().transpose(1, 2).unwrap();
    let bad_token_stride = z
        .narrow(1, 0, 1)
        .unwrap()
        .broadcast_as((1, 2, 128))
        .unwrap();
    let wrong_device = Tensor::zeros((1, 2, 128), DType::BF16, &Device::Cpu).unwrap();
    let short = z.narrow(2, 0, 127).unwrap();
    let wrong_dtype = z.to_dtype(DType::F32).unwrap();
    for bad in [
        &bad_feature_stride,
        &bad_token_stride,
        &wrong_device,
        &short,
        &wrong_dtype,
    ] {
        assert!(program.gdn_norm_strided_z(&x, bad, &gain, 1e-6).is_err());
    }
    for epsilon in [0.0, 1e-100, f64::INFINITY, f64::NAN, -1e-6] {
        assert!(program.gdn_norm_strided_z(&x, &z, &gain, epsilon).is_err());
    }

    let cuda = device.as_cuda_device().unwrap();
    let small = cuda.cuda_stream().alloc_zeros::<bf16>(128).unwrap();
    // Deliberately wrap a too-small allocation to exercise the extent check.
    let out_of_bounds = Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(small, cuda.clone())),
        (1, 2, 128),
        BackpropOp::none(),
        false,
    );
    let error = program
        .gdn_norm_strided_z(&x, &out_of_bounds, &gain, 1e-6)
        .unwrap_err();
    assert!(error.to_string().contains("view exceeds storage"));

    let small = cuda.cuda_stream().alloc_zeros::<f32>(1).unwrap();
    let oversized = Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(small, cuda.clone())),
        (1, 1, 1 << 24, 128),
        BackpropOp::none(),
        false,
    );
    let error = program
        .gdn_norm_strided_z(&oversized, &z, &gain, 1e-6)
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("invalid prepared GDN Z row count")
    );

    buffers.borrow_mut().rewind(true);
    let aliased = program.buffer((1, 2, 128)).unwrap();
    buffers.borrow_mut().rewind(false);
    let error = program
        .gdn_norm_strided_z(&x, &aliased, &gain, 1e-6)
        .unwrap_err();
    assert!(error.to_string().contains("aliases output"));
    assert_eq!(program.operation_count(), 0);
}
