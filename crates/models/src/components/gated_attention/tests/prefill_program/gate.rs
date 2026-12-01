use super::*;

/// Checks both packed-gate policies against the original prepared launches,
/// including reuse of sealed BF16 slots and updated operands on graph replay.
#[test]
fn prepared_packed_attention_gate_preserves_projection_and_replay() {
    use crate::components::{CapturedGraph, graph_node_types};
    use candle::cuda_backend::cudarc::driver::sys;
    use half::bf16;

    // SAFETY: Operands, arena and graph are retained on this private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let resources = ProgramResources::new(&device).unwrap();
    let dim = 256;
    for heads in [16, 24] {
        let width = heads * dim;
        let weight = Tensor::from_vec(
            (0..width * 16)
                .map(|i| bf16::from_f32(((i * 7 % 31) as f32 - 15.) / 128.))
                .collect::<Vec<_>>(),
            (1, width, 16),
            &device,
        )
        .unwrap();
        for fp32 in [false, true] {
            let buffers = ProgramBuffers::new(&device);
            for rows in [256, 2, 12, 33, 65, 255] {
                let projection = |phase: usize| {
                    let values = (0..rows * heads * 2 * dim)
                        .map(|i| {
                            if i % (2 * dim) < dim {
                                bf16::NAN
                            } else {
                                let x = (i * 37 + phase) % 521;
                                bf16::from_f32((x as f32 - 260.) * 0.06231)
                            }
                        })
                        .collect::<Vec<_>>();
                    Tensor::from_vec(values, (1, rows, heads, 2 * dim), &device)
                        .unwrap()
                };
                let qg = Tensor::zeros((2, rows, heads, 2 * dim), DType::BF16, &device)
                    .unwrap()
                    .narrow(0, 1, 1)
                    .unwrap();
                let context = Tensor::from_vec(
                    (0..2 * heads * rows * dim)
                        .map(|i| bf16::from_f32(((i * 13 % 255) as f32 - 127.) / 99.))
                        .collect::<Vec<_>>(),
                    (2, heads, rows, dim),
                    &device,
                )
                .unwrap()
                .narrow(0, 1, 1)
                .unwrap();
                let shape = (1, rows, width);
                let mut before = PreparedProgram::new(&device).unwrap();
                let gate = before
                    .materialize(&qg.narrow(3, dim, dim).unwrap())
                    .unwrap()
                    .reshape(shape)
                    .unwrap();
                let compact = before
                    .materialize(&context.transpose(1, 2).unwrap())
                    .unwrap()
                    .reshape(shape)
                    .unwrap();
                let expected = if fp32 {
                    let output = before.buffer(shape).unwrap();
                    before
                        .elementwise(
                            7,
                            &[&compact, &gate],
                            output,
                            rows * width,
                            rows * width,
                            0,
                            false,
                        )
                        .unwrap()
                } else {
                    let sigmoid = before.unary("usigmoid", &gate).unwrap();
                    before.binary("bmul", &compact, &sigmoid).unwrap()
                };
                let reference = before.matmul(&expected, &weight).unwrap();

                buffers.borrow_mut().rewind(rows == 256);
                let slots = buffers.borrow().identities();
                let mut after =
                    PreparedProgram::with_buffers(resources.clone(), buffers.clone());
                for _ in 0..2 {
                    let _ = after.buffer(shape).unwrap();
                }
                if !fp32 {
                    let _ = after.buffer(shape).unwrap();
                }
                let actual = if fp32 {
                    after.attention_gate_fp32(&context, &qg).unwrap()
                } else {
                    after.attention_gate_bf16(&context, &qg).unwrap()
                };
                let projected = after.matmul(&actual, &weight).unwrap();
                if rows != 256 {
                    assert_eq!(buffers.borrow().identities(), slots);
                }
                assert_eq!(after.operation_count(), 2);
                PreparedProgram::copy_now(&projection(11), &qg).unwrap();
                before.run().unwrap();
                after.run().unwrap();
                exact(&actual, &expected, "packed gate input to O projection");
                exact(&projected, &reference, "packed gate O projection");
                // SAFETY: The warmed program retains all operands and slots.
                let mut graph =
                    unsafe { CapturedGraph::capture(&device, || after.run()) }.unwrap();
                assert_eq!(graph.allocation_nodes().unwrap(), 0);
                assert!(
                    graph_node_types(&graph)
                        [&sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL]
                        >= 2
                );
                for phase in [43, 11] {
                    PreparedProgram::copy_now(&projection(phase), &qg).unwrap();
                    before.run().unwrap();
                    graph.replay().unwrap();
                    graph.synchronize().unwrap();
                    exact(&actual, &expected, "packed gate replay");
                    exact(&projected, &reference, "packed gate replay projection");
                }
            }
        }
    }
}

/// Rejects incompatible packed views and arena aliases before recording a gate.
#[test]
fn prepared_packed_attention_gate_rejects_invalid_views() {
    use candle::op::BackpropOp;
    use candle::{CudaStorage, Device, Storage};
    use half::bf16;

    // SAFETY: This test owns the private stream and never enqueues invalid views.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let resources = ProgramResources::new(&device).unwrap();
    let buffers = ProgramBuffers::new(&device);
    let mut program = PreparedProgram::with_buffers(resources, buffers.clone());
    let context = Tensor::zeros((1, 2, 3, 16), DType::BF16, &device).unwrap();
    let gate = Tensor::zeros((1, 3, 2, 32), DType::BF16, &device).unwrap();
    let cpu = Tensor::zeros(gate.shape().clone(), DType::BF16, &Device::Cpu).unwrap();
    let wrong_shape = gate.narrow(3, 0, 31).unwrap();
    let wrong_stride = gate
        .reshape((1, 3, 32, 2))
        .unwrap()
        .transpose(2, 3)
        .unwrap();
    let wrong_dtype = gate.to_dtype(DType::F32).unwrap();
    for invalid in [&cpu, &wrong_shape, &wrong_stride, &wrong_dtype] {
        assert!(program.attention_gate_bf16(&context, invalid).is_err());
    }
    let cuda = device.as_cuda_device().unwrap();
    let small = cuda.cuda_stream().alloc_zeros::<bf16>(16).unwrap();
    let too_short = Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(small, cuda.clone())),
        gate.shape().clone(),
        BackpropOp::none(),
        false,
    );
    let error = program
        .attention_gate_bf16(&context, &too_short)
        .unwrap_err();
    assert!(error.to_string().contains("exceeds storage"));
    buffers.borrow_mut().rewind(true);
    let aliased = program.buffer(context.shape().clone()).unwrap();
    buffers.borrow_mut().rewind(false);
    let error = program.attention_gate_bf16(&aliased, &gate).unwrap_err();
    assert!(error.to_string().contains("aliases output"));
    assert_eq!(program.operation_count(), 0);
}
