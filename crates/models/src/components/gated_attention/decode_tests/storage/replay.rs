//! Dynamic-prefix, nonzero-view and buffer-lifetime gates for decode controls.

use super::*;
use crate::components::gated_attention::cuda::decode_storage::{
    AttentionControlScope, PreparedDecodeAttention, selected, selected_profile,
};
use tau_cuda_kernels::DecodeAttentionExecution as Mode;

#[test]
fn fused_decode_replays_at_the_loaded_kernel_shared_memory_limit() {
    use crate::components::gated_attention::capacity::fused_decode_context_limit;

    // SAFETY: Each graph and its input/output buffers use one private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let dim = 64;
    for observed in [false, true] {
        let limit = fused_decode_context_limit(&device, observed).unwrap();
        let query = Tensor::zeros((1, 1, 1, dim), DType::BF16, &device).unwrap();
        let key = Tensor::zeros((1, 1, limit + 1, dim), DType::BF16, &device).unwrap();
        let value = Tensor::full(0.25f32, key.shape(), &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let metadata = Tensor::zeros(2, DType::U32, &device).unwrap();
        let register =
            |program: &mut PreparedProgram, key: &Tensor, value: &Tensor, capacity| {
                if observed {
                    PreparedDecodeAttention::new(
                        program,
                        &query,
                        key,
                        value,
                        &metadata,
                        1,
                        1,
                        dim,
                        capacity,
                        false,
                        Mode::ObservedFused,
                        true,
                    )
                    .map(|prepared| prepared.context)
                } else {
                    program.attention_fused_bf16_stores(
                        &query, key, value, &metadata, 1, 1, dim, capacity, false,
                    )
                }
            };
        let mut program = PreparedProgram::new(&device).unwrap();
        let error = register(&mut program, &key, &value, limit + 1).unwrap_err();
        assert!(
            error
                .to_string()
                .contains(&format!("{limit}-token launch limit"))
        );
        let key = key.narrow(2, 0, limit).unwrap();
        let value = value.narrow(2, 0, limit).unwrap();
        let output = register(&mut program, &key, &value, limit).unwrap();
        write_metadata(&metadata, [0, (limit - 1) as u32]).unwrap();
        program.run().unwrap();
        assert_eq!(values(&output), vec![0.25; dim]);
        // SAFETY: The program retains its buffers through every graph replay.
        let mut graph =
            unsafe { CapturedGraph::capture(&device, || program.run()) }.unwrap();
        assert_eq!(graph.allocation_nodes().unwrap(), 0);
        for length in [limit, 17.min(limit), limit] {
            write_metadata(&metadata, [0, (length - 1) as u32]).unwrap();
            graph.replay().unwrap();
            assert_eq!(values(&output), vec![0.25; dim]);
        }
    }
}

/// Creates an unaligned but BF16-contiguous view inside poisoned guard storage.
/// The base tensor stays available for full immutability checks after replay.
fn guarded(shape: Vec<usize>, offset: usize, device: &Device) -> (Tensor, Tensor) {
    let count = shape.iter().product::<usize>();
    let base = Tensor::full(f32::NAN, count + offset + 7, device)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let view = base
        .narrow(0, offset, count)
        .unwrap()
        .reshape(shape)
        .unwrap();
    (base, view)
}

/// Starts every output/stage with poison outside graph capture. Live results
/// must be rewritten completely; unused stage capacity must remain untouched.
fn poison(control: &PreparedDecodeAttention, capacity: usize) {
    for tensor in control.tensors(capacity).unwrap().values() {
        let value = Tensor::full(f32::NAN, tensor.shape(), tensor.device())
            .unwrap()
            .to_dtype(tensor.dtype())
            .unwrap();
        tensor.slice_set(&value, 0, 0).unwrap();
    }
}

/// One retained graph per control sees changing query content and live lengths.
/// Full-size checks cover warp/eight-product tails through 8192, both K layouts,
/// shared KV heads and nonzero views. The existing bounded sanitizer selector
/// limits fused shared-memory history only for an explicit racecheck invocation.
#[test]
fn three_pass_decode_matches_fused_boundaries_and_dynamic_graph_replay() {
    // SAFETY: All input writes, programs and graphs use one private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let _scope = AttentionControlScope::from_environment().unwrap();
    let bounded = std::env::var_os("TAU_TEST_ATTENTION_SANITIZER_SMALL").is_some();
    for (kv_heads, groups, dim, capacity) in [
        (1, 1, 64, 1),
        (1, 1, 64, 257),
        (2, 4, 128, 257),
        (2, 8, 256, 8192),
    ] {
        let (kv_heads, groups, capacity) = if bounded {
            (1, 1, capacity.min(257))
        } else {
            (kv_heads, groups, capacity)
        };
        let heads = kv_heads * groups;
        for transposed in [false, true] {
            let (query_base, query) = guarded(vec![1, heads, 1, dim], 5, &device);
            let key_shape = if transposed {
                vec![1, kv_heads, dim, capacity]
            } else {
                vec![1, kv_heads, capacity, dim]
            };
            let (key_base, key) = guarded(key_shape, 7, &device);
            let (value_base, value) =
                guarded(vec![1, kv_heads, capacity, dim], 11, &device);
            let source_key = Tensor::from_vec(
                random_values(kv_heads * capacity * dim, 7),
                (1, kv_heads, capacity, dim),
                &device,
            )
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
            let source_value = Tensor::from_vec(
                random_values(kv_heads * capacity * dim, 19),
                source_key.shape(),
                &device,
            )
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
            let metadata = Tensor::zeros(2, DType::U32, &device).unwrap();
            let mut fused_program = PreparedProgram::new(&device).unwrap();
            let fused = PreparedDecodeAttention::new(
                &mut fused_program,
                &query,
                &key,
                &value,
                &metadata,
                heads,
                kv_heads,
                dim,
                capacity,
                transposed,
                Mode::ObservedFused,
                true,
            )
            .unwrap();
            let mut staged_program = PreparedProgram::new(&device).unwrap();
            let staged = PreparedDecodeAttention::with_profile(
                &mut staged_program,
                &query,
                &key,
                &value,
                &metadata,
                heads,
                kv_heads,
                dim,
                capacity,
                transposed,
                selected().unwrap_or(Mode::ThreePass),
                true,
                selected_profile(),
            )
            .unwrap();
            fused_program.run().unwrap();
            staged_program.run().unwrap();
            device.synchronize().unwrap();
            // SAFETY: Both programs and all retained tensors outlive their graphs.
            let mut fused_graph =
                unsafe { CapturedGraph::capture(&device, || fused_program.run()) }
                    .unwrap();
            // SAFETY: Identical private-stream/lifetime contract for three passes.
            let mut staged_graph =
                unsafe { CapturedGraph::capture(&device, || staged_program.run()) }
                    .unwrap();
            assert_eq!(fused_graph.allocation_nodes().unwrap(), 0);
            assert_eq!(staged_graph.allocation_nodes().unwrap(), 0);
            for (types, count) in [
                (crate::components::graph_node_types(&fused_graph), 1),
                (crate::components::graph_node_types(&staged_graph), 3),
            ] {
                assert_eq!(types[&candle::cuda_backend::cudarc::driver::sys::
                    CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL], count);
            }
            let mut launches =
                crate::components::graph_kernel_dimensions(&staged_graph);
            launches.sort();
            assert_eq!(
                launches,
                expected_launches(
                    heads,
                    dim,
                    capacity,
                    selected().unwrap_or(Mode::ThreePass),
                    selected_profile()
                )
            );
            assert_eq!(staged.workspace_bytes(), heads * capacity * 4);
            let mut lengths = vec![
                1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1023,
                1024, 1025, 4095, 4096, 4097, 8191, 8192,
            ];
            lengths.retain(|n| *n <= capacity);
            lengths.push(1);
            let mut first = None;
            for length in lengths {
                let data = Tensor::from_vec(
                    random_values(heads * dim, if length == 1 { 23 } else { 41 }),
                    query.shape(),
                    &device,
                )
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
                query.slice_set(&data, 0, 0).unwrap();
                for tensor in [&key, &value] {
                    let nan = Tensor::full(f32::NAN, tensor.shape(), &device)
                        .unwrap()
                        .to_dtype(DType::BF16)
                        .unwrap();
                    tensor.slice_set(&nan, 0, 0).unwrap();
                }
                let k = source_key.narrow(2, 0, length).unwrap();
                let k = if transposed {
                    k.transpose(2, 3).unwrap()
                } else {
                    k
                };
                key.slice_set(
                    &k.contiguous().unwrap(),
                    if transposed { 3 } else { 2 },
                    0,
                )
                .unwrap();
                value
                    .slice_set(
                        &source_value
                            .narrow(2, 0, length)
                            .unwrap()
                            .contiguous()
                            .unwrap(),
                        2,
                        0,
                    )
                    .unwrap();
                let immutable = [&query_base, &key_base, &value_base].map(bits);
                write_metadata(&metadata, [0, length as u32 - 1]).unwrap();
                poison(&fused, capacity);
                poison(&staged, capacity);
                fused_graph.replay().unwrap();
                staged_graph.replay().unwrap();
                let a = fused.tensors(length).unwrap();
                let b = staged.tensors(length).unwrap();
                for (name, tensor) in &a {
                    assert!(values(tensor).iter().all(|v| v.is_finite()), "{name}");
                    assert_eq!(
                        bits(tensor),
                        bits(&b[name]),
                        "{name}: length {length}, dim {dim}, transposed {transposed}"
                    );
                }
                for (tensor, before) in
                    [&query_base, &key_base, &value_base].iter().zip(immutable)
                {
                    assert_eq!(bits(tensor), before, "immutable Q/K/V and guards");
                }
                if length < capacity {
                    for control in [&fused, &staged] {
                        for name in
                            ["qk_f32", "qk_bf16", "scaled_scores", "probabilities"]
                        {
                            let full = control.tensors(capacity).unwrap();
                            assert!(
                                values(
                                    &full[name]
                                        .narrow(1, length, capacity - length)
                                        .unwrap()
                                )
                                .iter()
                                .all(|v| v.is_nan()),
                                "unused {name} was written"
                            );
                        }
                    }
                }
                let context = bits(&staged.context);
                if length == 1 {
                    if let Some(first) = &first {
                        assert_eq!(&context, first);
                    } else {
                        first = Some(context);
                    }
                }
            }
        }
    }
}

/// An explicit request forces the parallel path on an unmeasured capacity and
/// reaches real native grid/block geometry. It remains numerically identical to
/// the original fused implementation, including the largest supported PV tile.
#[test]
fn explicit_attention_tiles_reach_native_launch_geometry() {
    // SAFETY: All buffers and graph use are private to this test stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let (heads, kv, dim, capacity) = (16, 4, 256, 257);
    let make = |shape: Vec<usize>, seed| {
        Tensor::from_vec(random_values(shape.iter().product(), seed), shape, &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap()
    };
    let q = make(vec![1, heads, 1, dim], 7);
    let k = make(vec![1, kv, capacity, dim], 11);
    let v = make(k.dims().to_vec(), 17);
    let metadata = Tensor::new(&[0u32, capacity as u32 - 1], &device).unwrap();
    let mut program = PreparedProgram::new(&device).unwrap();
    let fused = program
        .attention_fused_bf16_stores(
            &q, &k, &v, &metadata, heads, kv, dim, capacity, false,
        )
        .unwrap();
    let request = crate::Fp8DecodeAttentionConfig::new(None, Some(128))
        .unwrap()
        .with_attention_block_size(Some(crate::AttentionBlockSize::Tokens128));
    let explicit = program
        .attention_with_bf16_stores_config(
            &q, &k, &v, &metadata, heads, kv, dim, capacity, false, request,
        )
        .unwrap();
    program.run().unwrap();
    assert_eq!(bits(&fused), bits(&explicit));
    device.synchronize().unwrap();
    // SAFETY: Program and all retained slots outlive this graph.
    let mut graph =
        unsafe { CapturedGraph::capture(&device, || program.run()) }.unwrap();
    assert_eq!(graph.allocation_nodes().unwrap(), 0);
    let mut actual = crate::components::graph_kernel_dimensions(&graph);
    actual.sort();
    let mut expected = expected_launches(
        heads,
        dim,
        capacity,
        Mode::PartialThreePass,
        tau_cuda_kernels::DecodeAttentionProfile::new(128, 128).unwrap(),
    );
    expected.push(([heads as u32, 1, 1], [256, 1, 1]));
    expected.sort();
    assert_eq!(actual, expected);
    for _ in 0..3 {
        graph.replay().unwrap();
        assert_eq!(bits(&fused), bits(&explicit));
    }
}
