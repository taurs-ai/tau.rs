//! Prepared RMSNorm on the packed attention query view.

use crate::components::PreparedProgram;
use crate::components::cuda::program::test_support::exact;
use candle::{DType, Tensor};

/// Generates bounded signed BF16 activations in the model's packed layout.
/// Kept as a single retained allocation to test offsets and replay writes.
fn packed_query_fixture(
    device: &candle::Device,
    tokens: usize,
    heads: usize,
    offset: usize,
    phase: usize,
) -> Tensor {
    let volume = tokens * heads * 512;
    let values = (0..volume + offset)
        .map(|i| {
            if (i + phase).is_multiple_of(29) {
                return -0.0;
            }
            let sign = if i.is_multiple_of(7) { -1.0 } else { 1.0 };
            let magnitude = ((i * 103 + phase * 19) % 991) as f32 / 512.0;
            sign * magnitude * 2.0_f32.powi(((i + phase * 11) % 19) as i32 - 9)
        })
        .collect::<Vec<_>>();
    Tensor::from_vec(values, volume + offset, device)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap()
        .narrow(0, offset, volume)
        .unwrap()
        .reshape((1, tokens, heads, 512))
        .unwrap()
}

/// Checks the prepared fallback and the strided Q norm on exactly the same
/// slices. Mutating the projection between replays exposes stale graph operands.
#[test]
fn strided_prefill_q_norm_matches_explicit_reference() {
    use crate::components::{CapturedGraph, CenteredRmsNorm, graph_node_types};
    use candle::cuda_backend::cudarc::driver::sys;

    // SAFETY: This test owns its stream, inputs, weights and graph lifetimes.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    for (tokens, heads, offset) in
        [(1, 1, 1), (1, 3, 1), (12, 16, 3), (17, 16, 0), (256, 16, 8)]
    {
        for dtype in [DType::BF16, DType::F32] {
            let raw = packed_query_fixture(&device, tokens, heads, offset, 3);
            let query = raw.narrow(3, 0, 256).unwrap();
            let weight = Tensor::from_vec(
                (0..259)
                    .map(|i| ((i * 67 % 257) as f32 - 129.0) / 127.0)
                    .collect::<Vec<_>>(),
                259,
                &device,
            )
            .unwrap()
            .to_dtype(dtype)
            .unwrap()
            .narrow(0, 3, 256)
            .unwrap();
            let norm =
                CenteredRmsNorm::from_weight_for_test(weight.clone(), 1e-6, true);
            let mut before = PreparedProgram::new(&device).unwrap();
            let mut after = PreparedProgram::new(&device).unwrap();
            let use_contiguous =
                crate::components::rms_norm::cuda::supports_centered_rms_norm(
                    &query, &weight, 1e-6,
                );
            let reference = CenteredRmsNorm::from_weight_for_test(
                weight.clone(),
                1e-6,
                use_contiguous,
            );
            let expected = reference.prepare_prefill(&mut before, &query).unwrap();
            let actual = norm.prepare_prefill_query(&mut after, &query).unwrap();
            assert_eq!(after.operation_count(), 1);
            before.run().unwrap();
            after.run().unwrap();
            exact(&expected, &actual);
            let eager_reference = candle::Module::forward(&reference, &query).unwrap();
            let eager_strided = norm.forward_bf16_prefill_query(&query).unwrap();
            exact(&eager_reference, &eager_strided);

            let compact = query.force_contiguous().unwrap();
            let count = after.operation_count();
            if tokens == 1 && heads == 1 && dtype == DType::BF16 {
                assert!(
                    crate::components::rms_norm::cuda::supports_centered_rms_norm(
                        &query, &weight, 1e-6
                    )
                );
                assert!(
                    after
                        .strided_prefill_q_norm(&query, &weight, 1e-6)
                        .unwrap()
                        .is_none()
                );
            }
            assert!(
                after
                    .strided_prefill_q_norm(&compact, &weight, 1e-6)
                    .unwrap()
                    .is_none()
            );
            assert_eq!(after.operation_count(), count);
            // SAFETY: The warmed operation and both tensor views are retained.
            let mut graph =
                unsafe { CapturedGraph::capture(&device, || after.run()) }.unwrap();
            assert_eq!(graph.allocation_nodes().unwrap(), 0);
            let nodes = graph_node_types(&graph);
            assert_eq!(nodes[&sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL], 1);
            for phase in [3, 41, 3] {
                let next = packed_query_fixture(&device, tokens, heads, offset, phase);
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
