//! Prepared decode Q/K construction and state reset contracts.

use super::*;
use crate::components::gated_attention::kv_cache::tests::values;
use crate::components::{CapturedGraph, PartialRotaryConfig, PartialRotaryEmbedding};

/// The independent seven-operation program is the same-arithmetic reference.
/// Include sliced inputs/scales to exercise each norm reduction grouping, and
/// poisoned Q gate halves/cache tails to catch incorrect extraction or writes.
#[test]
fn fused_attention_preparation_matches_unfused_with_offsets_and_resets() {
    // SAFETY: All tensors, graphs and writes stay on one private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let bits = |t: &Tensor| values(t).into_iter().map(f32::to_bits).collect::<Vec<_>>();
    let selected_dim = std::env::var("TAU_TEST_ATTENTION_PREP_DIM")
        .ok()
        .map(|s| s.parse::<usize>().unwrap());
    assert!(selected_dim.is_none_or(|d| matches!(d, 64 | 128 | 256)));
    for (heads, kv_heads, dim, rotary_dim) in [
        (6, 1, 64, 16),
        (16, 4, 128, 128),
        (16, 4, 256, 64),
        (24, 4, 256, 256),
    ]
    .into_iter()
    .filter(|(_, _, d, _)| selected_dim.is_none_or(|v| v == *d))
    {
        let capacity = 513;
        let rotary = PartialRotaryEmbedding::new(
            &PartialRotaryConfig {
                head_dim: dim,
                rotary_dim,
                max_position_embeddings: 1024,
                theta: 10_000_000.,
            },
            DType::BF16,
            &device,
        )
        .unwrap();
        for offset in [0, 1, 2, 4] {
            let tensor = |count, phase| {
                Tensor::new(
                    (0..count + offset)
                        .map(|i| (((i * 17 + phase) % 257) as f32 - 128.) / 64.)
                        .collect::<Vec<_>>(),
                    &device,
                )
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
                .narrow(0, offset, count)
                .unwrap()
            };
            let mut q_data = vec![f32::NAN; heads * 2 * dim + offset];
            for head in 0..heads {
                for d in 0..dim {
                    q_data[offset + head * 2 * dim + d] =
                        (((head * 31 + d * 7) % 257) as f32 - 128.) / 64.;
                }
            }
            let query_gate = Tensor::new(q_data, &device)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
                .narrow(0, offset, heads * 2 * dim)
                .unwrap();
            let key = tensor(kv_heads * dim, 43);
            let value = tensor(kv_heads * dim, 79);
            let qw = tensor(dim, 11);
            let kw = tensor(dim, 29);
            let immutable = [&query_gate, &key, &value, &qw, &kw]
                .iter()
                .map(|t| bits(t))
                .collect::<Vec<_>>();
            for transposed in [false, true] {
                let cache = || {
                    Tensor::zeros((kv_heads, capacity, dim), DType::BF16, &device)
                        .unwrap()
                };
                let (rk, rv, fk, fv) = (cache(), cache(), cache(), cache());
                let metadata = Tensor::zeros(2, DType::U32, &device).unwrap();
                write_metadata(&metadata, [0, 0]).unwrap();
                let (q_epsilon, k_epsilon) = (1e-6, 3e-5);
                let mut reference = PreparedProgram::new(&device).unwrap();
                let q = reference.buffer((1, 1, heads * dim)).unwrap();
                let q = reference
                    .elementwise(2, &[&query_gate], q, heads * dim, dim, 0, false)
                    .unwrap();
                let q = reference.norm(&q, &qw, q_epsilon).unwrap();
                let k = reference.norm(&key, &kw, k_epsilon).unwrap();
                let q = rotary
                    .prepare_decode_program(&mut reference, &q, &metadata, dim)
                    .unwrap();
                let k = rotary
                    .prepare_decode_program(&mut reference, &k, &metadata, dim)
                    .unwrap();
                reference
                    .elementwise(
                        4,
                        &[&k, &metadata],
                        rk.clone(),
                        kv_heads * dim,
                        dim,
                        capacity,
                        transposed,
                    )
                    .unwrap();
                reference
                    .elementwise(
                        4,
                        &[&value, &metadata],
                        rv.clone(),
                        kv_heads * dim,
                        dim,
                        capacity,
                        false,
                    )
                    .unwrap();
                let mut fused = PreparedProgram::new(&device).unwrap();
                let output = fused
                    .attention_prepare(
                        &query_gate,
                        &key,
                        &value,
                        (&qw, q_epsilon),
                        (&kw, k_epsilon),
                        rotary.prepared_parameters(),
                        (&fk, &fv),
                        &metadata,
                        heads,
                        kv_heads,
                        dim,
                        capacity,
                        tau_cuda_kernels::DecodeKvLayout::from(transposed),
                    )
                    .unwrap();
                fused.run().unwrap();
                device.synchronize().unwrap();
                // SAFETY: Fused program retains every fixed buffer on this stream.
                let mut graph =
                    unsafe { CapturedGraph::capture(&device, || fused.run()) }.unwrap();
                assert_eq!(graph.allocation_nodes().unwrap(), 0);
                let poison = Tensor::full(f32::NAN, rk.shape(), &device)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                for position in [0, 63, 64, 255, 512, 0] {
                    for buffer in [&rk, &rv, &fk, &fv] {
                        buffer.slice_set(&poison, 1, 0).unwrap();
                    }
                    write_metadata(&metadata, [0, position]).unwrap();
                    reference.run().unwrap();
                    graph.replay().unwrap();
                    assert_eq!(bits(&output), bits(&q), "Q: dim={dim} offset={offset}");
                    assert_eq!(bits(&fk), bits(&rk), "K: dim={dim} offset={offset}");
                    assert_eq!(bits(&fv), bits(&rv), "V: dim={dim} offset={offset}");
                    let replay = bits(&output);
                    fused.run().unwrap();
                    assert_eq!(bits(&output), replay);
                }
            }
            assert_eq!(
                immutable,
                [&query_gate, &key, &value, &qw, &kw]
                    .iter()
                    .map(|t| bits(t))
                    .collect::<Vec<_>>()
            );
        }
    }
}
