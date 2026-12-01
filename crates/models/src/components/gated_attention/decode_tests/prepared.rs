use super::*;

/// Native unoptimized FP32 attention remains the arithmetic golden. The
/// prepared operator is also tested exactly against itself under graph replay.
#[test]
fn prepared_attention_matches_native_fp32_with_dynamic_length_and_poisoned_tail() {
    use crate::components::{CapturedGraph, PreparedProgram, write_metadata};
    // SAFETY: This test serializes every tensor and operation on one stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    for (kv_heads, groups, dim) in [(1, 6, 64), (4, 4, 128), (4, 4, 256), (4, 6, 256)] {
        let length = 1025;
        let capacity = length + 17;
        for scale in [1., 4., 16.] {
            let (q, k, v) = inputs(&device, DType::BF16, kv_heads, groups, dim, length);
            let q = (q.contiguous().unwrap() * scale).unwrap();
            let k = (k.contiguous().unwrap() * scale).unwrap();
            let v = v.contiguous().unwrap();
            let before = (values(&q), values(&k), values(&v));
            for block_size in [
                crate::AttentionBlockSize::Tokens32,
                crate::AttentionBlockSize::Tokens64,
                crate::AttentionBlockSize::Tokens128,
                crate::AttentionBlockSize::Tokens256,
            ] {
                for transposed in [false, true] {
                    let key =
                        Tensor::full(f32::NAN, (1, kv_heads, capacity, dim), &device)
                            .unwrap()
                            .to_dtype(DType::BF16)
                            .unwrap();
                    let value =
                        Tensor::full(f32::NAN, (1, kv_heads, capacity, dim), &device)
                            .unwrap()
                            .to_dtype(DType::BF16)
                            .unwrap();
                    if transposed {
                        key.reshape((1, kv_heads, dim, capacity))
                            .unwrap()
                            .slice_set(
                                &k.transpose(2, 3).unwrap().contiguous().unwrap(),
                                3,
                                0,
                            )
                            .unwrap();
                    } else {
                        key.slice_set(&k, 2, 0).unwrap();
                    }
                    value.slice_set(&v, 2, 0).unwrap();
                    let metadata = Tensor::zeros(2, DType::U32, &device).unwrap();
                    let mut program = PreparedProgram::new(&device).unwrap();
                    let output = program
                        .attention(
                            &q,
                            &key,
                            &value,
                            &metadata,
                            kv_heads * groups,
                            kv_heads,
                            dim,
                            capacity,
                            transposed,
                            block_size,
                            false,
                        )
                        .unwrap();
                    write_metadata(&metadata, [0, length as u32 - 1]).unwrap();
                    program.run().unwrap();
                    device.synchronize().unwrap();
                    // SAFETY: The program retains all input/output slots; no
                    // allocation or host length is captured. Metadata updates
                    // occur outside capture.
                    let mut graph =
                        unsafe { CapturedGraph::capture(&device, || program.run()) }
                            .unwrap();
                    assert_eq!(graph.allocation_nodes().unwrap(), 0);
                    for n in [
                        1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1023,
                        1025, 1,
                    ] {
                        write_metadata(&metadata, [0, n - 1]).unwrap();
                        program.run().unwrap();
                        let eager = values(&output);
                        graph.replay().unwrap();
                        assert_eq!(values(&output), eager);
                        let fp32 = |t: &Tensor| {
                            t.to_device(&Device::Cpu)
                                .unwrap()
                                .to_dtype(DType::F32)
                                .unwrap()
                        };
                        let reference = layer_shape(
                            &Device::Cpu,
                            DType::F32,
                            groups,
                            kv_heads,
                            dim,
                        )
                        .attention_context(
                            &fp32(&q),
                            &fp32(&k).narrow(2, 0, n as usize).unwrap(),
                            &fp32(&v).narrow(2, 0, n as usize).unwrap(),
                            None,
                        )
                        .unwrap();
                        close(&output, &values(&reference), 0.008, 0.0);
                    }
                }
            }
            assert_eq!(before, (values(&q), values(&k), values(&v)));
        }
    }
}

/// Capacity 16K needs up to 512 splits. Poison KV tails and change value markers
/// between replays so empty tiles must overwrite stale scratch after a short reset.
#[test]
fn prepared_attention_maximum_splits_preserve_grouping_and_poisoned_resets() {
    use crate::components::{CapturedGraph, PreparedProgram, write_metadata};
    // SAFETY: One private stream owns every buffer and all mutations in this test.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    // Racecheck retains per-thread access histories. Bound its diagnostic run to
    // one head and short live prefixes while preserving the combine storage
    // boundary. Ordinary tests and memcheck still cover the full live capacity,
    // production grouping and width.
    let bounded = std::env::var_os("TAU_TEST_ATTENTION_SANITIZER_SMALL").is_some();
    let (heads, kv_heads, dim) = if bounded { (1, 1, 64) } else { (24, 4, 256) };
    let query = Tensor::zeros((1, heads, 1, dim), DType::BF16, &device).unwrap();
    for (block_size, capacity) in [
        crate::AttentionBlockSize::Tokens32,
        crate::AttentionBlockSize::Tokens64,
        crate::AttentionBlockSize::Tokens128,
        crate::AttentionBlockSize::Tokens256,
    ]
    .into_iter()
    .filter(|tile| !bounded || *tile == crate::AttentionBlockSize::Tokens32)
    .flat_map(|tile| [4097, 8192, 8193, 16384].map(|capacity| (tile, capacity)))
    {
        let key =
            Tensor::zeros((1, kv_heads, capacity, dim), DType::BF16, &device).unwrap();
        let value = key.copy().unwrap();
        let metadata = Tensor::zeros(2, DType::U32, &device).unwrap();
        let mut program = PreparedProgram::new(&device).unwrap();
        let output = program
            .attention(
                &query, &key, &value, &metadata, heads, kv_heads, dim, capacity, false,
                block_size, false,
            )
            .unwrap();
        write_metadata(&metadata, [0, 0]).unwrap();
        program.run().unwrap();
        device.synchronize().unwrap();
        // SAFETY: The program retains fixed allocations on its original stream.
        let mut graph =
            unsafe { CapturedGraph::capture(&device, || program.run()) }.unwrap();
        assert_eq!(graph.allocation_nodes().unwrap(), 0);
        let lengths = if bounded {
            [65, 33, 1, 65, 63, 33, 1]
        } else {
            [capacity, 65, 1, 4097, 63, capacity, 1]
        };
        for (request, length) in lengths.into_iter().enumerate() {
            let poison = Tensor::full(f32::NAN, key.shape(), &device)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            key.slice_set(&poison, 2, 0).unwrap();
            value.slice_set(&poison, 2, 0).unwrap();
            let keys = Tensor::zeros((1, kv_heads, length, dim), DType::BF16, &device)
                .unwrap();
            let markers: Vec<f32> = (0..kv_heads)
                .flat_map(|head| vec![(head + request + 1) as f32 / 32.; length * dim])
                .collect();
            let live = Tensor::from_vec(markers, (1, kv_heads, length, dim), &device)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            key.slice_set(&keys, 2, 0).unwrap();
            value.slice_set(&live, 2, 0).unwrap();
            write_metadata(&metadata, [0, length as u32 - 1]).unwrap();
            graph.replay().unwrap();
            let expected: Vec<f32> = (0..kv_heads)
                .flat_map(|head| {
                    vec![(head + request + 1) as f32 / 32.; heads / kv_heads * dim]
                })
                .collect();
            close(&output, &expected, 0.008, 0.0);
            let replay = values(&output);
            program.run().unwrap();
            assert_eq!(values(&output), replay);
        }
    }
}

#[test]
fn split_decode_replays_above_the_previous_fixed_context_limit() {
    use crate::AttentionBlockSize::Tokens64;
    use crate::components::gated_attention::capacity::split_decode_context_limit;
    use crate::components::{CapturedGraph, PreparedProgram, write_metadata};

    // SAFETY: A private CUDA stream owns the cache, metadata and graph.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let capacity = 262_145;
    assert!(split_decode_context_limit(&device, Tokens64, false).unwrap() >= capacity);
    let query = Tensor::zeros((1, 1, 1, 64), DType::BF16, &device).unwrap();
    let key = Tensor::zeros((1, 1, capacity, 64), DType::BF16, &device).unwrap();
    let value = Tensor::full(0.25f32, (1, 1, capacity, 64), &device)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let metadata = Tensor::zeros(2, DType::U32, &device).unwrap();
    let mut program = PreparedProgram::new(&device).unwrap();
    let output = program
        .attention(
            &query, &key, &value, &metadata, 1, 1, 64, capacity, false, Tokens64, false,
        )
        .unwrap();
    write_metadata(&metadata, [0, 8192]).unwrap();
    program.run().unwrap();
    device.synchronize().unwrap();
    // SAFETY: Prepared program retains all storage throughout graph replay.
    let mut graph =
        unsafe { CapturedGraph::capture(&device, || program.run()) }.unwrap();
    assert_eq!(graph.allocation_nodes().unwrap(), 0);
    for length in [8193, 17, 8193] {
        write_metadata(&metadata, [0, length - 1]).unwrap();
        graph.replay().unwrap();
        assert_eq!(values(&output), vec![0.25; 64]);
    }
}
