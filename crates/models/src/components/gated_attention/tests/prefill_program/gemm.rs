use super::*;

/// Replays one trained QK dot product in the two H200 prefill geometries.
/// The other Q/K rows are zero-filled. Matching the matrix dimensions and KV
/// capacity retains the prepared cuBLAS dispatch and head-stride contract.
#[test]
#[ignore = "requires CUDA GPU 0 and the private H200 BF16 operand fixture"]
fn triage_h200_moe_prefill_qk_boundary() {
    use candle::IndexOp;
    use half::bf16;

    /// Holds the actual BF16 operands and observed H200 scores for a single
    /// causal QK coordinate. The dot product needs no checkpoint weights.
    #[derive(serde::Deserialize)]
    struct GroupedQkWitness {
        query_position: usize,
        key_position: usize,
        query_head: usize,
        kv_head: usize,
        query_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        kv_capacity: usize,
        c256_qk_rows: usize,
        c256_live_kv: usize,
        c2048_qk_rows: usize,
        c2048_live_kv: usize,
        c256_output_bf16_bits: u16,
        c2048_output_bf16_bits: u16,
        fp64_dot: f64,
        correctly_rounded_bf16_bits: u16,
        q_bf16_bits: Vec<u16>,
        k_bf16_bits: Vec<u16>,
    }

    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../validation/numerical/fixtures/h200_moe_span_parity/operators.json",
    );
    let data: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let w: GroupedQkWitness =
        serde_json::from_value(data["grouped_qk"].clone()).unwrap();
    assert_eq!(w.q_bf16_bits.len(), w.head_dim);
    assert_eq!(w.k_bf16_bits.len(), w.head_dim);
    assert_eq!(w.query_head / (w.query_heads / w.kv_heads), w.kv_head);
    let q_row: Vec<_> = w.q_bf16_bits.iter().copied().map(bf16::from_bits).collect();
    let k_row: Vec<_> = w.k_bf16_bits.iter().copied().map(bf16::from_bits).collect();
    let reference: f64 = q_row
        .iter()
        .zip(&k_row)
        .map(|(q, k)| f64::from(q.to_f32()) * f64::from(k.to_f32()))
        .sum();
    assert_eq!(reference, w.fp64_dot);
    assert_eq!(
        bf16::from_f64(reference).to_bits(),
        w.correctly_rounded_bf16_bits
    );

    // SAFETY: The diagnostic owns its buffers and uses one private CUDA stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let mut keys = vec![bf16::ZERO; w.kv_heads * w.kv_capacity * w.head_dim];
    let key_begin = (w.kv_head * w.kv_capacity + w.key_position) * w.head_dim;
    keys[key_begin..key_begin + w.head_dim].copy_from_slice(&k_row);
    let keys =
        Tensor::from_vec(keys, (1, w.kv_heads, w.kv_capacity, w.head_dim), &device)
            .unwrap();

    for (rows, live, h200_bits) in [
        (w.c256_qk_rows, w.c256_live_kv, w.c256_output_bf16_bits),
        (w.c2048_qk_rows, w.c2048_live_kv, w.c2048_output_bf16_bits),
    ] {
        let mut queries = vec![bf16::ZERO; w.query_heads * rows * w.head_dim];
        let query_begin = (w.query_head * rows + w.query_position) * w.head_dim;
        queries[query_begin..query_begin + w.head_dim].copy_from_slice(&q_row);
        let queries =
            Tensor::from_vec(queries, (1, w.query_heads, rows, w.head_dim), &device)
                .unwrap();
        let live_keys = keys.narrow(2, 0, live).unwrap().transpose(2, 3).unwrap();
        let mut program = PreparedProgram::new(&device).unwrap();
        let scores = program.grouped_matmul(&queries, &live_keys).unwrap();
        program.run().unwrap();
        let score = scores
            .i((0, w.query_head, w.query_position, w.key_position))
            .unwrap()
            .to_scalar::<bf16>()
            .unwrap();
        eprintln!(
            "QK rows={rows} live={live}: local={} H200={} FP64={reference}",
            score.to_f32(),
            bf16::from_bits(h200_bits).to_f32()
        );
        // Both recorded stores straddle the same BF16 midpoint. Preserve the
        // measured rounding envelope while letting the local GPU expose its
        // own shape sensitivity in the reported values.
        assert!(
            [w.c256_output_bf16_bits, w.c2048_output_bf16_bits]
                .contains(&score.to_bits()),
            "unexpected BF16 score outside the observed rounding envelope"
        );
    }
}

/// Distinct head/token features expose an incorrect shared-head map, transpose,
/// capacity stride or output order. Graph A/B/A replays change operand contents
/// while keeping tables and tensor addresses fixed. Nonzero source offsets and
/// poisoned head/token padding must be respected; inputs remain immutable.
#[test]
fn grouped_prefill_gemm_matches_expanded_with_poisoned_cache_and_replay() {
    use crate::components::CapturedGraph;
    use candle::Var;
    // SAFETY: The test owns one serialized stream and every captured allocation.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    for (rows, length, heads, groups, dim) in [
        (3, 7, 2, 4, 16),
        (17, 273, 2, 8, 128),
        (2, 8192, 4, 4, 256),
        (12, 1036, 4, 4, 256),
        (12, 4108, 2, 8, 256),
        (256, 1280, 4, 4, 256),
        (256, 1280, 4, 6, 256),
    ] {
        let query_storage =
            Var::zeros((1, heads * groups + 1, rows, dim), DType::BF16, &device)
                .unwrap();
        let query = query_storage.narrow(1, 1, heads * groups).unwrap();
        let cache = |extra| {
            Tensor::full(f32::NAN, (1, heads + 1, length + extra, dim), &device)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
        };
        let key_storage = cache(37);
        let value_storage = cache(53);
        let key = key_storage.narrow(1, 1, heads).unwrap();
        let value = value_storage.narrow(1, 1, heads).unwrap();
        let live_k = key.narrow(2, 0, length).unwrap();
        let live_v = value.narrow(2, 0, length).unwrap();
        let mut p = PreparedProgram::new(&device).unwrap();
        let scores = p
            .grouped_matmul(&query, &live_k.transpose(2, 3).unwrap())
            .unwrap();
        let context = p.grouped_matmul(&scores, &live_v).unwrap();
        p.run().unwrap();
        device.synchronize().unwrap();
        // SAFETY: The retained program and operands outlive the captured graph.
        let mut graph = unsafe { CapturedGraph::capture(&device, || p.run()) }.unwrap();
        assert_eq!(graph.allocation_nodes().unwrap(), 0);
        for seed in [7, 29, 7] {
            let patterned = |shape: Vec<usize>, salt| {
                let count = shape.iter().product::<usize>();
                Tensor::from_vec(
                    (0..count)
                        .map(|i| (((i * 17 + salt) % 127) as f32 - 63.) / 128.)
                        .collect::<Vec<_>>(),
                    shape,
                    &device,
                )
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
            };
            query_storage
                .slice_set(&patterned(query.dims().to_vec(), seed), 1, 1)
                .unwrap();
            key.slice_set(&patterned(vec![1, heads, length, dim], seed + 11), 2, 0)
                .unwrap();
            value
                .slice_set(&patterned(vec![1, heads, length, dim], seed + 23), 2, 0)
                .unwrap();
            let immutable = [&*query_storage, &key_storage, &value_storage]
                .iter()
                .map(|t| t.copy().unwrap())
                .collect::<Vec<_>>();
            graph.replay().unwrap();
            let kt = expanded(&live_k, heads * groups)
                .transpose(2, 3)
                .unwrap()
                .contiguous()
                .unwrap();
            let expected_scores = query.matmul(&kt).unwrap();
            let expected_context = expected_scores
                .matmul(&expanded(&live_v, heads * groups))
                .unwrap();
            exact(&scores, &expected_scores, "grouped QK");
            exact(&context, &expected_context, "grouped PV");
            for (actual, before) in [&*query_storage, &key_storage, &value_storage]
                .iter()
                .zip(&immutable)
            {
                exact(actual, before, "immutable grouped operands/padding");
            }
        }
    }
}

/// Rejects malformed direct-cache requests before any native table is launched.
/// Broadcast head aliasing is unsupported: only explicit KV-head sharing through
/// the query-to-KV map is legal, keeping output ownership and bounds unambiguous.
#[test]
fn grouped_prefill_gemm_rejects_invalid_geometry_dtype_and_head_strides() {
    // SAFETY: All inputs and outputs belong to the test's private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let q = Tensor::zeros((1, 4, 3, 16), DType::BF16, &device).unwrap();
    let mut p = PreparedProgram::new(&device).unwrap();
    for (shape, dtype) in [
        ((1, 3, 16, 7), DType::BF16),
        ((1, 2, 15, 7), DType::BF16),
        ((1, 2, 16, 7), DType::F32),
        ((2, 2, 16, 7), DType::BF16),
        ((1, 2, 16, 0), DType::BF16),
    ] {
        let b = Tensor::zeros(shape, dtype, &device).unwrap();
        assert!(p.grouped_matmul(&q, &b).is_err());
    }
    let b = Tensor::zeros((1, 1, 16, 7), DType::BF16, &device)
        .unwrap()
        .broadcast_as((1, 2, 16, 7))
        .unwrap();
    assert!(p.grouped_matmul(&q, &b).is_err());
}

/// Compares complete and irregular PV against grouped cuBLAS across the same
/// sealed bank. The V descriptor must follow rebuilt cache storage, including
/// its offset, live rows and padded head stride. Both replay inputs change.
#[test]
#[ignore = "uses the qualified SM120 GPU for prepared PV TMA"]
fn prepared_prefill_pv_tma_replays_live_cache_and_rejects_unsupported_tail() {
    use crate::components::CapturedGraph;
    const LIVE: usize = 512;
    const PROBABILITIES: usize = 16 * 256 * LIVE;

    // SAFETY: All plans and graphs use one private serialized GPU stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let resources = ProgramResources::new(&device).unwrap();
    let bank = ProgramBuffers::new(&device);
    let bounded = std::env::var_os("TAU_TEST_PV_TMA_SANITIZER_SMALL").is_some();
    let make_p = |seed: u32| {
        Tensor::full(seed as f32 / LIVE as f32, (1, 16, 256, LIVE), &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap()
    };

    // Rebind the same sealed destination bank after a cache capacity change.
    let mut reservation = None;
    let capacities: &[usize] = if bounded { &[768] } else { &[768, 1024] };
    let seeds: &[u32] = if bounded { &[1] } else { &[1, 2, 1] };
    for &capacity in capacities {
        let cache_elements = 4 * capacity * 256;
        let cache_storage = Tensor::full(f32::NAN, cache_elements + 8, &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let cache = cache_storage
            .narrow(0, 8, cache_elements)
            .unwrap()
            .reshape((1, 4, capacity, 256))
            .unwrap();
        let value = cache.narrow(2, 0, LIVE).unwrap();
        let make_v = |seed: usize| {
            Tensor::from_vec(
                (0..4 * LIVE * 256)
                    .map(|index| {
                        let head = index / (LIVE * 256);
                        let lane = (index * 13 + capacity + seed * 7) % 29;
                        (head * 32 + lane + seed) as f32 / 32.
                    })
                    .collect::<Vec<_>>(),
                (1, 4, LIVE, 256),
                &device,
            )
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap()
        };
        cache.slice_set(&make_v(1), 2, 0).unwrap();
        let p_storage = Tensor::zeros(PROBABILITIES + 8, DType::BF16, &device).unwrap();
        let p = p_storage
            .narrow(0, 8, PROBABILITIES)
            .unwrap()
            .reshape((1, 16, 256, LIVE))
            .unwrap();
        let misaligned_p = p_storage
            .narrow(0, 1, PROBABILITIES)
            .unwrap()
            .reshape((1, 16, 256, LIVE))
            .unwrap();
        let tail_p = p.narrow(2, 0, 17).unwrap().narrow(3, 0, LIVE - 1).unwrap();
        let tail_v = value.narrow(2, 0, LIVE - 1).unwrap();
        assert!(
            crate::components::gated_attention::cuda::prefill_pv::prepared_pv_tma(
                &p, &value, &device
            )
            .unwrap()
            .is_some()
        );
        for (p, v) in [(&tail_p, &tail_v), (&misaligned_p, &value)] {
            assert!(
                crate::components::gated_attention::cuda::prefill_pv::prepared_pv_tma(
                    p, v, &device
                )
                .unwrap()
                .is_none()
            );
        }
        PreparedProgram::copy_now(&make_p(1), &p).unwrap();

        bank.borrow_mut().rewind(reservation.is_none());
        let mut full = PreparedProgram::with_buffers(resources.clone(), bank.clone());
        let full_output = full.grouped_prefill_pv(&p, &value).unwrap();
        let original = reservation.get_or_insert_with(|| bank.borrow().identities());
        assert_eq!(bank.borrow().identities(), *original);
        bank.borrow_mut().rewind(false);
        let mut tail = PreparedProgram::with_buffers(resources.clone(), bank.clone());
        let error = tail.grouped_prefill_pv(&tail_p, &tail_v).unwrap_err();
        assert!(error.to_string().contains("TMA profile is unavailable"));
        let tail_output = tail.grouped_matmul(&tail_p, &tail_v).unwrap();
        assert_eq!(bank.borrow().identities(), *original);

        let mut control = PreparedProgram::with_resources(resources.clone());
        let full_expected = control.grouped_matmul(&p, &value).unwrap();
        let tail_expected = control.grouped_matmul(&tail_p, &tail_v).unwrap();
        let mut graphs = Vec::with_capacity(2);
        for program in [&full, &tail] {
            program.run().unwrap();
            device.synchronize().unwrap();
            // SAFETY: Programs keep operands and the bank live across serialized replays.
            let graph =
                unsafe { CapturedGraph::capture(&device, move || program.run()) }
                    .unwrap();
            assert_eq!(graph.allocation_nodes().unwrap(), 0);
            graphs.push(graph);
        }

        for &seed in seeds {
            PreparedProgram::copy_now(&make_p(seed), &p).unwrap();
            cache.slice_set(&make_v(seed as usize), 2, 0).unwrap();
            let p_before = p_storage.copy().unwrap();
            let value_before = cache_storage.copy().unwrap();
            control.run().unwrap();
            for (graph, (actual, expected)) in graphs.iter_mut().zip([
                (&full_output, &full_expected),
                (&tail_output, &tail_expected),
            ]) {
                graph.replay().unwrap();
                graph.synchronize().unwrap();
                exact(actual, expected, "prepared BF16 PV context");
            }
            let eager = crate::components::gated_attention::cuda::prefill_pv::grouped_prefill_pv_eager(&p, &value).unwrap();
            exact(&eager, &full_expected, "eager BF16 PV TMA");
            let eager_tail = crate::components::cuda::program::grouped_prefill_matmul(
                &tail_p, &tail_v,
            )
            .unwrap();
            exact(&eager_tail, &tail_expected, "eager BF16 grouped PV");
            exact(&p_storage, &p_before, "PV leaves probabilities unchanged");
            exact(
                &cache_storage,
                &value_before,
                "PV leaves cache and padding unchanged",
            );
        }
    }
}
