use super::*;

/// Exercises captured real Q/K/V and previously stored score/probability/context
/// boundaries. Artifacts must be frozen before changing attention execution.
/// Poisoned padded cache storage ensures only the live prefix is consumed.
#[test]
#[ignore = "requires frozen pre-edit attention operands and CUDA GPU 0"]
fn prefill_attention_replays_frozen_trained_boundaries() {
    let root = PathBuf::from(std::env::var("TAU_PREFILL_ATTENTION_OPERANDS").unwrap());
    // SAFETY: This test owns all buffers and launches on one private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("manifest.json")).unwrap())
            .unwrap();
    for case in manifest["cases"].as_array().unwrap() {
        let rows = case["rows"].as_u64().unwrap() as usize;
        let prefix = case["prefix"].as_u64().unwrap() as usize;
        let tensors = candle::safetensors::load(
            root.join(format!("r{rows}-p{prefix}.safetensors")),
            &device,
        )
        .unwrap();
        for layer in manifest["layers"].as_array().unwrap() {
            let layer = layer.as_u64().unwrap();
            let get = |name: &str| &tensors[&format!("layer-{layer}-attention-{name}")];
            let q = get("query").contiguous().unwrap();
            let heads = q.dim(1).unwrap();
            let dim = q.dim(3).unwrap();
            let cache = |input: &Tensor| {
                let (_, kv, end, dim) = input.dims4().unwrap();
                let storage = Tensor::full(f32::NAN, (1, kv, end + 37, dim), &device)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                storage.slice_set(input, 2, 0).unwrap();
                storage.narrow(2, 0, end).unwrap()
            };
            let k = cache(get("key")).transpose(2, 3).unwrap();
            let v = cache(get("value"));
            let mut program = PreparedProgram::new(&device).unwrap();
            let raw_scores = program.grouped_matmul(&q, &k).unwrap();
            let scores = program
                .affine(&raw_scores, 1. / (dim as f64).sqrt(), 0.)
                .unwrap();
            let causal = Tensor::from_vec(
                (0..rows)
                    .flat_map(|q| {
                        (0..prefix + rows).map(move |k| {
                            if k <= prefix + q {
                                0f32
                            } else {
                                f32::NEG_INFINITY
                            }
                        })
                    })
                    .collect::<Vec<_>>(),
                (1, 1, rows, prefix + rows),
                &device,
            )
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
            let scores = program.binary("badd", &scores, &causal).unwrap();
            let wide = program.cast(&scores, DType::F32).unwrap();
            let probability = program.softmax_last(&wide).unwrap();
            let probability = program.cast(&probability, DType::BF16).unwrap();
            let fused = program
                .prefill_attention_probabilities(
                    &raw_scores,
                    &causal,
                    1. / (dim as f64).sqrt(),
                )
                .unwrap();
            let context = program.grouped_matmul(&fused, &v).unwrap();
            let context = program
                .materialize(&context.transpose(1, 2).unwrap())
                .unwrap()
                .reshape((1, rows, heads * dim))
                .unwrap();
            program.run().unwrap();
            exact(&scores, get("scores"), "trained scores");
            exact(&probability, get("probabilities"), "trained probabilities");
            exact(&fused, get("probabilities"), "fused trained probabilities");
            exact(&context, get("context"), "trained context");
            eprintln!(
                "TRAINED PREFILL rows={rows} prefix={prefix} layer={layer}: exact"
            );
        }
    }
}

/// Gates fused scale/mask/softmax before architecture integration, including warp
/// tails, long prefixes, nonzero BF16 views and the full supported prefix bound.
/// The control retains all original intermediate roundings and FP32 row reduction.
#[test]
fn prefill_probability_fusion_matches_original_rounding_and_graph_replay() {
    use crate::components::CapturedGraph;
    // SAFETY: Inputs, output slots and graphs stay on this private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    for (heads, rows, columns, dim) in [
        (1, 1, 1, 64),
        (2, 3, 7, 128),
        (4, 17, 273, 256),
        (16, 256, 1280, 256),
        (16, 256, 4352, 256),
        (2, 33, 8192, 64),
        (2, 17, 16384, 256),
    ] {
        let values = (0..heads * rows * columns + 5)
            .map(|i| (((i * 37 + 71) % 511) as f32 - 255.) / 4.)
            .collect::<Vec<_>>();
        let scores = Tensor::from_vec(values, heads * rows * columns + 5, &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap()
            .narrow(0, 5, heads * rows * columns)
            .unwrap()
            .reshape((1, heads, rows, columns))
            .unwrap();
        let mask = Tensor::from_vec(
            (0..rows)
                .flat_map(|row| {
                    (0..columns).map(move |col| {
                        if col <= columns - rows + row {
                            0f32
                        } else {
                            f32::NEG_INFINITY
                        }
                    })
                })
                .collect::<Vec<_>>(),
            (1, 1, rows, columns),
            &device,
        )
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
        let mut p = PreparedProgram::new(&device).unwrap();
        let scale = 1. / (dim as f64).sqrt();
        let scaled = p.affine(&scores, scale, 0.).unwrap();
        let masked = p.binary("badd", &scaled, &mask).unwrap();
        let wide = p.cast(&masked, DType::F32).unwrap();
        let probability = p.softmax_last(&wide).unwrap();
        let reference = p.cast(&probability, DType::BF16).unwrap();
        let actual = p
            .prefill_attention_probabilities(&scores, &mask, scale)
            .unwrap();
        let scratch = scores.copy().unwrap();
        p.copy_into(&scores, &scratch).unwrap();
        let in_place = p
            .prefill_attention_probabilities_in_place(&scratch, &mask, scale)
            .unwrap();
        p.run().unwrap();
        exact(&actual, &reference, "fused prefill probabilities");
        exact(&in_place, &actual, "in-place prefill probabilities");
        device.synchronize().unwrap();
        // SAFETY: All tensors and launch closures outlive this graph.
        let mut graph = unsafe { CapturedGraph::capture(&device, || p.run()) }.unwrap();
        assert_eq!(graph.allocation_nodes().unwrap(), 0);
        for _ in 0..3 {
            graph.replay().unwrap();
            exact(&actual, &reference, "replayed prefill probabilities");
            exact(
                &in_place,
                &actual,
                "replayed in-place prefill probabilities",
            );
        }
        for scale in [0., f64::NAN, f64::INFINITY, f64::MAX, f64::MIN_POSITIVE] {
            assert!(
                p.prefill_attention_probabilities(&scores, &mask, scale)
                    .is_err()
            );
        }
    }
}

/// Compares the eager fusion with the exact BF16 attention score pipeline.
/// Dense and MoE share 16 query heads after QK reduces their different KV maps.
/// Full chunks, an irregular live length with a finite bias, and the tail
/// shape cover long rows and the shared per-row mask without model artifacts.
#[test]
fn eager_bf16_prefill_score_fusion_matches_candle_probability_bits() {
    const HEADS: usize = 16;
    const SCALE: f64 = 1. / 16.;
    // SAFETY: All input and output buffers use this test's private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let bounded = std::env::var_os("TAU_TEST_SCORE_FUSION_SANITIZER_SMALL").is_some();
    let cases: &[(usize, usize, bool)] = if bounded {
        &[(256, 256, false), (17, 273, true)]
    } else {
        &[
            (256, 256, false),
            (256, 1280, false),
            (256, 4096, false),
            (256, 273, true),
            (12, 4108, false),
        ]
    };
    for &(rows, columns, finite_bias) in cases {
        let scores = Tensor::from_vec(
            (0..HEADS * rows * columns)
                .map(|i| {
                    let head = i / (rows * columns);
                    let row = i / columns % rows;
                    let col = i % columns;
                    let pattern =
                        (head * 19 + row * 41 + col * 37 + ((head + row) * col) % 101)
                            % 509;
                    (pattern as f32 - 254.) / 4.
                })
                .collect::<Vec<_>>(),
            (1, HEADS, rows, columns),
            &device,
        )
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
        let mask = Tensor::from_vec(
            (0..rows)
                .flat_map(|row| {
                    (0..columns).map(move |col| {
                        if col > columns - rows + row {
                            f32::NEG_INFINITY
                        } else if finite_bias {
                            (((col * 7 + row * 13) % 29) as f32 - 14.) / 64.
                        } else {
                            0.
                        }
                    })
                })
                .collect::<Vec<_>>(),
            (1, 1, rows, columns),
            &device,
        )
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
        let scaled = (&scores * SCALE).unwrap();
        let masked = scaled.broadcast_add(&mask).unwrap();
        let wide = masked.to_dtype(DType::F32).unwrap();
        let expected = candle_nn::ops::softmax_last_dim(&wide)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let actual =
            crate::components::gated_attention::prefill_attention_probabilities(
                &scores, &mask, SCALE,
            )
            .unwrap();
        exact(
            &actual,
            &expected,
            &format!("eager BF16 probabilities (rows={rows}, live={columns})"),
        );
    }
}
