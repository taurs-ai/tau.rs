use super::*;

/// Compares Q and the full physical K cache against staged rotary arithmetic.
/// Distinct input generations exercise address-stable replay and unchanged
/// cache padding under both coefficient policies used by the BF16 models.
#[test]
fn direct_qk_rotary_preserves_both_coefficient_contracts() {
    use crate::components::CapturedGraph;
    use candle::Var;

    // SAFETY: Every operand and capture stays on this private CUDA stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let (dim, rotary, offset) = (256, 64, 7);
    for (rows, query_heads, kv_heads, dtype) in [
        (2, 16, 2, DType::BF16),
        (255, 16, 4, DType::F32),
        (256, 24, 4, DType::BF16),
        (257, 24, 4, DType::F32),
        (1036, 16, 2, DType::F32),
        (2048, 16, 4, DType::BF16),
        (2048, 24, 4, DType::F32),
    ] {
        let capacity = offset + rows + 11;
        let make = |shape: Vec<usize>, salt, dtype| {
            Tensor::from_vec(
                (0..shape.iter().product())
                    .map(|i| ((i * 97 + salt) % 509) as f32 / 127. - 2.)
                    .collect::<Vec<_>>(),
                shape,
                &device,
            )
            .unwrap()
            .to_dtype(dtype)
            .unwrap()
        };
        let q =
            Var::zeros((1, rows + 1, query_heads, dim), DType::BF16, &device).unwrap();
        let k = Var::zeros((1, rows + 1, kv_heads, dim), DType::BF16, &device).unwrap();
        let query = q.narrow(1, 1, rows).unwrap().transpose(1, 2).unwrap();
        let key = k.narrow(1, 1, rows).unwrap().transpose(1, 2).unwrap();
        let cosine = make(vec![capacity, rotary / 2], 11, dtype)
            .narrow(0, offset, rows)
            .unwrap();
        let sine = make(vec![capacity, rotary / 2], 13, dtype)
            .narrow(0, offset, rows)
            .unwrap();
        let initial_cache = make(vec![1, kv_heads, capacity, dim], 19, DType::BF16);
        let cache = initial_cache.copy().unwrap();
        let poison = Tensor::full(f32::NAN, query.shape().clone(), &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let output = poison.copy().unwrap();
        let mut direct = PreparedProgram::new(&device).unwrap();
        direct
            .rotary_bf16_layout_into(&query, &cosine, &sine, rotary, output.clone())
            .unwrap();
        direct
            .rotary_bf16_layout_into(
                &key,
                &cosine,
                &sine,
                rotary,
                cache.narrow(2, offset, rows).unwrap(),
            )
            .unwrap();
        let reference = |input: &Tensor| {
            let prefix = input.narrow(3, 0, rotary).unwrap().contiguous().unwrap();
            let prefix = candle_nn::rotary_emb::rope(
                &prefix.to_dtype(dtype).unwrap(),
                &cosine,
                &sine,
            )
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
            Tensor::cat(
                &[&prefix, &input.narrow(3, rotary, dim - rotary).unwrap()],
                3,
            )
            .unwrap()
        };
        direct.run().unwrap();
        device.synchronize().unwrap();
        // SAFETY: The program and views outlive the capture and all replays.
        let mut graph =
            unsafe { CapturedGraph::capture(&device, || direct.run()) }.unwrap();
        assert_eq!(graph.allocation_nodes().unwrap(), 0);
        for (step, salt) in [3, 29, 3].into_iter().enumerate() {
            q.set(&make(q.dims().to_vec(), salt, DType::BF16)).unwrap();
            k.set(&make(k.dims().to_vec(), salt + 5, DType::BF16))
                .unwrap();
            PreparedProgram::copy_now(&poison, &output).unwrap();
            PreparedProgram::copy_now(&initial_cache, &cache).unwrap();
            if step == 0 {
                direct.run().unwrap();
            } else {
                graph.replay().unwrap();
            }
            let expected_cache = initial_cache.copy().unwrap();
            expected_cache
                .slice_set(&reference(&key).contiguous().unwrap(), 2, offset)
                .unwrap();
            exact(&output, &reference(&query), "direct packed Q");
            exact(&cache, &expected_cache, "direct K and untouched cache rows");
        }
    }
}

/// A real normalized-query/rotary-coefficient tuple lands exactly on a BF16
/// midpoint if the first-half products are separately rounded. The original FMA
/// stays just above that midpoint. Keep this independently frozen scalar value
/// alongside broad trig tests so future fusion cannot silently reassociate it.
#[test]
fn prefill_rotary_preserves_trained_bf16_midpoint() {
    // SAFETY: Every retained tensor and launch belongs to this private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let input = Tensor::new(&[[[[-225f32 / 512., -53. / 64.]]]], &device)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let cos = Tensor::new(&[[0.79123926f32]], &device).unwrap();
    let sin = Tensor::new(&[[0.6115067f32]], &device).unwrap();
    let mut p = PreparedProgram::new(&device).unwrap();
    let output = p.rotary_bf16_storage(&input, &cos, &sin, 2).unwrap();
    p.run().unwrap();
    let first = output
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()[0];
    assert_eq!(first.to_bits(), (163f32 / 1024.).to_bits());
}
