use super::*;

/// Establishes the exact layout/conversion contracts before model integration.
/// Strided normalized rows, nonzero views, partial tails and FP32 rotary tables
/// cover the materialize/cast/rotation/concat sequence being fused. Gate checks
/// independently compare extraction, layout restoration and the existing gate.
#[test]
fn prefill_rotary_and_gate_fusion_preserve_original_boundaries() {
    use crate::components::CapturedGraph;
    // SAFETY: The program, all tensors and graphs share this private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    for (rows, heads, dim, rotated) in [
        (3, 2, 16, 8),
        (17, 4, 128, 32),
        (256, 16, 256, 64),
        (31, 2, 64, 64),
    ] {
        let make = |shape: Vec<usize>, salt| {
            Tensor::from_vec(
                (0..shape.iter().product::<usize>())
                    .map(|i| (((i * 37 + salt) % 251) as f32 - 125.) / 256.)
                    .collect::<Vec<_>>(),
                shape,
                &device,
            )
            .unwrap()
        };
        let raw = make(vec![1, rows + 2, heads, dim + 8], 13)
            .to_dtype(DType::BF16)
            .unwrap();
        let input = raw
            .narrow(1, 1, rows)
            .unwrap()
            .narrow(3, 0, dim)
            .unwrap()
            .transpose(1, 2)
            .unwrap();
        let coefficients = |salt| {
            Tensor::from_vec(
                (0..(rows + 3) * rotated / 2)
                    .map(|i| ((i + salt) as f32 / 23.).sin())
                    .collect::<Vec<_>>(),
                (rows + 3, rotated / 2),
                &device,
            )
            .unwrap()
            .narrow(0, 3, rows)
            .unwrap()
        };
        let cos = coefficients(29);
        let sin = coefficients(71);
        let mut p = PreparedProgram::new(&device).unwrap();
        let part = p
            .materialize(&input.narrow(3, 0, rotated).unwrap())
            .unwrap();
        let wide = p.cast(&part, DType::F32).unwrap();
        let reference = p.rotary(&wide, &cos, &sin).unwrap();
        let reference = p.cast(&reference, DType::BF16).unwrap();
        let reference = if rotated < dim {
            p.concat_last(&[
                &reference,
                &input.narrow(3, rotated, dim - rotated).unwrap(),
            ])
            .unwrap()
        } else {
            reference
        };
        let actual = p.rotary_bf16_storage(&input, &cos, &sin, rotated).unwrap();
        let qg = make(vec![1, rows, heads, 2 * dim], 97)
            .to_dtype(DType::BF16)
            .unwrap();
        let context = make(vec![1, heads, rows, dim], 113)
            .to_dtype(DType::BF16)
            .unwrap();
        let packed_context = p
            .materialize(&context.transpose(1, 2).unwrap())
            .unwrap()
            .reshape((1, rows, heads * dim))
            .unwrap();
        let gate = p
            .materialize(&qg.narrow(3, dim, dim).unwrap())
            .unwrap()
            .reshape((1, rows, heads * dim))
            .unwrap();
        let output = p.buffer(packed_context.shape().clone()).unwrap();
        let gated_reference = p
            .elementwise(
                7,
                &[&packed_context, &gate],
                output,
                context.elem_count(),
                context.elem_count(),
                0,
                false,
            )
            .unwrap();
        let gated = p.attention_gate_fp32(&context, &qg).unwrap();
        p.run().unwrap();
        exact(&actual, &reference, "fused rotary");
        exact(&gated, &gated_reference, "fused gate/layout");
        device.synchronize().unwrap();
        // SAFETY: All immutable launch parameters and slots outlive the graph.
        let mut graph = unsafe { CapturedGraph::capture(&device, || p.run()) }.unwrap();
        assert_eq!(graph.allocation_nodes().unwrap(), 0);
        for _ in 0..3 {
            graph.replay().unwrap();
            exact(&actual, &reference, "replayed fused rotary");
            exact(&gated, &gated_reference, "replayed fused gate/layout");
        }
    }
}

/// Checks full-chunk BF16 rotation and gate bit patterns against the original
/// elementwise operators, including address-stable cache appends.
#[test]
fn bf16_prefill_layout_matches_original_rotary_gate_and_cache_stores() {
    use crate::components::CapturedGraph;

    // SAFETY: This test retains all operands and launches on a private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let (rows, heads, dim, rotary, capacity, offset) = (256, 4, 256, 64, 281, 7);
    let make = |shape: Vec<usize>, salt: usize| {
        Tensor::from_vec(
            (0..shape.iter().product())
                .map(|i| ((i * 97 + salt) % 509) as f32 / 127. - 2.)
                .collect::<Vec<_>>(),
            shape,
            &device,
        )
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap()
    };
    let values = make(vec![1, rows, heads, dim], 3);
    let input = values.transpose(1, 2).unwrap();
    let cos = make(vec![rows + offset, rotary / 2], 29)
        .narrow(0, offset, rows)
        .unwrap();
    let sin = make(vec![rows + offset, rotary / 2], 31)
        .narrow(0, offset, rows)
        .unwrap();
    let rotated = candle_nn::rotary_emb::rope(
        &input.narrow(3, 0, rotary).unwrap().contiguous().unwrap(),
        &cos,
        &sin,
    )
    .unwrap();
    let rotated = Tensor::cat(
        &[&rotated, &input.narrow(3, rotary, dim - rotary).unwrap()],
        3,
    )
    .unwrap()
    .contiguous()
    .unwrap();

    let qg = make(vec![1, rows, heads, 2 * dim], 47);
    let context = make(vec![1, heads, rows, dim], 71);
    let gate = qg
        .narrow(3, dim, dim)
        .unwrap()
        .reshape((1, rows, heads * dim))
        .unwrap();
    let gate = candle_nn::ops::sigmoid(&gate).unwrap();
    let gated_reference = context
        .transpose(1, 2)
        .unwrap()
        .contiguous()
        .unwrap()
        .reshape((1, rows, heads * dim))
        .unwrap()
        .broadcast_mul(&gate)
        .unwrap();

    let mut program = PreparedProgram::new(&device).unwrap();
    let q = Tensor::zeros(input.shape().clone(), DType::BF16, &device).unwrap();
    let aliased_value = values.reshape(input.shape().clone()).unwrap();
    assert!(
        program
            .append_prefill_value(&values, aliased_value)
            .unwrap_err()
            .to_string()
            .contains("aliases output")
    );
    assert!(
        program
            .rotary_bf16_layout_into(&q, &cos, &sin, rotary, q.clone())
            .unwrap_err()
            .to_string()
            .contains("aliases output")
    );
    let broadcast_output = q
        .narrow(3, 0, 1)
        .unwrap()
        .broadcast_as(q.shape().clone())
        .unwrap();
    assert!(
        program
            .rotary_bf16_layout_into(&input, &cos, &sin, rotary, broadcast_output)
            .is_err()
    );
    let wrong_dtype =
        Tensor::zeros(input.shape().clone(), DType::F32, &device).unwrap();
    assert!(program.append_prefill_value(&values, wrong_dtype).is_err());
    assert_eq!(program.operation_count(), 0);
    let q = program
        .rotary_bf16_layout_into(&input, &cos, &sin, rotary, q)
        .unwrap();
    let (normal, reference_normal) = (
        make(vec![1, heads, capacity, dim], 83),
        make(vec![1, heads, capacity, dim], 83),
    );
    let (transposed, reference_transposed) = (
        make(vec![1, heads, dim, capacity], 89),
        make(vec![1, heads, dim, capacity], 89),
    );
    let (value, reference_value) = (
        make(vec![1, heads, capacity, dim], 101),
        make(vec![1, heads, capacity, dim], 101),
    );
    reference_normal.slice_set(&rotated, 2, offset).unwrap();
    reference_transposed
        .slice_set(
            &rotated.transpose(2, 3).unwrap().contiguous().unwrap(),
            3,
            offset,
        )
        .unwrap();
    reference_value
        .slice_set(&input.contiguous().unwrap(), 2, offset)
        .unwrap();
    program
        .rotary_bf16_layout_into(
            &input,
            &cos,
            &sin,
            rotary,
            normal.narrow(2, offset, rows).unwrap(),
        )
        .unwrap();
    program
        .rotary_bf16_layout_into(
            &input,
            &cos,
            &sin,
            rotary,
            transposed
                .narrow(3, offset, rows)
                .unwrap()
                .transpose(2, 3)
                .unwrap(),
        )
        .unwrap();
    program
        .append_prefill_value(&values, value.narrow(2, offset, rows).unwrap())
        .unwrap();
    let gated = program.attention_gate_bf16(&context, &qg).unwrap();

    let check = || {
        exact(&q, &rotated, "BF16 packed query");
        exact(
            &normal,
            &reference_normal,
            "normal cache, including untouched slots",
        );
        exact(
            &transposed,
            &reference_transposed,
            "transposed cache and untouched slots",
        );
        exact(&value, &reference_value, "value append and untouched slots");
        exact(&gated, &gated_reference, "BF16 sigmoid/output layout");
    };
    program.run().unwrap();
    check();
    device.synchronize().unwrap();
    // SAFETY: The recorded operations keep all address-stable views alive.
    let mut graph =
        unsafe { CapturedGraph::capture(&device, || program.run()) }.unwrap();
    assert_eq!(graph.allocation_nodes().unwrap(), 0);
    // Overwrite every live destination while retaining the prefix and suffix
    // sentinels, so the replay has to repopulate all cache and projection writes.
    let poison = Tensor::full(f32::NAN, q.shape().clone(), &device)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    normal.slice_set(&poison, 2, offset).unwrap();
    value.slice_set(&poison, 2, offset).unwrap();
    transposed
        .slice_set(
            &poison.transpose(2, 3).unwrap().contiguous().unwrap(),
            3,
            offset,
        )
        .unwrap();
    PreparedProgram::zero_now(&q).unwrap();
    PreparedProgram::zero_now(&gated).unwrap();
    graph.replay().unwrap();
    graph.synchronize().unwrap();
    check();
}
