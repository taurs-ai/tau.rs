//! Replay contract for handing paged prefill storage to the decode path.

use super::b300_dense_replay::bits;
use super::fused_context::{WIDTH, check_replay};
use crate::components::{PreparedProgram, new_capture_device};
use candle::{DType, Tensor};
use half::bf16;

/// Verifies the paged prefix and one-shot handoff against the original linear decoder.
#[test]
#[ignore = "requires the SM120 paged attention bundle and RTX GPU"]
fn rtx_paged_prefill_handoff_preserves_live_kv_and_linear_decode() {
    for (query_heads, kv_heads, coefficients) in [
        (16, 2, DType::F32),
        (16, 4, DType::BF16),
        (24, 4, DType::BF16),
    ] {
        check_paged_prefill_handoff(query_heads, kv_heads, coefficients);
    }
}

fn check_paged_prefill_handoff(
    query_heads: usize,
    kv_heads: usize,
    coefficients: DType,
) {
    // SAFETY: The test owns every retained tensor on one private capture stream.
    let device = unsafe { new_capture_device(0) }.unwrap();
    let backend =
        tau_cuda_kernels::FlashInferAttention::required_for_paged(120).unwrap();
    let (page_capacity, capacity, live, rotary) = (192, 257, 130, 64);
    let cache = |tokens| {
        Tensor::full(bf16::NAN, (1, kv_heads, tokens, WIDTH), &device).unwrap()
    };
    let (cached_key, cached_value) = (cache(page_capacity), cache(page_capacity));
    let tensor = |count, salt| {
        let data: Vec<bf16> = (0..count)
            .map(|index| {
                let x = ((index * 43 + salt) % 251) as f32 - 125.;
                bf16::from_f32(x * 0.00625)
            })
            .collect();
        Tensor::from_vec(data, count, &device).unwrap()
    };
    let cos = Tensor::full(0.923f32, (capacity, rotary / 2), &device)
        .unwrap()
        .to_dtype(coefficients)
        .unwrap();
    let sin = Tensor::full(0.385f32, (capacity, rotary / 2), &device)
        .unwrap()
        .to_dtype(coefficients)
        .unwrap();
    let qw = tensor(WIDTH, 9);
    let kw = tensor(WIDTH, 17);
    let epsilon = 1e-6;
    let spans = [(0, 63), (63, 67)];
    let mut key_pieces = Vec::new();
    let mut value_pieces = Vec::new();
    for (offset, rows) in spans {
        let qg = tensor(rows * query_heads * 2 * WIDTH, 11 + offset)
            .reshape((1, rows, query_heads, 2 * WIDTH))
            .unwrap();
        let key = tensor(rows * kv_heads * WIDTH, 13 + offset)
            .reshape((1, rows, kv_heads, WIDTH))
            .unwrap();
        let val = tensor(rows * kv_heads * WIDTH, 19 + offset)
            .reshape((1, rows, kv_heads, WIDTH))
            .unwrap();
        let mut expected = PreparedProgram::new(&device).unwrap();
        let normal = expected
            .norm(&key, &kw, epsilon)
            .unwrap()
            .transpose(1, 2)
            .unwrap();
        let ref_buffer = expected.buffer((1, kv_heads, rows, WIDTH)).unwrap();
        let rotated = expected
            .rotary_bf16_layout_into(
                &normal,
                &cos.narrow(0, offset, rows).unwrap(),
                &sin.narrow(0, offset, rows).unwrap(),
                rotary,
                ref_buffer,
            )
            .unwrap();
        expected.run().unwrap();
        key_pieces.push(rotated);
        value_pieces.push(val.transpose(1, 2).unwrap());
        let mut candidate = PreparedProgram::new(&device).unwrap();
        let context = candidate
            .prepare_paged_prefill(
                backend,
                &qg,
                &key,
                &val,
                (&qw, epsilon),
                (&kw, epsilon),
                (&cos, &sin, rotary),
                (&cached_key, &cached_value),
                offset,
            )
            .unwrap();
        // `check_replay` clears its output, so give it the underlying contiguous view.
        let packed = context.transpose(1, 2).unwrap();
        let result = check_replay(&device, &candidate, &packed);
        assert!(result.iter().all(|x| x.is_finite()));
    }
    let reference_key = Tensor::cat(&key_pieces, 2).unwrap();
    let reference_value = Tensor::cat(&value_pieces, 2).unwrap();
    let logical = |x: &Tensor| {
        x.reshape((1, page_capacity / 64, kv_heads, 64, WIDTH))
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap()
            .reshape((1, kv_heads, page_capacity, WIDTH))
            .unwrap()
    };
    let linear_key = logical(&cached_key);
    let linear_value = logical(&cached_value);
    let same_bits = |a: &Tensor, b: &Tensor| {
        assert_eq!(a.dims(), b.dims());
        assert!(
            bits(a)
                .iter()
                .zip(bits(b))
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    };
    same_bits(&linear_key.narrow(2, 0, live).unwrap(), &reference_key);
    same_bits(&linear_value.narrow(2, 0, live).unwrap(), &reference_value);
    assert!(
        bits(&linear_value.narrow(2, live, page_capacity - live).unwrap())
            .iter()
            .all(|x| x.is_nan())
    );
    let qg = tensor(query_heads * 2 * WIDTH, 23);
    let k = tensor(kv_heads * WIDTH, 29);
    let v = tensor(kv_heads * WIDTH, 31);
    let mut program = PreparedProgram::new(&device).unwrap();
    let metadata = Tensor::new(&[0u32, live as u32], &device).unwrap();
    let linear_key = Tensor::cat(&[reference_key, cache(capacity - live)], 2)
        .unwrap()
        .contiguous()
        .unwrap();
    let linear_value = Tensor::cat(&[reference_value, cache(capacity - live)], 2)
        .unwrap()
        .contiguous()
        .unwrap();
    let (converted_key, converted_value) = (cache(capacity), cache(capacity));
    let pages_before = (bits(&cached_key), bits(&cached_value));
    crate::components::gated_attention::linearize_prefill_pages(
        (&cached_key, &cached_value),
        (&converted_key, &converted_value),
        live,
    )
    .unwrap();
    same_bits(&linear_key, &converted_key);
    same_bits(&linear_value, &converted_value);
    for (before, after) in [
        (pages_before.0, bits(&cached_key)),
        (pages_before.1, bits(&cached_value)),
    ] {
        assert!(
            before
                .iter()
                .zip(after)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    let context =
        |program: &mut PreparedProgram, k_cache: &Tensor, v_cache: &Tensor| {
            let q = program
                .attention_prepare(
                    &qg,
                    &k,
                    &v,
                    (&qw, epsilon),
                    (&kw, epsilon),
                    (&cos, &sin, rotary),
                    (k_cache, v_cache),
                    &metadata,
                    query_heads,
                    kv_heads,
                    WIDTH,
                    capacity,
                    tau_cuda_kernels::DecodeKvLayout::Linear,
                )
                .unwrap();
            program
                .attention(
                    &q,
                    k_cache,
                    v_cache,
                    &metadata,
                    query_heads,
                    kv_heads,
                    WIDTH,
                    capacity,
                    false,
                    crate::AttentionBlockSize::Tokens64,
                    true,
                )
                .unwrap()
        };
    let linear_out = context(&mut program, &linear_key, &linear_value);
    let converted_out = context(&mut program, &converted_key, &converted_value);
    program.run().unwrap();
    same_bits(&linear_out, &converted_out);
    same_bits(&linear_key, &converted_key);
    same_bits(&linear_value, &converted_value);
}
