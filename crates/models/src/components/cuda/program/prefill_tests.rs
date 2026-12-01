//! Same-input gates for the arithmetic and storage bridges used by chunk plans.

use super::test_support::exact;
use super::*;
use candle::{D, Module};

/// A bound destination uses an exclusive storage lock during enqueue.
#[test]
fn bound_prefill_rejects_aliased_outputs_before_enqueue() {
    // SAFETY: This test keeps all storage on its private device stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let mut program = PreparedProgram::new(&device).unwrap();
    let bf16 = Tensor::zeros((4, 16), DType::BF16, &device).unwrap();
    let weights = Tensor::zeros((16, 16), DType::BF16, &device).unwrap();
    let alias = bf16.narrow(0, 0, 2).unwrap();
    let borrowed = bf16.narrow(0, 2, 2).unwrap();
    let error = program
        .matmul_output(&alias, &weights, Some(&borrowed))
        .unwrap_err();
    assert!(error.to_string().contains("aliases output"));

    let residual = Tensor::zeros((1, 4, 16), DType::F32, &device).unwrap();
    let branch = bf16.unsqueeze(0).unwrap();
    let output = residual.narrow(1, 0, 4).unwrap();
    let error = program
        .fp32_residual_add_into(&residual, &branch, &output)
        .unwrap_err();
    assert!(error.to_string().contains("aliases output"));
    assert!(program.cast_into(&bf16, &bf16).is_err());
}

/// Exercises strided casts/unary/scalars, reduction and broadcasting from the
/// actual eager kernels. These are especially sensitive in packed query norms.
#[test]
fn prepared_prefill_tensor_arithmetic_matches_eager() {
    // SAFETY: All data and operations stay on the test's private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let values = (0..17 * 4 * 64)
        .map(|i| ((i * 17 % 127) as f32 - 63.) / 64.)
        .collect::<Vec<_>>();
    let raw = Tensor::from_vec(values, (1, 17, 4, 64), &device)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let input = raw.narrow(3, 0, 32).unwrap();
    let mut p = PreparedProgram::new(&device).unwrap();
    let x = p.cast(&input, DType::F32).unwrap();
    let square = p.unary("usqr", &x).unwrap();
    let sum = p.sum_last(&square).unwrap();
    let mean = p.affine(&sum, 1. / 32., 1e-6).unwrap();
    let root = p.unary("usqrt", &mean).unwrap();
    let inv = p.unary("urecip", &root).unwrap();
    let norm = p.binary("bmul", &x, &inv).unwrap();
    let sigmoid = p.unary("usigmoid", &input).unwrap();
    let rounded = p.cast(&norm, DType::BF16).unwrap();
    p.run().unwrap();
    let xf = input.to_dtype(DType::F32).unwrap();
    let sq = xf.sqr().unwrap();
    let su = sq.sum_keepdim(D::Minus1).unwrap();
    let me = (su.affine(1. / 32., 0.).unwrap() + 1e-6).unwrap();
    let no = xf
        .broadcast_mul(&me.sqrt().unwrap().recip().unwrap())
        .unwrap();
    exact(&square, &sq);
    exact(&sum, &su);
    exact(&mean, &me);
    exact(&norm, &no);
    exact(&sigmoid, &candle_nn::ops::sigmoid(&input).unwrap());
    exact(&rounded, &no.to_dtype(DType::BF16).unwrap());
}

/// Checks whole-chunk embedding, causal masking, rotary arithmetic, rectangular
/// concatenation and vendor attention-shaped matrix products independently.
#[test]
fn prepared_prefill_layout_and_attention_primitives_match_eager() {
    // SAFETY: This test owns all work on one private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let ids = Tensor::new(&[1u32, 7, 2, 0, 15], &device).unwrap();
    let weight = Tensor::from_vec(
        (0..16 * 128)
            .map(|i| (i % 71) as f32 / 32.)
            .collect::<Vec<_>>(),
        (16, 128),
        &device,
    )
    .unwrap()
    .to_dtype(DType::BF16)
    .unwrap();
    let q = Tensor::from_vec(
        (0..4 * 5 * 16)
            .map(|i| (i % 31) as f32 / 17.)
            .collect::<Vec<_>>(),
        (1, 4, 5, 16),
        &device,
    )
    .unwrap();
    let cos = Tensor::full(0.7f32, (5, 8), &device).unwrap();
    let sin = Tensor::full(0.3f32, (5, 8), &device).unwrap();
    let metadata = Tensor::new(&[5u32, 3], &device).unwrap();
    let mut p = PreparedProgram::new(&device).unwrap();
    let embedding = p.embed(&ids, &weight).unwrap();
    let mask = p.causal_mask(&metadata, 5, 8).unwrap();
    let rotated = p.rotary(&q, &cos, &sin).unwrap();
    let packed = p
        .concat_last(&[&q.narrow(3, 0, 8).unwrap(), &q.narrow(3, 8, 8).unwrap()])
        .unwrap();
    let qb = q.to_dtype(DType::BF16).unwrap();
    let kt = qb.transpose(2, 3).unwrap().contiguous().unwrap();
    let scores = p.matmul(&qb, &kt).unwrap();
    let f = p.cast(&scores, DType::F32).unwrap();
    let probs = p.softmax_last(&f).unwrap();
    p.run().unwrap();
    exact(
        &embedding,
        &candle_nn::Embedding::new(weight, 128)
            .forward(&ids)
            .unwrap()
            .reshape((1, 5, 128))
            .unwrap(),
    );
    exact(
        &rotated,
        &candle_nn::rotary_emb::rope(&q, &cos, &sin).unwrap(),
    );
    exact(&packed, &q);
    exact(&scores, &qb.matmul(&kt).unwrap());
    exact(
        &probs,
        &candle_nn::ops::softmax_last_dim(
            &qb.matmul(&kt).unwrap().to_dtype(DType::F32).unwrap(),
        )
        .unwrap(),
    );
    let expected = (0..5)
        .flat_map(|r| {
            (0..8).map(move |c| if c > 3 + r { f32::NEG_INFINITY } else { 0. })
        })
        .collect::<Vec<_>>();
    exact(
        &mask,
        &Tensor::from_vec(expected, (1, 1, 5, 8), &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap(),
    );
}
