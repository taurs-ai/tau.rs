//! Frozen trained prefill boundaries and direct-cache grouped GEMM qualification.

mod b300_dense_replay;
mod decode_preparation;
mod fused_context;
mod gate;
mod gemm;
mod layout;
mod paged_handoff;
mod probabilities;
mod rotary;
use crate::components::cuda::program::write_metadata;
use crate::components::{PreparedProgram, ProgramBuffers, ProgramResources};
use candle::{DType, Tensor};
use std::path::PathBuf;

/// Compares stored BF16 values exactly, including signed zero, while preserving
/// NaNs in deliberately poisoned unused storage outside the compared live view.
fn exact(actual: &Tensor, expected: &Tensor, boundary: &str) {
    assert_eq!(actual.dims(), expected.dims(), "{boundary} shape");
    let bits = |t: &Tensor| {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    };
    let a = bits(actual);
    let b = bits(expected);
    let differing = a.iter().zip(&b).filter(|(a, b)| a != b).count();
    if differing > 0 {
        for (i, (a, b)) in a
            .iter()
            .zip(&b)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .take(8)
        {
            eprintln!(
                "{boundary}[{i}] actual={} expected={}",
                f32::from_bits(*a),
                f32::from_bits(*b)
            );
        }
    }
    assert_eq!(differing, 0, "{boundary}: {differing}/{} differ", a.len());
}

/// Reproduces the existing expanded-KV cuBLAS path. It remains independent of
/// the direct-cache builder and is used only as an explicit numerical control.
fn expanded(input: &Tensor, heads: usize) -> Tensor {
    candle_transformers::utils::repeat_kv(input.clone(), heads / input.dim(1).unwrap())
        .unwrap()
        .contiguous()
        .unwrap()
}
