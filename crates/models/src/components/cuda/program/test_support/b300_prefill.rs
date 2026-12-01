//! Reads frozen B300 prefill operands and compares operator outputs on RTX.

use candle::{DType, Device, Tensor};
use half::bf16;
use serde_json::{Value, json};
use std::collections::HashMap;

/// Loads one profiled span and preserves the producer's logical shape and
/// physical KV strides. The fixture contains stored BF16 operands, independent
/// output references and stride receipts from the B300 prefill graph.
pub(in crate::components) struct Span {
    pub(in crate::components) tensors: HashMap<String, Tensor>,
}

impl Span {
    pub(in crate::components) fn get(&self, stage: &str) -> &Tensor {
        &self.tensors[&format!("layer-3-{stage}")]
    }

    pub(in crate::components) fn strides(&self, stage: &str) -> Vec<usize> {
        self.get(&format!("{stage}-strides"))
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .map(|&stride| stride as usize)
            .collect()
    }

    /// Rebuilds the retained allocation behind each live KV prefix so grouped
    /// cuBLAS sees the same head and token strides as the captured plan.
    pub(in crate::components) fn kv(&self, stage: &str, device: &Device) -> Tensor {
        let input = self.get(stage).to_device(device).unwrap();
        let (batch, heads, live, width) = input.dims4().unwrap();
        let strides = self.strides(stage);
        let capacity = strides[1] / width;
        assert!(capacity >= live);
        let stored = if strides[3] == 1 {
            let padding = Tensor::zeros(
                (batch, heads, capacity - live, width),
                DType::BF16,
                device,
            )
            .unwrap();
            Tensor::cat(&[&input, &padding], 2).unwrap()
        } else {
            let transposed = input.transpose(2, 3).unwrap().contiguous().unwrap();
            let padding = Tensor::zeros(
                (batch, heads, width, capacity - live),
                DType::BF16,
                device,
            )
            .unwrap();
            Tensor::cat(&[&transposed, &padding], 3)
                .unwrap()
                .transpose(2, 3)
                .unwrap()
        };
        let view = stored.narrow(2, 0, live).unwrap();
        assert_eq!(view.stride(), strides);
        view
    }
}

pub(in crate::components) fn bits(tensor: &Tensor) -> Vec<bf16> {
    tensor
        .to_device(&Device::Cpu)
        .unwrap()
        .contiguous()
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

/// Compares a live RTX store to its B300 witness. Different cuBLAS tactics
/// and transcendental instructions can round a borderline value differently.
pub(in crate::components) fn compare(actual: &[bf16], expected: &Tensor) -> Value {
    let expected = bits(expected);
    assert_eq!(actual.len(), expected.len());
    let mut different = 0;
    let mut beyond_adjacent = 0;
    let mut max_abs = 0.0f64;
    let mut error = 0.0f64;
    let mut reference = 0.0f64;
    for (&a, &b) in actual.iter().zip(&expected) {
        assert!(a.is_finite() && b.is_finite(), "non-finite operator output");
        if a.to_bits() != b.to_bits() {
            different += 1;
            if a.to_bits().abs_diff(b.to_bits()) > 1
                && !(a.to_f32() == 0.0 && b.to_f32() == 0.0)
            {
                beyond_adjacent += 1;
            }
        }
        let delta = a.to_f64() - b.to_f64();
        max_abs = max_abs.max(delta.abs());
        error += delta * delta;
        reference += b.to_f64() * b.to_f64();
    }
    json!({
        "values": actual.len(),
        "different_bits": different,
        "beyond_adjacent": beyond_adjacent,
        "max_absolute_error": max_abs,
        "relative_l2": (error / reference).sqrt(),
    })
}
