//! Test-only readback helpers for prepared operators.

pub(in crate::components) mod b300_prefill;

use candle::{DType, Tensor};

/// Compares all bits after dtype widening; signed zero is part of the contract.
pub(in crate::components) fn exact(a: &Tensor, b: &Tensor) {
    assert_eq!(a.dims(), b.dims());
    let bits = |t: &Tensor| {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(a), bits(b));
}

impl super::PreparedProgram {
    /// Lets operator tests verify rejected binds leave the operation list intact.
    pub(in crate::components) fn operation_count(&self) -> usize {
        self.operations.len()
    }
}
