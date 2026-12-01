//! Bounded CPU decoding for immutable FP8 scalar and codepoint goldens.

use super::super::{invalid, read_f32, weight_pair};
use crate::loader::checkpoint::ModelCheckpoint;
use crate::safetensors::CheckpointTensor;
use crate::{ModelLoadError, WeightDType};

/// Lists native FP8 payloads for coverage assertions on the shared reader.
pub(super) fn fp8_names(checkpoint: &ModelCheckpoint) -> impl Iterator<Item = &str> {
    checkpoint.names().filter(|name| {
        checkpoint.tensor(name).unwrap().info().weight_dtype()
            == Some(WeightDType::Fp8E4M3)
    })
}

/// Borrows encoded values/scales for CPU scalar goldens without allocating a
/// decoded model. Production owns pair validation; only tests decode samples.
pub(super) struct WeightView<'a> {
    pub(super) weights: CheckpointTensor<'a>,
    scales: CheckpointTensor<'a>,
}

/// Uses the runtime's pairing rules before exposing scalar reference reads.
pub(super) fn weight_view<'a>(
    checkpoint: &'a ModelCheckpoint,
    name: &str,
) -> Result<WeightView<'a>, ModelLoadError> {
    let (weights, scales) = weight_pair(checkpoint, name)?;
    Ok(WeightView { weights, scales })
}

impl WeightView<'_> {
    /// Decodes one matrix element for CPU golden comparisons using its block
    /// and expert scale. Dense weights use matrix 0; no prefill/decode execution
    /// or full-model dequantized allocation is involved.
    pub(super) fn value(
        &self,
        matrix: usize,
        row: usize,
        column: usize,
    ) -> Result<f32, ModelLoadError> {
        let shape = self.weights.info().shape();
        let matrices = if shape.len() == 3 { shape[0] } else { 1 };
        let rows = shape[shape.len() - 2];
        let columns = shape[shape.len() - 1];
        if matrix >= matrices || row >= rows || column >= columns {
            return Err(invalid("FP8 weight index is outside its shape"));
        }
        let weight = self.weights.data()[(matrix * rows + row) * columns + column];
        let scale_index = (matrix * rows.div_ceil(128) + row / 128)
            * columns.div_ceil(128)
            + column / 128;
        let scale = read_f32(&self.scales.data()[scale_index * 4..][..4]);
        let value = decode_e4m3(weight) * scale;
        if !value.is_finite() {
            return Err(invalid("dequantized FP8 weight overflows F32"));
        }
        Ok(value)
    }
}

/// Converts a checkpoint byte for scalar inspection and codepoint golden tests.
/// E4M3FN has bias 7, subnormals, signed zero and two NaN encodings, but no Inf.
pub(super) fn decode_e4m3(byte: u8) -> f32 {
    let exponent = (byte >> 3) & 15;
    let fraction = byte & 7;
    let magnitude = if exponent == 0 {
        f32::from(fraction) / 512.0
    } else if exponent == 15 && fraction == 7 {
        f32::NAN
    } else {
        f32::from_bits((u32::from(exponent) + 120) << 23 | u32::from(fraction) << 20)
    };
    if byte & 128 == 0 {
        magnitude
    } else {
        -magnitude
    }
}
