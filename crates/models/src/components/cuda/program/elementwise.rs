//! Small native elementwise and single-token positional operations.
//! Chunk-wide arithmetic helpers live in the sibling tensor/prefill builders.

use super::{NativeOpKind, PreparedProgram, error};
use candle::{Result, Tensor};

impl PreparedProgram {
    /// Validates and records one small decode operation using the native kind:
    /// 0 embeds a token, 1 adds residuals, 2 extracts packed queries, 3 gates the
    /// attention result, 4 writes the new KV slot, and 5 applies a scalar sigmoid
    /// gate. Metadata supplies changing
    /// token/position values; dimensions and output addresses stay fixed.
    #[allow(clippy::too_many_arguments)]
    pub fn elementwise(
        &mut self,
        kind: i32,
        inputs: &[&Tensor],
        output: Tensor,
        elements: usize,
        width: usize,
        capacity: usize,
        transposed: bool,
    ) -> Result<Tensor> {
        let valid = elements > 0
            && width > 0
            && elements.is_multiple_of(width)
            && match (kind, inputs) {
                (0, [weight, _]) => {
                    weight.dims().len() == 2
                        && weight.dims()[1] == width
                        && elements == width
                        && output.elem_count() == elements
                }
                (1, [a, b]) => {
                    a.elem_count() == elements
                        && b.elem_count() == elements
                        && output.elem_count() == elements
                }
                (2, [packed]) => {
                    packed.elem_count() == 2 * elements
                        && output.elem_count() == elements
                }
                (3 | 6, [context, packed]) => {
                    context.elem_count() == elements
                        && packed.elem_count() == 2 * elements
                        && output.elem_count() == elements
                }
                (4, [input, _]) => {
                    capacity > 0
                        && input.elem_count() == elements
                        && elements.checked_mul(capacity) == Some(output.elem_count())
                }
                (5, [input, gate]) => {
                    input.elem_count() == elements
                        && gate.elem_count() == 1
                        && output.elem_count() == elements
                }
                (7, [input, gate]) => {
                    input.elem_count() == elements
                        && gate.elem_count() == elements
                        && output.elem_count() == elements
                }
                _ => false,
            };
        if !valid {
            candle::bail!("invalid prepared elementwise buffer contract")
        }
        self.operation(
            output,
            inputs,
            NativeOpKind::Elementwise {
                kind,
                n: i32::try_from(elements).map_err(error)?,
                width: i32::try_from(width).map_err(error)?,
                capacity: i32::try_from(capacity).map_err(error)?,
                transposed: i32::from(transposed),
            },
        )
    }

    /// Prepares a residual sum in a separate slot, preserving both input tensors.
    pub fn add(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        if a.shape() != b.shape() {
            candle::bail!("prepared residual shape mismatch")
        }
        let output = self.buffer(a.shape().clone())?;
        self.elementwise(1, &[a, b], output, a.elem_count(), a.elem_count(), 0, false)
    }

    /// Applies one learned sigmoid gate to a token's vector. Exponential, sum,
    /// reciprocal and product each preserve ordinary BF16 rounding boundaries.
    #[cfg(test)]
    pub fn scalar_gate(&mut self, input: &Tensor, gate: &Tensor) -> Result<Tensor> {
        let output = self.buffer(input.shape().clone())?;
        self.elementwise(
            5,
            &[input, gate],
            output,
            input.elem_count(),
            input.elem_count(),
            0,
            false,
        )
    }

    /// Prepares partial RoPE using retained sine/cosine tables. Execution reads
    /// the current position from metadata, rotates the leading head dimensions,
    /// and copies the remaining dimensions without recapturing for each token.
    #[cfg(test)]
    pub fn rope(
        &mut self,
        input: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        metadata: &Tensor,
        dim: usize,
        rotary: usize,
    ) -> Result<Tensor> {
        if dim == 0
            || rotary == 0
            || rotary > dim
            || !rotary.is_multiple_of(2)
            || !input.elem_count().is_multiple_of(dim)
            || cos.dims() != sin.dims()
            || cos.dims().len() != 2
            || cos.dims()[1] != rotary / 2
        {
            candle::bail!("invalid prepared RoPE buffer contract")
        }
        let output = self.buffer(input.shape().clone())?;
        self.operation(
            output,
            &[input, cos, sin, metadata],
            NativeOpKind::Rope {
                n: i32::try_from(input.elem_count()).map_err(error)?,
                dim: i32::try_from(dim).map_err(error)?,
                rotary: i32::try_from(rotary).map_err(error)?,
            },
        )
    }
}
