//! Root-mean-square normalization variants.
//!
//! [`CenteredRmsNorm`] stores its learned scale as a zero-centered adjustment and
//! applies `1 + weight`. [`GatedRmsNorm`] stores the effective scale directly and
//! modulates its normalized output with an activation supplied by the caller. Both
//! variants calculate normalization in FP32 before restoring the input dtype.

pub(super) mod cuda;
mod gated;
mod residual;

use candle::{D, DType, Module, Result as CandleResult, Tensor};
use candle_nn::VarBuilder;
pub(crate) use gated::GatedRmsNorm;
use tau_cuda_kernels::RmsNormVectorBytes;

#[cfg(test)]
mod residual_precision_tests;

/// RMSNorm whose learned scale is stored as an offset from one.
#[derive(Debug, Clone)]
pub(crate) struct CenteredRmsNorm {
    weight: Tensor,
    eps: f64,
    optimize_kernel: bool,
    preferred_vector_bytes: RmsNormVectorBytes,
}

impl CenteredRmsNorm {
    /// Records prepared FP8 attention's Q normalization. A packed D256 Q/gate
    /// slice can use the strided kernel with the reference FP32 arithmetic.
    /// Contiguous views use the native contiguous normalization.
    pub(crate) fn prepare_prefill_query(
        &self,
        program: &mut super::PreparedProgram,
        input: &Tensor,
    ) -> CandleResult<Tensor> {
        if self.optimize_kernel
            && let Some(output) =
                program.strided_prefill_q_norm(input, &self.weight, self.eps)?
        {
            return Ok(output);
        }
        self.prepare_prefill(program, input)
    }

    /// Runs the packed Q RMSNorm during ordinary BF16 eager prefill.
    /// Use the same FP32 arithmetic as the strided fallback and store the
    /// resulting BF16 query directly for rotary. Unsupported shapes keep
    /// the normal eager dispatch.
    pub(crate) fn forward_bf16_prefill_query(
        &self,
        query: &Tensor,
    ) -> CandleResult<Tensor> {
        if self.optimize_kernel
            && query.device().is_cuda()
            && query.dtype() == DType::BF16
        {
            let resources = super::ProgramResources::for_execution(query.device())?;
            let mut program = super::PreparedProgram::with_resources(resources);
            let output = self.prepare_prefill_query(&mut program, query)?;
            program.run()?;
            return Ok(output);
        }
        self.forward(query)
    }

    /// Registers the same native or reference normalization used by this site.
    /// Strided packed queries keep the eager FP32 reduction and scalar sequence;
    /// making them contiguous before selection would change the arithmetic.
    pub(crate) fn prepare_prefill(
        &self,
        program: &mut super::PreparedProgram,
        input: &Tensor,
    ) -> CandleResult<Tensor> {
        if self.optimize_kernel
            && cuda::supports_centered_rms_norm(input, &self.weight, self.eps)
        {
            return program.norm(input, &self.weight, self.eps);
        }
        if self.optimize_kernel && input.device().is_cuda() {
            candle::bail!(
                "optimized CUDA prefill RMSNorm requires supported operands; select --optimize-kernel false for reference math"
            );
        }
        let x = program.cast(input, DType::F32)?;
        let sq = program.unary("usqr", &x)?;
        let sum = program.sum_last(&sq)?;
        let variance =
            program.affine(&sum, 1.0 / (*input.dims().last().unwrap() as f64), 0.)?;
        let variance = program.affine(&variance, 1., self.eps)?;
        let root = program.unary("usqrt", &variance)?;
        let inv = program.unary("urecip", &root)?;
        let normalized = program.binary("bmul", &x, &inv)?;
        let weight = program.cast(&self.weight, DType::F32)?;
        let weight = program.affine(&weight, 1., 1.)?;
        let scaled = program.binary("bmul", &normalized, &weight)?;
        program.cast(&scaled, input.dtype())
    }

    /// Borrows immutable normalization assets for a fused prepared operation.
    pub(super) fn prepared_parameters(&self) -> (&Tensor, f64) {
        (&self.weight, self.eps)
    }

    /// Retains this norm's scale and epsilon in the decode program and prepares
    /// a fixed output slot for the existing native centered RMSNorm kernel.
    pub(crate) fn prepare_decode_program(
        &self,
        program: &mut super::PreparedProgram,
        input: &Tensor,
    ) -> CandleResult<Tensor> {
        program.norm(input, &self.weight, self.eps)
    }

    /// Loads the learned zero-centered scale for one normalization site.
    pub(crate) fn new(
        size: usize,
        eps: f64,
        optimize_kernel: bool,
        vb: VarBuilder,
    ) -> CandleResult<Self> {
        let weight = vb.get(size, "weight")?;
        Ok(Self {
            preferred_vector_bytes: preferred_vector_bytes(&weight),
            weight,
            eps,
            optimize_kernel,
        })
    }

    /// Builds a normalization layer from an explicit weight for CUDA A/B tests.
    #[cfg(test)]
    pub(crate) fn from_weight_for_test(
        weight: Tensor,
        eps: f64,
        optimize_kernel: bool,
    ) -> Self {
        Self {
            preferred_vector_bytes: preferred_vector_bytes(&weight),
            weight,
            eps,
            optimize_kernel,
        }
    }
}

impl Module for CenteredRmsNorm {
    /// Normalizes the last dimension in FP32, then applies `1 + weight`.
    fn forward(&self, xs: &Tensor) -> CandleResult<Tensor> {
        if self.optimize_kernel
            && cuda::supports_centered_rms_norm(xs, &self.weight, self.eps)
        {
            // Call into CUDA kernel to compute RMS norm.
            return cuda::centered_rms_norm_cuda(
                xs,
                &self.weight,
                self.eps,
                self.preferred_vector_bytes,
            );
        }

        if self.optimize_kernel && xs.device().is_cuda() {
            candle::bail!(
                "optimized CUDA centered RMSNorm requires supported operands; select --optimize-kernel false for reference math"
            );
        }
        centered_rms_norm_reference(xs, &self.weight, self.eps)
    }
}

/// Regular calls select a compiled memory-access width from their actual layout.
fn preferred_vector_bytes(weight: &Tensor) -> RmsNormVectorBytes {
    if weight.device().is_cuda() {
        RmsNormVectorBytes::Auto
    } else {
        RmsNormVectorBytes::Scalar
    }
}

/// Candle implementation retained for unsupported native contracts and A/B tests.
fn centered_rms_norm_reference(
    xs: &Tensor,
    weight: &Tensor,
    eps: f64,
) -> CandleResult<Tensor> {
    let dtype = xs.dtype();
    let normalized = normalize_in_f32(xs, eps)?;
    let weight = (weight.to_dtype(DType::F32)? + 1.0)?;
    normalized.broadcast_mul(&weight)?.to_dtype(dtype)
}

/// Divides each vector by its root-mean-square magnitude using FP32 arithmetic.
fn normalize_in_f32(xs: &Tensor, eps: f64) -> CandleResult<Tensor> {
    let xs = xs.to_dtype(DType::F32)?;
    let variance = xs.sqr()?.mean_keepdim(D::Minus1)?;
    let inverse_rms = (variance + eps)?.sqrt()?.recip()?;
    xs.broadcast_mul(&inverse_rms)
}

#[cfg(test)]
mod tests;
