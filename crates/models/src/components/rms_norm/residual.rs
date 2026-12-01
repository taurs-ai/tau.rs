//! Norm and residual composition for BF16 and FP32 residual storage.

use super::{CenteredRmsNorm, centered_rms_norm_reference, cuda};
use crate::components::PreparedProgram;
use candle::{DType, Module, Result as CandleResult, Tensor};

impl CenteredRmsNorm {
    /// Preserves eager fused residual/norm dispatch for prepared chunk rows.
    pub(crate) fn prepare_prefill_residual(
        &self,
        program: &mut PreparedProgram,
        input: &Tensor,
        branch: &Tensor,
    ) -> CandleResult<(Tensor, Tensor)> {
        if self.optimize_kernel
            && cuda::supports_fused_residual_rms_norm(
                input,
                branch,
                &self.weight,
                self.eps,
            )
        {
            program.residual_norm(
                input,
                branch,
                &self.weight,
                self.eps,
                self.preferred_vector_bytes,
            )
        } else {
            if self.optimize_kernel && input.device().is_cuda() {
                candle::bail!(
                    "optimized CUDA prefill residual RMSNorm requires supported operands; select --optimize-kernel false for reference math"
                );
            }
            let sum = program.add(input, branch)?;
            let norm = self.prepare_prefill(program, &sum)?;
            Ok((sum, norm))
        }
    }

    /// Returns the rounded residual sum and its normalized value without changing
    /// either input. The decoder still needs the sum after the feed-forward block.
    pub(crate) fn add_residual_and_normalize(
        &self,
        residual: &Tensor,
        branch: &Tensor,
    ) -> CandleResult<(Tensor, Tensor)> {
        if self.optimize_kernel
            && cuda::supports_fused_residual_rms_norm(
                residual,
                branch,
                &self.weight,
                self.eps,
            )
        {
            return cuda::fused_residual_rms_norm_cuda(
                residual,
                branch,
                &self.weight,
                self.eps,
                self.preferred_vector_bytes,
            );
        }
        if self.optimize_kernel && residual.device().is_cuda() {
            candle::bail!(
                "optimized CUDA residual RMSNorm requires supported operands; select --optimize-kernel false for reference math"
            );
        }
        self.add_residual_and_normalize_unfused(residual, branch)
    }

    /// Retains the pre-fusion two-operation path for fallback and A/B checks.
    /// With optimized kernels enabled this still uses the current native norm;
    /// with them disabled both operations use Candle.
    pub(crate) fn add_residual_and_normalize_unfused(
        &self,
        residual: &Tensor,
        branch: &Tensor,
    ) -> CandleResult<(Tensor, Tensor)> {
        let sum = (residual + branch)?;
        let normalized = self.forward(&sum)?;
        Ok((sum, normalized))
    }

    /// Returns the activation dtype exposed to the decoder branch. The model
    /// widens only native BF16 residuals, while its learned gains stay BF16.
    pub(crate) fn residual_normalized_dtype(&self, residual: &Tensor) -> DType {
        if residual.dtype() == DType::F32 && self.weight.dtype() == DType::BF16 {
            DType::BF16
        } else {
            residual.dtype()
        }
    }

    /// Borrows a one-token BF16 view for graph eligibility checks. Only the
    /// shape, dtype and device are used before a real normalized tensor exists.
    pub(crate) fn decode_activation_probe(&self, residual: &Tensor) -> Option<Tensor> {
        (residual.is_contiguous()
            && self.weight.is_contiguous()
            && residual.dims() == [1, 1, self.weight.elem_count()]
            && residual.device().same_device(self.weight.device()))
        .then(|| self.weight.reshape(residual.shape()).ok())
        .flatten()
    }

    /// Applies input or terminal RMSNorm to an FP32 carried residual and
    /// rounds its output once for the BF16 projection that consumes it.
    pub(crate) fn normalize_fp32_residual(
        &self,
        residual: &Tensor,
    ) -> CandleResult<Tensor> {
        self.fp32_residual_norm(residual, None)
            .map(|(_, norm)| norm)
    }

    /// Adds the token mixer branch in FP32, then normalizes the retained sum.
    /// Both outputs are used by the decoder. The feed-forward consumes the
    /// BF16 activation while its branch is added back to the FP32 sum.
    pub(crate) fn add_fp32_residual_and_normalize(
        &self,
        residual: &Tensor,
        branch: &Tensor,
    ) -> CandleResult<(Tensor, Tensor)> {
        self.fp32_residual_norm(residual, Some(branch))
    }

    fn fp32_residual_norm(
        &self,
        residual: &Tensor,
        branch: Option<&Tensor>,
    ) -> CandleResult<(Tensor, Tensor)> {
        self.validate_fp32_residual_norm(residual, branch)?;
        if self.optimize_kernel
            && cuda::supports_fp32_residual_norm(
                residual,
                branch,
                &self.weight,
                self.eps,
            )
        {
            return cuda::fp32_residual_norm_cuda(
                residual,
                branch,
                &self.weight,
                self.eps,
                self.preferred_vector_bytes,
            );
        }
        if self.optimize_kernel && residual.device().is_cuda() {
            candle::bail!(
                "optimized CUDA FP32 residual RMSNorm requires supported operands; select --optimize-kernel false for reference math"
            );
        }
        let sum = match branch {
            Some(branch) => self.add_fp32_residual(residual, branch)?,
            None => residual.clone(),
        };
        let normalized = centered_rms_norm_reference(&sum, &self.weight, self.eps)?
            .to_dtype(DType::BF16)?;
        Ok((sum, normalized))
    }

    /// Adds the BF16 feed-forward output to the FP32 residual for the next
    /// layer. Fallback uses the same FP32 arithmetic on supported layouts.
    pub(crate) fn add_fp32_residual(
        &self,
        residual: &Tensor,
        branch: &Tensor,
    ) -> CandleResult<Tensor> {
        check_mixed_residual_add(residual, branch)?;
        if self.optimize_kernel && cuda::supports_fp32_residual_add(residual, branch) {
            return cuda::fp32_residual_add_cuda(residual, branch);
        }
        if self.optimize_kernel && residual.device().is_cuda() {
            candle::bail!(
                "optimized CUDA FP32 residual add requires supported operands; select --optimize-kernel false for reference math"
            );
        }
        residual + &branch.to_dtype(DType::F32)?
    }

    /// Registers FP32 residual addition and normalization in the existing
    /// prepared program. Both live slots retain their explicit dtypes.
    pub(crate) fn prepare_fp32_residual_norm(
        &self,
        program: &mut PreparedProgram,
        residual: &Tensor,
        branch: Option<&Tensor>,
    ) -> CandleResult<(Tensor, Tensor)> {
        self.validate_fp32_residual_norm(residual, branch)?;
        if self.optimize_kernel
            && cuda::supports_fp32_residual_norm(
                residual,
                branch,
                &self.weight,
                self.eps,
            )
        {
            return program.fp32_residual_norm(
                residual,
                branch,
                &self.weight,
                self.eps,
                self.preferred_vector_bytes,
            );
        }
        if self.optimize_kernel && residual.device().is_cuda() {
            candle::bail!(
                "optimized CUDA prepared FP32 residual RMSNorm requires supported operands; select --optimize-kernel false for reference math"
            );
        }
        let sum = match branch {
            Some(branch) => {
                self.prepare_fp32_residual_add(program, residual, branch)?
            }
            None => residual.clone(),
        };
        let normalized = self.prepare_prefill(program, &sum)?;
        Ok((sum, program.cast(&normalized, DType::BF16)?))
    }

    /// Records the feed-forward residual update without changing its storage.
    pub(crate) fn prepare_fp32_residual_add(
        &self,
        program: &mut PreparedProgram,
        residual: &Tensor,
        branch: &Tensor,
    ) -> CandleResult<Tensor> {
        check_mixed_residual_add(residual, branch)?;
        if self.optimize_kernel && cuda::supports_fp32_residual_add(residual, branch) {
            return program.fp32_residual_add(residual, branch);
        }
        if self.optimize_kernel && residual.device().is_cuda() {
            candle::bail!(
                "optimized CUDA prepared FP32 residual add requires supported operands; select --optimize-kernel false for reference math"
            );
        }
        let branch = program.cast(branch, DType::F32)?;
        program.binary("badd", residual, &branch)
    }

    /// Keeps eager and prepared fallback validation consistent with the native
    /// mixed-dtype operator, including widths and shape/device compatibility.
    fn validate_fp32_residual_norm(
        &self,
        residual: &Tensor,
        branch: Option<&Tensor>,
    ) -> CandleResult<()> {
        if residual.dtype() != DType::F32
            || self.weight.dtype() != DType::BF16
            || self.weight.rank() != 1
            || residual.elem_count() == 0
            || residual.dims().last() != Some(&self.weight.elem_count())
            || !residual.device().same_device(self.weight.device())
            || !self.eps.is_finite()
            || !(0.0..=f32::MAX as f64).contains(&self.eps)
            || (self.eps as f32) <= 0.0
        {
            candle::bail!("invalid FP32 residual norm or BF16 scale");
        }
        if let Some(branch) = branch {
            check_mixed_residual_add(residual, branch)?;
        }
        Ok(())
    }
}

/// Both fallback additions use the same unbroadcasted mixed residual contract.
fn check_mixed_residual_add(residual: &Tensor, branch: &Tensor) -> CandleResult<()> {
    if residual.dtype() != DType::F32
        || branch.dtype() != DType::BF16
        || residual.shape() != branch.shape()
        || !residual.device().same_device(branch.device())
    {
        candle::bail!(
            "mixed residual add requires matching FP32 residual and BF16 branch"
        );
    }
    Ok(())
}
