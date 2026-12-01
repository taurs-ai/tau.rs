//! Normalization and residual launches into the prepared program's retained slots.

use super::{
    fp32_residual_norm_geometry, supports_centered_rms_norm,
    supports_fp32_residual_add, supports_fused_residual_rms_norm,
};
use crate::components::cuda::program::{
    NativeOpKind, PreparedProgram, error, validate_disjoint_prefill_views,
};
use candle::{DType, Result, Storage, Tensor};
use core::ffi::c_void;
use half::bf16;
use tau_cuda_kernels::{LaunchError, RmsNormDType, RmsNormVectorBytes};

impl PreparedProgram {
    /// Prepares centered RMSNorm, retaining its scale and epsilon. Each row is
    /// normalized in FP32, scaled by `1 + weight`, and stored as BF16.
    pub fn norm(
        &mut self,
        input: &Tensor,
        weight: &Tensor,
        epsilon: f64,
    ) -> Result<Tensor> {
        let width = weight.elem_count();
        if width == 0
            || !input.elem_count().is_multiple_of(width)
            || weight.dtype() != DType::BF16
            || !epsilon.is_finite()
            || epsilon <= 0.0
            || epsilon > f32::MAX as f64
        {
            candle::bail!("unsupported prepared norm contract")
        }
        let output = self.buffer(input.shape().clone())?;
        self.operation(
            output,
            &[input, weight],
            NativeOpKind::Norm {
                rows: i32::try_from(input.elem_count() / width).map_err(error)?,
                width: i32::try_from(width).map_err(error)?,
                epsilon: epsilon as f32,
            },
        )
    }

    /// Binds the packed Q/gate projection's Q view before prefill graph capture.
    /// Returns no operation when the existing contiguous norm can handle the
    /// query or the view falls outside this D256 contract.
    pub(crate) fn strided_prefill_q_norm(
        &mut self,
        query: &Tensor,
        weight: &Tensor,
        epsilon: f64,
    ) -> Result<Option<Tensor>> {
        let [1, tokens, heads, 256] = query.dims() else {
            return Ok(None);
        };
        let Some(rows) = tokens.checked_mul(*heads) else {
            return Ok(None);
        };
        let Some(query_extent) = rows
            .checked_sub(1)
            .and_then(|last| last.checked_mul(512))
            .and_then(|last| last.checked_add(256))
        else {
            return Ok(None);
        };
        let Ok(rows) = i32::try_from(rows) else {
            return Ok(None);
        };
        let native_epsilon = epsilon as f32;
        if query.dtype() != DType::BF16
            || heads.checked_mul(512) != Some(query.stride()[1])
            || query.stride()[2..] != [512, 1]
            || weight.dims() != [256]
            || !weight.is_contiguous()
            || !native_epsilon.is_finite()
            || native_epsilon <= 0.
            // Singleton dimensions can make a packed query logically contiguous.
            || supports_centered_rms_norm(query, weight, epsilon)
        {
            return Ok(None);
        }
        let weight_dtype = match weight.dtype() {
            DType::F32 => tau_cuda_kernels::RmsNormDType::F32,
            DType::BF16 => tau_cuda_kernels::RmsNormDType::BF16,
            _ => return Ok(None),
        };
        // The kernel steps over the gate half of each row. Check backing
        // storage against the resulting address span, including view offsets.
        for (input, extent) in [(query, query_extent), (weight, 256)] {
            if !input.device().same_device(self.device()) {
                candle::bail!("prepared query RMSNorm device mismatch")
            }
            let (storage, layout) = input.storage_and_layout();
            let Storage::Cuda(storage) = &*storage else {
                candle::bail!("prepared query RMSNorm requires CUDA storage")
            };
            let len = if input.dtype() == DType::BF16 {
                storage.as_cuda_slice::<bf16>()?.len()
            } else {
                storage.as_cuda_slice::<f32>()?.len()
            };
            if layout
                .start_offset()
                .checked_add(extent)
                .is_none_or(|end| end > len)
            {
                candle::bail!("prepared query RMSNorm view exceeds storage")
            }
        }
        let output = self.buffer(query.shape().clone())?;
        self.enqueue_into(
            output,
            &[query, weight],
            Box::new(move |p, out, device| {
                // SAFETY: Preparation validates the retained views and their
                // storage spans. The output has its own packed BF16 slot.
                unsafe {
                    tau_cuda_kernels::launch_strided_prefill_q_rms_norm(
                        p[0] as *const _,
                        p[1] as *const _,
                        out as *mut _,
                        rows,
                        native_epsilon,
                        weight_dtype,
                        device.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(candle::Error::wrap)
            }),
        )
        .map(Some)
    }

    /// Preserves eager residual-add rounding and its fused norm reduction tree.
    /// Both disjoint outputs are retained until their consumers finish.
    pub fn residual_norm(
        &mut self,
        input: &Tensor,
        branch: &Tensor,
        weight: &Tensor,
        epsilon: f64,
        vector: tau_cuda_kernels::RmsNormVectorBytes,
    ) -> Result<(Tensor, Tensor)> {
        if !supports_fused_residual_rms_norm(input, branch, weight, epsilon) {
            candle::bail!("unsupported prepared residual/norm storage")
        }
        let width = weight.elem_count();
        let rows = input.elem_count() / width;
        let residual = self.buffer(input.shape().clone())?;
        let output = self.buffer(input.shape().clone())?;
        let output = self.enqueue_into(
            output,
            &[input, branch, weight, &residual],
            Box::new(move |p, out, d| {
                // SAFETY: Component selection validates equal BF16 rows/gains;
                // the fourth retained input is private mutable residual scratch.
                unsafe {
                    tau_cuda_kernels::launch_fused_residual_rms_norm(
                        p[0] as *const _,
                        p[1] as *const _,
                        p[2] as *const _,
                        p[3] as *mut _,
                        out as *mut _,
                        rows as i32,
                        width as i32,
                        epsilon as f32,
                        tau_cuda_kernels::RmsNormDType::BF16,
                        d.cuda_stream().cu_stream().cast(),
                        vector,
                    )
                }
                .map_err(candle::Error::wrap)
            }),
        )?;
        Ok((residual, output))
    }

    /// Keeps the decoder's residual in FP32 and supplies BF16 normalized
    /// activations to the next operator. With no branch, only normalization is
    /// recorded and the existing residual slot remains authoritative.
    pub fn fp32_residual_norm(
        &mut self,
        input: &Tensor,
        branch: Option<&Tensor>,
        weight: &Tensor,
        epsilon: f64,
        vector: RmsNormVectorBytes,
    ) -> Result<(Tensor, Tensor)> {
        let Some((rows, width, epsilon)) =
            fp32_residual_norm_geometry(input, branch, weight, epsilon)
        else {
            candle::bail!("unsupported prepared FP32 residual RMSNorm contract")
        };
        let mut operands = vec![input, weight];
        let residual = if let Some(branch) = branch {
            let residual = self.buffer_dtype(input.shape().clone(), DType::F32)?;
            operands.push(branch);
            residual
        } else {
            input.clone()
        };
        if branch.is_some() {
            operands.push(&residual);
        }
        let norm = self.buffer(input.shape().clone())?;
        let norm = self.enqueue_into(
            norm,
            &operands,
            Box::new(move |p, output, device| {
                let (branch, residual) = match p {
                    [_, _, branch, residual] => (*branch, *residual),
                    _ => (0, 0),
                };
                // SAFETY: Builder validates contiguous tensors on the program
                // device. Both outputs are distinct private slots retained by
                // the serialized program through capture, replay and consumers.
                unsafe {
                    tau_cuda_kernels::launch_fp32_residual_rms_norm(
                        p[0] as *const _,
                        branch as *const _,
                        p[1] as *const _,
                        residual as *mut _,
                        output as *mut _,
                        rows,
                        width,
                        epsilon,
                        device.cuda_stream().cu_stream().cast(),
                        vector,
                    )
                }
                .map_err(candle::Error::wrap)
            }),
        )?;
        Ok((residual, norm))
    }

    /// Retains a widened feed-forward sum when the following norm belongs to
    /// another operation or graph. A separate slot keeps both inputs immutable.
    pub fn fp32_residual_add(
        &mut self,
        input: &Tensor,
        branch: &Tensor,
    ) -> Result<Tensor> {
        if !supports_fp32_residual_add(input, branch) {
            candle::bail!("unsupported prepared FP32 residual addition contract")
        }
        let output = self.buffer_dtype(input.shape().clone(), DType::F32)?;
        self.record_fp32_residual_add(input, branch, output)
    }

    /// Writes the final sum into the residual slot shared by the next layer.
    /// The two operands remain live and disjoint from this slot.
    pub(crate) fn fp32_residual_add_into(
        &mut self,
        input: &Tensor,
        branch: &Tensor,
        output: &Tensor,
    ) -> Result<Tensor> {
        if !supports_fp32_residual_add(input, branch)
            || output.dtype() != DType::F32
            || output.shape() != input.shape()
            || !output.is_contiguous()
        {
            candle::bail!("unsupported prepared FP32 residual addition contract")
        }
        validate_disjoint_prefill_views(output, &[input, branch])?;
        self.record_fp32_residual_add(input, branch, output.clone())
    }

    /// Appends the same FP32 addition for fresh and retained output storage.
    fn record_fp32_residual_add(
        &mut self,
        input: &Tensor,
        branch: &Tensor,
        output: Tensor,
    ) -> Result<Tensor> {
        let count = i32::try_from(input.elem_count()).map_err(candle::Error::wrap)?;
        self.enqueue_into(
            output,
            &[input, branch],
            Box::new(move |p, output, device| {
                // SAFETY: The typed input views and disjoint destination are
                // retained on one stream, and each has exactly count elements.
                unsafe {
                    tau_cuda_kernels::launch_fp32_residual_add(
                        p[0] as *const _,
                        p[1] as *const _,
                        output as *mut _,
                        count,
                        device.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(candle::Error::wrap)
            }),
        )
    }
}

/// Normalizes retained BF16 rows with the prepared program's vector policy.
///
/// # Safety
/// The caller holds contiguous guarded BF16 views, including a
/// disjoint output. Their extents cover `rows` rows of `width` elements.
pub(in crate::components) unsafe fn enqueue_centered_rms_norm(
    input: *const c_void,
    weight: *const c_void,
    output: *mut c_void,
    rows: i32,
    width: i32,
    epsilon: f32,
    stream: *mut c_void,
) -> std::result::Result<(), LaunchError> {
    // SAFETY: The prepared executor validates and retains these views.
    unsafe {
        tau_cuda_kernels::launch_centered_rms_norm_configured(
            input,
            weight,
            output,
            rows,
            width,
            epsilon,
            RmsNormDType::BF16,
            stream,
            RmsNormVectorBytes::Auto,
        )
    }
}
