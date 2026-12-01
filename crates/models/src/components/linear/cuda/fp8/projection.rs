//! Checked native projection storage and launches shared by eager/prepared paths.
//! Output dtype selects allocation/store only; FP32 mathematics and kernel policy
//! are common. FP32 remains available for diagnostics and pre-round expert weighting.

use super::{
    ProjectionOutput, QuantizedActivations, ScaleAccumulation, integer, range, tensor,
};
use candle::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
use candle::{CudaStorage, DType, Result, Shape, Storage, Tensor};
use float8::F8E4M3;
use half::bf16;

/// Keeps the existing FP32 primitive as an independent reference and as the
/// routed-down result before probabilities are applied outside GEMM.
#[cfg(test)]
pub(super) fn project_with_kernels(
    input: &QuantizedActivations,
    weight: &Tensor,
    weight_scale: &Tensor,
    receipt: bool,
    accumulation: ScaleAccumulation,
    prefill_kernel: crate::Fp8PrefillKernel,
    decode_kernel: crate::Fp8DecodeKernel,
) -> Result<ProjectionOutput> {
    project_to_dtype(
        input,
        weight,
        weight_scale,
        receipt,
        accumulation,
        prefill_kernel,
        decode_kernel,
        DType::F32,
    )
}

/// One checked storage bridge serves both multi-row and M=1 native launches.
/// The caller supplies a resolved decode choice from immutable layer policy.
#[allow(clippy::too_many_arguments)]
pub(super) fn project_to_dtype(
    input: &QuantizedActivations,
    weight: &Tensor,
    weight_scale: &Tensor,
    receipt: bool,
    accumulation: ScaleAccumulation,
    prefill_kernel: crate::Fp8PrefillKernel,
    decode_kernel: crate::Fp8DecodeKernel,
    output_dtype: DType,
) -> Result<ProjectionOutput> {
    let (rows, inner) = input.values.dims2()?;
    let (columns, weight_inner) = weight.dims2()?;
    let prefill_kernel = super::require_prefill_kernel(weight, prefill_kernel, rows)?;
    #[cfg(test)]
    tau_cuda_kernels::prepare_fp8_prefill(prefill_kernel)
        .map_err(candle::Error::wrap)?;
    let device = input.values.device();
    if !matches!(output_dtype, DType::F32 | DType::BF16)
        || !device.is_cuda()
        || rows == 0
        || inner == 0
        || columns == 0
        || !inner.is_multiple_of(128)
        || inner != weight_inner
        || input.values.dtype() != DType::F8E4M3
        || weight.dtype() != DType::F8E4M3
        || input.scales.dtype() != DType::F32
        || weight_scale.dtype() != DType::F32
        || decode_kernel == crate::Fp8DecodeKernel::Auto
        || input.scales.dims() != [rows, inner / 128]
        || weight_scale.dims() != [columns.div_ceil(128), inner / 128]
        || [weight, weight_scale, &input.scales]
            .iter()
            .any(|tensor| !device.same_device(tensor.device()))
    {
        candle::bail!("invalid native FP8 projection storage/geometry/device")
    }
    let count = rows
        .checked_mul(columns)
        .ok_or_else(|| candle::Error::Msg("FP8 output size overflow".to_owned()))?;
    integer(count)?;
    integer(weight.elem_count())?;
    let (xs, xl) = input.values.storage_and_layout();
    let (ws, wl) = weight.storage_and_layout();
    let (as_, al) = input.scales.storage_and_layout();
    let (bs, bl) = weight_scale.storage_and_layout();
    if rows == 1
        && decode_kernel != crate::Fp8DecodeKernel::Baseline
        && (!wl.start_offset().is_multiple_of(16)
            || !xl.start_offset().is_multiple_of(4))
    {
        candle::bail!("FP8 M=1 weights/input require 16/4-byte aligned views")
    }
    if prefill_kernel.uses_vector_loads()
        && (!wl.start_offset().is_multiple_of(16)
            || !xl.start_offset().is_multiple_of(16))
    {
        candle::bail!("vector FP8 prefill operands require 16-byte aligned views")
    }
    let (Storage::Cuda(xs), Storage::Cuda(ws), Storage::Cuda(as_), Storage::Cuda(bs)) =
        (&*xs, &*ws, &*as_, &*bs)
    else {
        unreachable!()
    };
    let device = xs.device.clone();
    let stream = device.cuda_stream();
    let x = xs.as_cuda_slice::<F8E4M3>()?.slice(range(xl)?);
    let w = ws.as_cuda_slice::<F8E4M3>()?.slice(range(wl)?);
    let a = as_.as_cuda_slice::<f32>()?.slice(range(al)?);
    let b = bs.as_cuda_slice::<f32>()?.slice(range(bl)?);
    // SAFETY: The GEMM writes all logical outputs; receipt writes all six words.
    let mut output = match output_dtype {
        DType::F32 => CudaStorage::wrap_cuda_slice(
            unsafe { device.alloc::<f32>(count)? },
            device.clone(),
        ),
        DType::BF16 => CudaStorage::wrap_cuda_slice(
            unsafe { device.alloc::<bf16>(count)? },
            device.clone(),
        ),
        _ => unreachable!(),
    };
    let mut receipt = if receipt {
        Some(device.alloc_zeros::<u32>(6)?)
    } else {
        None
    };
    let (xp, xg) = x.device_ptr(&stream);
    let (wp, wg) = w.device_ptr(&stream);
    let (ap, ag) = a.device_ptr(&stream);
    let (bp, bg) = b.device_ptr(&stream);
    let (yp, yg) = match output_dtype {
        DType::F32 => output.as_cuda_slice_mut::<f32>()?.device_ptr_mut(&stream),
        DType::BF16 => output.as_cuda_slice_mut::<bf16>()?.device_ptr_mut(&stream),
        _ => unreachable!(),
    };
    let destination = match output_dtype {
        DType::F32 => tau_cuda_kernels::Fp8Output::F32(yp as *mut f32),
        DType::BF16 => tau_cuda_kernels::Fp8Output::Bf16(yp as *mut u16),
        _ => unreachable!(),
    };
    let pointer = receipt.as_mut().map(|r| r.device_ptr_mut(&stream));
    let receipt_ptr = pointer
        .as_ref()
        .map(|(p, _)| *p as *mut u32)
        .unwrap_or(std::ptr::null_mut());
    // SAFETY: Native dimensions/offsets/types and shared-device placement are
    // checked above. Guarded immutable views and disjoint outputs survive enqueue.
    unsafe {
        ProjectionLaunch {
            rows: integer(rows)?,
            columns: integer(columns)?,
            inner: integer(inner)?,
            accumulation,
            prefill_kernel,
            decode_kernel,
        }
        .enqueue(
            [xp, wp, ap, bp],
            destination,
            receipt_ptr,
            stream.cu_stream().cast(),
        )?;
    }
    drop((pointer, yg, bg, ag, wg, xg));
    Ok(ProjectionOutput {
        values: tensor(output, Shape::from((rows, columns))),
        receipt: receipt.map(|receipt| {
            tensor(
                CudaStorage::wrap_cuda_slice(receipt, device),
                Shape::from((6,)),
            )
        }),
    })
}

/// Resolved geometry and execution policy for one common FP8 matrix multiply:
/// row/output/input widths, block-scale accumulation order, and the selected
/// prefill/decode profiles. This descriptor owns no weights, tensor storage or CUDA
/// workspace.
///
/// Eager construction and prepared projection builders create it after checking
/// layouts/devices. enqueue selects the single-row decode path or multi-row/tail path
/// and forwards the typed FP32/BF16 destination. It changes output storage only;
/// quantization is already complete and the caller retains guarded operands, output and
/// any receipt through asynchronous submission.
pub(super) struct ProjectionLaunch {
    pub(super) rows: i32,
    pub(super) columns: i32,
    pub(super) inner: i32,
    pub(super) accumulation: ScaleAccumulation,
    pub(super) prefill_kernel: crate::Fp8PrefillKernel,
    pub(super) decode_kernel: crate::Fp8DecodeKernel,
}

impl ProjectionLaunch {
    /// Enqueues into caller-selected FP32 or BF16 storage without moving the
    /// scale/FMA boundary. The destination descriptor owns the store choice.
    ///
    /// # Safety
    /// Callers validate shapes/dtypes/devices and retain guarded X/W/scale views,
    /// a disjoint output, optional receipt and their allocations through enqueue.
    pub(super) unsafe fn enqueue(
        &self,
        p: [u64; 4],
        output: tau_cuda_kernels::Fp8Output,
        receipt: *mut u32,
        stream: *mut core::ffi::c_void,
    ) -> Result<()> {
        // SAFETY: The caller supplies the documented native storage contract.
        unsafe {
            if self.rows == 1 && self.decode_kernel != crate::Fp8DecodeKernel::Baseline
            {
                tau_cuda_kernels::launch_fp8_decode(
                    p[0] as *const _,
                    p[1] as *const _,
                    p[2] as *const f32,
                    p[3] as *const f32,
                    output,
                    self.columns,
                    self.inner,
                    self.accumulation == ScaleAccumulation::Combined,
                    self.decode_kernel,
                    receipt,
                    stream,
                )
            } else {
                tau_cuda_kernels::launch_fp8_projection(
                    p[0] as *const _,
                    p[1] as *const _,
                    p[2] as *const f32,
                    p[3] as *const f32,
                    output,
                    self.rows,
                    self.columns,
                    self.inner,
                    self.accumulation == ScaleAccumulation::Combined,
                    self.prefill_kernel,
                    receipt,
                    stream,
                )
            }
        }
        .map_err(candle::Error::wrap)
    }
}
