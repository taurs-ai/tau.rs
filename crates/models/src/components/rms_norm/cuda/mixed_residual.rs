//! A retained FP32 decoder residual and its BF16 normalization boundary.

use candle::cuda_backend::CudaDType;
use candle::cuda_backend::cudarc::driver::{
    CudaView, DevicePtr, DevicePtrMut, DeviceRepr,
};
use candle::op::BackpropOp;
use candle::{CudaDevice, CudaStorage, DType, Layout, Result, Storage, Tensor};
use half::bf16;
use tau_cuda_kernels::RmsNormVectorBytes;

/// The addition path accepts equal contiguous shapes and keeps the FP32 sum.
pub(in crate::components) fn supports_fp32_residual_add(
    input: &Tensor,
    branch: &Tensor,
) -> bool {
    supports_fp32_input(input)
        && branch.dtype() == DType::BF16
        && branch.is_contiguous()
        && input.device().same_device(branch.device())
        && input.shape() == branch.shape()
        && i32::try_from(input.elem_count()).is_ok()
}

/// The native input keeps its dtype through addition and RMS accumulation.
fn supports_fp32_input(input: &Tensor) -> bool {
    input.device().is_cuda()
        && input.dtype() == DType::F32
        && input.is_contiguous()
        && input.elem_count() != 0
        && input.elem_count().checked_mul(size_of::<f32>()).is_some()
}

/// Tests the geometry before a decoder chooses native normalization or fallback.
pub(in crate::components) fn supports_fp32_residual_norm(
    input: &Tensor,
    branch: Option<&Tensor>,
    weight: &Tensor,
    epsilon: f64,
) -> bool {
    fp32_residual_norm_geometry(input, branch, weight, epsilon).is_some()
}

/// Validates row shape, placements and launch parameters for both enqueue paths.
pub(in crate::components) fn fp32_residual_norm_geometry(
    input: &Tensor,
    branch: Option<&Tensor>,
    weight: &Tensor,
    epsilon: f64,
) -> Option<(i32, i32, f32)> {
    let width = *input.dims().last()?;
    let epsilon = epsilon as f32;
    if width == 0
        || !supports_fp32_input(input)
        || weight.dims() != [width]
        || weight.dtype() != DType::BF16
        || !weight.is_contiguous()
        || !input.device().same_device(weight.device())
        || !epsilon.is_finite()
        || epsilon <= 0.0
        || branch.is_some_and(|branch| !supports_fp32_residual_add(input, branch))
    {
        return None;
    }
    Some((
        i32::try_from(input.elem_count() / width).ok()?,
        i32::try_from(width).ok()?,
        epsilon,
    ))
}

/// Enqueues the eager mixed operation. With a branch, the first result is the
/// widened sum. Norm-only callers receive a shared handle to the input residual.
pub(in crate::components) fn fp32_residual_norm_cuda(
    input: &Tensor,
    branch: Option<&Tensor>,
    weight: &Tensor,
    epsilon: f64,
    vector: RmsNormVectorBytes,
) -> Result<(Tensor, Tensor)> {
    let Some((rows, width, epsilon)) =
        fp32_residual_norm_geometry(input, branch, weight, epsilon)
    else {
        candle::bail!("unsupported FP32 residual RMSNorm contract")
    };
    let device = input.device().as_cuda_device()?;
    let stream = device.cuda_stream();
    let count = input.elem_count();
    let (input_storage, input_layout) = input.storage_and_layout();
    let (weight_storage, weight_layout) = weight.storage_and_layout();
    let branch_storage = branch.map(Tensor::storage_and_layout);
    let input_view = cuda_view::<f32>(&input_storage, input_layout, device)?;
    let weight_view = cuda_view::<bf16>(&weight_storage, weight_layout, device)?;
    let branch_view = branch_storage
        .as_ref()
        .map(|(storage, layout)| cuda_view::<bf16>(storage, layout, device))
        .transpose()?;

    // SAFETY: The launch writes every element of each allocated output before use.
    let mut norm = unsafe { device.alloc::<bf16>(count)? };
    let mut residual = if branch.is_some() {
        // SAFETY: The fused branch writes all rows of this separate allocation.
        Some(unsafe { device.alloc::<f32>(count)? })
    } else {
        None
    };
    let (input_ptr, input_guard) = input_view.device_ptr(&stream);
    let (weight_ptr, weight_guard) = weight_view.device_ptr(&stream);
    let branch_ptr = branch_view.as_ref().map(|view| view.device_ptr(&stream));
    let residual_ptr = residual
        .as_mut()
        .map(|buffer| buffer.device_ptr_mut(&stream));
    let (norm_ptr, norm_guard) = norm.device_ptr_mut(&stream);
    // SAFETY: Checked contiguous typed views use one CUDA stream. The outputs
    // are disjoint new allocations. Each live pointer is guarded through enqueue.
    unsafe {
        tau_cuda_kernels::launch_fp32_residual_rms_norm(
            input_ptr as *const _,
            branch_ptr.as_ref().map_or(0, |(pointer, _)| *pointer) as *const _,
            weight_ptr as *const _,
            residual_ptr.as_ref().map_or(0, |(pointer, _)| *pointer) as *mut _,
            norm_ptr as *mut _,
            rows,
            width,
            epsilon,
            stream.cu_stream().cast(),
            vector,
        )
    }
    .map_err(candle::Error::wrap)?;
    drop((
        norm_guard,
        residual_ptr,
        branch_ptr,
        weight_guard,
        input_guard,
    ));

    let shape = input.shape();
    let norm = output_tensor(CudaStorage::wrap_cuda_slice(norm, device.clone()), shape);
    let residual = match residual {
        Some(residual) => output_tensor(
            CudaStorage::wrap_cuda_slice(residual, device.clone()),
            shape,
        ),
        None => input.clone(),
    };
    Ok((residual, norm))
}

/// Adds a BF16 feed-forward result to FP32 during eager decoder execution.
pub(in crate::components) fn fp32_residual_add_cuda(
    input: &Tensor,
    branch: &Tensor,
) -> Result<Tensor> {
    if !supports_fp32_residual_add(input, branch) {
        candle::bail!("unsupported FP32 residual addition contract")
    }
    let count = i32::try_from(input.elem_count()).map_err(candle::Error::wrap)?;
    let device = input.device().as_cuda_device()?;
    let stream = device.cuda_stream();
    let (input_storage, input_layout) = input.storage_and_layout();
    let (branch_storage, branch_layout) = branch.storage_and_layout();
    let input_view = cuda_view::<f32>(&input_storage, input_layout, device)?;
    let branch_view = cuda_view::<bf16>(&branch_storage, branch_layout, device)?;
    // SAFETY: Every element is initialized by the launch before it is returned.
    let mut output = unsafe { device.alloc::<f32>(input.elem_count())? };
    let (input_ptr, input_guard) = input_view.device_ptr(&stream);
    let (branch_ptr, branch_guard) = branch_view.device_ptr(&stream);
    let (output_ptr, output_guard) = output.device_ptr_mut(&stream);
    // SAFETY: Validated input views and the disjoint output remain guarded through enqueue.
    unsafe {
        tau_cuda_kernels::launch_fp32_residual_add(
            input_ptr as *const _,
            branch_ptr as *const _,
            output_ptr as *mut _,
            count,
            stream.cu_stream().cast(),
        )
    }
    .map_err(candle::Error::wrap)?;
    drop((output_guard, branch_guard, input_guard));
    Ok(output_tensor(
        CudaStorage::wrap_cuda_slice(output, device.clone()),
        input.shape(),
    ))
}

/// Binds a typed contiguous view to the same stream before obtaining its pointer.
fn cuda_view<'a, T: CudaDType + DeviceRepr>(
    storage: &'a Storage,
    layout: &Layout,
    device: &CudaDevice,
) -> Result<CudaView<'a, T>> {
    let Storage::Cuda(storage) = storage else {
        candle::bail!("FP32 residual operations require CUDA tensors")
    };
    if storage.device.id() != device.id() {
        candle::bail!("FP32 residual operands require the same CUDA context")
    }
    let Some((start, end)) = layout.contiguous_offsets() else {
        candle::bail!("FP32 residual operands require contiguous views")
    };
    Ok(storage.as_cuda_slice::<T>()?.slice(start..end))
}

/// Wraps one freshly written inference output while preserving its dtype.
fn output_tensor(storage: CudaStorage, shape: &candle::Shape) -> Tensor {
    Tensor::from_storage(
        Storage::Cuda(storage),
        shape.clone(),
        BackpropOp::none(),
        false,
    )
}
