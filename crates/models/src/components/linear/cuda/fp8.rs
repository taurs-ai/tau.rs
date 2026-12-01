//! Native W8A8 projections with per-token 128-channel dynamic activation scales.
//!
//! Dense, attention, GDN and individual expert projections share these bridges.
//! Only activations are quantized at execution; resident E4M3 weights and FP32
//! block scales are never expanded. Common projections store BF16 directly;
//! FP32 output remains available for expert weighting before the storage round.

mod prepared;
mod projection;
#[cfg(test)]
use projection::project_with_kernels;
use projection::{ProjectionLaunch, project_to_dtype};
#[cfg(test)]
mod tests;
pub(in crate::components) use prepared::prepare;
pub(in crate::components) use prepared::prepare_prefill_silu;
pub(in crate::components) use prepared::{prepare_prefill, prepare_prefill_gdn};

use candle::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
use candle::op::BackpropOp;
use candle::{CudaStorage, DType, Layout, Result, Shape, Storage, Tensor};
use float8::F8E4M3;
use half::bf16;
use std::ops::Range;

/// FP32 block-scale application order selected once by the projection owner.
/// Dense/shared and routed kernels have distinct rounding boundaries despite
/// consuming the same E4M3 data and scale grids.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScaleAccumulation {
    /// Round dot * activation_scale, then FMA with weight_scale and the accumulator.
    #[default]
    Separate,
    /// Round activation_scale * weight_scale, then FMA with dot and the accumulator.
    Combined,
}

/// Construction-time selection for a common FP8 projection. It retains the requested
/// decode policy for packing/diagnostics and the effective native profile selected for
/// this GPU and N/K geometry.
///
/// new queries/resolves automatic policy while the Linear is built; joined projections
/// resolve again for their combined dimensions. Forward and prepared builders use the
/// effective value without repeating device queries per token. Output dtype and mutable
/// workspace are selected separately.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DecodePlan {
    pub requested: crate::Fp8DecodeKernel,
    pub effective: crate::Fp8DecodeKernel,
}

impl DecodePlan {
    /// Resolve automatic hardware/geometry policy while constructing a layer.
    /// Explicit controls skip automatic selection and remain visible to tests.
    pub fn new(weight: &Tensor, requested: crate::Fp8DecodeKernel) -> Result<Self> {
        let effective = if requested == crate::Fp8DecodeKernel::Auto {
            let capability = projection_capability(weight)?;
            requested.resolve(capability, weight.dim(0)?, weight.dim(1)?)
        } else {
            requested
        };
        Ok(Self {
            requested,
            effective,
        })
    }
}

/// Immutable prefill selection for one native FP8 projection. It retains the
/// request, fixed N/K, GPU capability and weight alignment so changing token-row
/// counts needs only a pure lookup. No tensor or mutable workspace is stored.
///
/// new caches this construction-time information. effective chooses a measured
/// row-size preset when eager execution or a prepared builder binds its input;
/// packing/splitting constructs a new plan for the new geometry while preserving
/// requested policy. Captured replay uses that resolved profile directly.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PrefillPlan {
    pub requested: crate::Fp8PrefillKernel,
    hardware: tau_cuda_kernels::Fp8PrefillHardware,
    columns: usize,
    inner: usize,
    aligned: bool,
}

impl PrefillPlan {
    /// Selects producer fusion only for the qualified local MLP geometries.
    /// Prepared MLP builders call this before recording; explicit GEMM profiles
    /// retain the separate producer as an exact control. Other devices stay separate.
    pub fn prefers_silu_quantization(&self) -> bool {
        self.requested == crate::Fp8PrefillKernel::Auto
            && self.hardware.capability == (12, 0)
            && self.hardware.multiprocessors == 36
            && matches!((self.columns, self.inner), (2560, 9216) | (2048, 512))
    }

    /// Retains hardware and geometry once while a Linear is built.
    pub fn new(weight: &Tensor, requested: crate::Fp8PrefillKernel) -> Result<Self> {
        let plan = Self {
            requested,
            hardware: prefill_hardware(weight)?,
            columns: weight.dim(0)?,
            inner: weight.dim(1)?,
            aligned: weight.layout().start_offset().is_multiple_of(16),
        };
        let mut configured = Vec::new();
        for rows in crate::Fp8PrefillKernel::preparation_rows() {
            let kernel = requested
                .resolve_hardware(plan.hardware, plan.columns, plan.inner, rows)
                .map_err(candle::Error::Msg)?;
            if !configured.contains(&kernel) {
                tau_cuda_kernels::prepare_fp8_prefill(kernel)
                    .map_err(candle::Error::wrap)?;
                configured.push(kernel);
            }
        }
        Ok(plan)
    }

    /// Requires the selected native FP8 profile for the actual operand shape.
    pub fn effective(&self, rows: usize) -> Result<crate::Fp8PrefillKernel> {
        use crate::Fp8PrefillKernel::{Auto, Baseline, Tiled32x64};
        if rows == 1 {
            // An unused prefill slot accompanies the explicit one-row decoder.
            return Ok(Baseline);
        }
        let kernel = self
            .requested
            .resolve_hardware(self.hardware, self.columns, self.inner, rows)
            .map_err(candle::Error::Msg)?;
        if (self.requested == Auto
            && (kernel == Tiled32x64 || (rows < 16 && kernel == Baseline)))
            || (self.requested != Auto && self.requested != kernel)
        {
            candle::bail!(
                "FP8 prefill {} has no profile for SM{}.{} and {rows}x{}x{}; select a compatible --fp8-prefill-kernel such as baseline",
                self.requested,
                self.hardware.capability.0,
                self.hardware.capability.1,
                self.columns,
                self.inner
            );
        }
        if kernel.uses_vector_loads() && !self.aligned {
            candle::bail!(
                "selected FP8 prefill profile requires 16-byte-aligned weights"
            );
        }
        Ok(kernel)
    }

    /// Complete, aligned prepared views can bind the calibrated maps once.
    fn prepared_tma(&self, rows: usize) -> Option<tau_cuda_kernels::Fp8TmaProfile> {
        self.requested
            .prepared_tma(self.hardware, rows, self.columns, self.inner)
    }

    fn validate_tma(&self, profile: tau_cuda_kernels::Fp8TmaProfile) -> Result<()> {
        if !self.aligned
            || profile.shared_bytes() > self.hardware.shared_bytes_per_block
        {
            candle::bail!(
                "selected FP8 TMA profile requires aligned weights and {} bytes of shared memory; select an explicit non-TMA prefill profile",
                profile.shared_bytes()
            );
        }
        Ok(())
    }

    /// Looks up the prepared output schedule using the caller's known role.
    /// Quantization and the descriptor borrow retain the existing FP8 slots.
    fn prepared_output_tma(
        &self,
        rows: usize,
        role: tau_cuda_kernels::Fp8TmaOutputRole,
    ) -> Option<tau_cuda_kernels::Fp8TmaProfile> {
        self.requested.prepared_output_tma(
            self.hardware,
            rows,
            self.columns,
            self.inner,
            role,
        )
    }
}

/// Reads immutable device capability during projection construction only. Both
/// prefill and decode policy owners retain their resolved/cached information.
fn projection_capability(weight: &Tensor) -> Result<(i32, i32)> {
    use candle::cuda_backend::cudarc::driver::sys::CUdevice_attribute::{
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR as MAJOR,
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR as MINOR,
    };
    let stream = weight.device().as_cuda_device()?.cuda_stream();
    let context = stream.context();
    Ok((
        context.attribute(MAJOR).map_err(candle::Error::wrap)?,
        context.attribute(MINOR).map_err(candle::Error::wrap)?,
    ))
}

/// Captures architecture and resource limits only while a projection is built.
/// Selection and replay use the retained values without device observations.
fn prefill_hardware(weight: &Tensor) -> Result<tau_cuda_kernels::Fp8PrefillHardware> {
    use candle::cuda_backend::cudarc::driver::sys::CUdevice_attribute::{
        CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN as SHARED,
        CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT as SMS,
    };
    let capability = projection_capability(weight)?;
    let stream = weight.device().as_cuda_device()?.cuda_stream();
    let context = stream.context();
    Ok(tau_cuda_kernels::Fp8PrefillHardware {
        capability,
        multiprocessors: context.attribute(SMS).map_err(candle::Error::wrap)? as usize,
        shared_bytes_per_block: context
            .attribute(SHARED)
            .map_err(candle::Error::wrap)? as usize,
    })
}

/// One eager projection input after BF16-to-E4M3 quantization. values owns encoded
/// token rows and scales owns their row-major FP32 per-128-channel dequantization
/// factors; immutable model weights are separate.
///
/// quantize constructs these tensors for the current input, and the checked projection
/// bridge retains their views through GEMM enqueue. Primitive tests also construct
/// offset views to replay captured quantized operands. Prepared execution reserves the
/// equivalent mutable buffers through its retained program bank.
pub(super) struct QuantizedActivations {
    pub values: Tensor,
    pub scales: Tensor,
}

/// Result of one checked native FP8 projection, with an optional device-written
/// execution receipt. values owns the caller-selected FP32 or BF16 storage. receipt
/// identifies actual dimensions, scale order, kernel profile and output-store format.
///
/// Eager Linear execution consumes values, while validation controls can read the
/// receipt to prove the intended native path ran. Production disables receipt
/// allocation/readback; the tensor retains output ownership after temporary inputs are
/// released.
pub(super) struct ProjectionOutput {
    pub values: Tensor,
    pub receipt: Option<Tensor>,
}

/// Wraps freshly written device storage as an inference tensor. Stream guards
/// retain allocations through enqueue; this inference boundary has no backward.
fn tensor(storage: CudaStorage, shape: Shape) -> Tensor {
    Tensor::from_storage(Storage::Cuda(storage), shape, BackpropOp::none(), false)
}

/// Checks element arithmetic before passing signed dimensions to native launchers.
fn integer(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(candle::Error::wrap)
}

/// Preserves nonzero contiguous view offsets, including expert-bank slices.
fn range(layout: &Layout) -> Result<Range<usize>> {
    let (start, end) = layout.contiguous_offsets().ok_or_else(|| {
        candle::Error::Msg("FP8 projection requires contiguous views".to_owned())
    })?;
    Ok(start..end)
}

/// Quantizes BF16 token rows using FP32 max/scale arithmetic and E4M3 RNE.
/// Supported activation widths contain complete 128-channel groups. Width tails
/// are rejected explicitly rather than assigned a different reference policy.
pub(super) fn quantize(input: &Tensor) -> Result<QuantizedActivations> {
    let (rows, inner) = input.dims2()?;
    if !input.device().is_cuda()
        || input.dtype() != DType::BF16
        || rows == 0
        || inner == 0
        || !inner.is_multiple_of(128)
    {
        candle::bail!("FP8 activations require nonempty CUDA/BF16 rows, K % 128 = 0")
    }
    let count = rows
        .checked_mul(inner)
        .ok_or_else(|| candle::Error::Msg("FP8 activation size overflow".to_owned()))?;
    integer(count)?;
    let (storage, layout) = input.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        unreachable!()
    };
    let device = storage.device.clone();
    let stream = device.cuda_stream();
    let values = storage.as_cuda_slice::<bf16>()?.slice(range(layout)?);
    // SAFETY: The quantization kernel writes every element of both outputs.
    let mut quantized = unsafe { device.alloc::<F8E4M3>(count)? };
    let mut scales = unsafe { device.alloc::<f32>(count / 128)? };
    let (input_ptr, input_guard) = values.device_ptr(&stream);
    let (output_ptr, output_guard) = quantized.device_ptr_mut(&stream);
    let (scale_ptr, scale_guard) = scales.device_ptr_mut(&stream);
    // SAFETY: Contiguous checked views cover each complete group; all owners and
    // guards remain live through enqueue on their allocation's device stream.
    unsafe {
        tau_cuda_kernels::launch_fp8_quantize(
            input_ptr as *const _,
            output_ptr as *mut _,
            scale_ptr as *mut f32,
            integer(rows)?,
            integer(inner)?,
            stream.cu_stream().cast(),
        )
        .map_err(candle::Error::wrap)?;
    }
    drop((scale_guard, output_guard, input_guard));
    Ok(QuantizedActivations {
        values: tensor(
            CudaStorage::wrap_cuda_slice(quantized, device.clone()),
            Shape::from((rows, inner)),
        ),
        scales: tensor(
            CudaStorage::wrap_cuda_slice(scales, device),
            Shape::from((rows, inner / 128)),
        ),
    })
}

/// Projects already quantized rows with native E4M3 tensor-core MMA and bounded
/// activation scratch. This same entry point supports tests replaying captured
/// quantized operands; validation receipts are written by the actual MMA kernel.
#[cfg(test)]
pub(super) fn project(
    input: &QuantizedActivations,
    weight: &Tensor,
    weight_scale: &Tensor,
    receipt: bool,
) -> Result<ProjectionOutput> {
    project_with_mode(
        input,
        weight,
        weight_scale,
        receipt,
        ScaleAccumulation::Separate,
    )
}

#[cfg(test)]
fn project_with_mode(
    input: &QuantizedActivations,
    weight: &Tensor,
    weight_scale: &Tensor,
    receipt: bool,
    accumulation: ScaleAccumulation,
) -> Result<ProjectionOutput> {
    project_with_kernel(
        input,
        weight,
        weight_scale,
        receipt,
        accumulation,
        crate::Fp8PrefillKernel::Baseline,
    )
}

/// Validates the shared projection contract and passes a construction-time
/// kernel choice to CUDA. Outputs remain FP32 regardless of staging policy.
#[cfg(test)]
pub(super) fn project_with_kernel(
    input: &QuantizedActivations,
    weight: &Tensor,
    weight_scale: &Tensor,
    receipt: bool,
    accumulation: ScaleAccumulation,
    prefill_kernel: crate::Fp8PrefillKernel,
) -> Result<ProjectionOutput> {
    project_with_kernels(
        input,
        weight,
        weight_scale,
        receipt,
        accumulation,
        prefill_kernel,
        crate::Fp8DecodeKernel::Baseline,
    )
}

/// Evaluates one native projection, leaving the final BF16 storage round to its
/// caller. No host readback, handle creation or BF16 weight cache is involved.
#[cfg(test)]
pub(in crate::components) fn linear_fp8(
    input: &Tensor,
    weight: &Tensor,
    scales: &Tensor,
) -> Result<Tensor> {
    linear_fp8_with_mode(input, weight, scales, ScaleAccumulation::Separate)
}

/// Shares quantization and native MMA while retaining the caller's scale order.
#[cfg(test)]
pub(in crate::components) fn linear_fp8_with_mode(
    input: &Tensor,
    weight: &Tensor,
    scales: &Tensor,
    accumulation: ScaleAccumulation,
) -> Result<Tensor> {
    linear_fp8_with_kernel(
        input,
        weight,
        scales,
        accumulation,
        crate::Fp8PrefillKernel::Baseline,
    )
}

/// Executes quantization and the chosen native projection without moving the
/// caller's FP32/BF16 storage boundary. Model layers retain this choice once.
#[cfg(test)]
pub(in crate::components) fn linear_fp8_with_kernel(
    input: &Tensor,
    weight: &Tensor,
    scales: &Tensor,
    accumulation: ScaleAccumulation,
    prefill_kernel: crate::Fp8PrefillKernel,
) -> Result<Tensor> {
    linear_fp8_with_kernels(
        input,
        weight,
        scales,
        accumulation,
        prefill_kernel,
        crate::Fp8DecodeKernel::Baseline,
    )
}

/// Runs the selected M=1 or multi-row backend and leaves output rounding with
/// the caller. Quantization, weights, scales and FP32 storage are shared.
#[cfg(test)]
pub(in crate::components) fn linear_fp8_with_kernels(
    input: &Tensor,
    weight: &Tensor,
    scales: &Tensor,
    accumulation: ScaleAccumulation,
    prefill_kernel: crate::Fp8PrefillKernel,
    decode_kernel: crate::Fp8DecodeKernel,
) -> Result<Tensor> {
    linear_fp8_to_dtype(
        input,
        weight,
        scales,
        accumulation,
        prefill_kernel,
        decode_kernel,
        DType::F32,
    )
}

/// Executes native FP8 math into the caller's required storage. Ordinary Linear
/// forward selects BF16; routed weighting and mathematical controls select FP32.
/// The existing observation fields retain kernel IDs independent of output tags.
pub(in crate::components) fn linear_fp8_to_dtype(
    input: &Tensor,
    weight: &Tensor,
    scales: &Tensor,
    accumulation: ScaleAccumulation,
    prefill_kernel: crate::Fp8PrefillKernel,
    decode_kernel: crate::Fp8DecodeKernel,
    output_dtype: DType,
) -> Result<Tensor> {
    let prefill_kernel = require_prefill_kernel(weight, prefill_kernel, input.dim(0)?)?;
    #[cfg(test)]
    let receipt = crate::test_support::tensor_capture::active();
    #[cfg(not(test))]
    let receipt = false;
    let output = project_to_dtype(
        &quantize(input)?,
        weight,
        scales,
        receipt,
        accumulation,
        prefill_kernel,
        decode_kernel,
        output_dtype,
    )?;
    // Explicit trained eager-prefill captures use the same test-only reader as
    // prepared decode. Retaining these immutable tensors prevents slot reuse;
    // ordinary observers and production builds perform no operand readback.
    #[cfg(test)]
    crate::test_support::tensor_capture::projection(
        input,
        weight,
        scales,
        &output.values,
    );
    #[cfg(test)]
    if let Some(receipt) = &output.receipt {
        let words = receipt.to_vec1::<u32>()?;
        if words[0] != 0x4650_384d {
            candle::bail!("FP8 device execution receipt is missing")
        }
        let expected = if input.dim(0)? == 1 {
            decode_kernel as u32
        } else {
            prefill_kernel.id() as u32
        };
        let storage = if output_dtype == DType::BF16 {
            tau_cuda_kernels::Fp8Output::BF16_RECEIPT
        } else {
            0
        };
        assert_eq!(words[5], expected | storage);
        let profile = words[5] & !tau_cuda_kernels::Fp8Output::BF16_RECEIPT;
        if input.dim(0)? == 1 && decode_kernel != crate::Fp8DecodeKernel::Baseline {
            crate::test_support::tensor_capture::append_row(
                "fp8-decode-kernels",
                &[
                    words[1] as f32,
                    words[2] as f32,
                    words[3] as f32,
                    profile as f32,
                ],
            );
        }
        if input.dim(0)? != 1 && prefill_kernel != crate::Fp8PrefillKernel::Baseline {
            crate::test_support::tensor_capture::append_row(
                "fp8-prefill-kernels",
                &[words[1] as f32, profile as f32],
            );
        }
        crate::test_support::tensor_capture::append_row(
            "fp8-receipts",
            &[
                (words[0] >> 16) as f32,
                (words[0] & 0xffff) as f32,
                words[1] as f32,
                words[2] as f32,
                words[3] as f32,
                words[4] as f32,
            ],
        );
    }
    // Receipts are disabled in production; dropping None makes that ownership
    // explicit while retaining device-readback evidence in test observations.
    drop(output.receipt);
    Ok(output.values)
}

/// Resolve automatic requests and reject exact profiles outside their row support.
fn require_prefill_kernel(
    weight: &Tensor,
    kernel: crate::Fp8PrefillKernel,
    rows: usize,
) -> Result<crate::Fp8PrefillKernel> {
    if rows == 1 {
        return Ok(crate::Fp8PrefillKernel::Baseline);
    }
    if kernel == crate::Fp8PrefillKernel::Auto {
        return PrefillPlan::new(weight, kernel)?.effective(rows);
    }
    if kernel.effective(rows) != kernel {
        candle::bail!(
            "selected FP8 prefill profile {kernel} does not support {rows} rows"
        );
    }
    Ok(kernel)
}
