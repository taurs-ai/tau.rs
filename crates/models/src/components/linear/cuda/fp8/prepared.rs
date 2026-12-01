//! Fixed-output FP8 projection slots for decode and prepared prompt chunks.
//!
//! Preparation reserves quantized input/scales. Execution rewrites these slots
//! and performs the ordinary FP32 GEMM arithmetic with a direct BF16 store.
//! The previous rounding boundary is preserved. No weight expansion or allocation
//! occurs during run/capture; graph activation remains the decoder's decision.

use super::{ProjectionLaunch, integer, range};
use crate::components::gated_delta_net::cuda::{GDN_WIDTH, PrefillGdnQuantization};
use crate::components::{Linear, PreparedProgram};
use candle::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
use candle::{
    CpuStorage, CudaStorage, DType, InplaceOp1, Layout, Result, Storage, Tensor,
};
use float8::F8E4M3;
use half::bf16;
use tau_cuda_kernels::{Fp8Output, Fp8TmaOutputRole, Fp8TmaProfile, PreparedFp8Tma};

/// Selects how a prepared FP8 operation fills its activation and scale slots.
/// Prefill may absorb a BF16-rounded activation producer. Decode uses Rows.
/// The selection is fixed before capture and retains any extra producer inputs.
enum Quantization {
    Rows,
    Silu,
    Gdn(PrefillGdnQuantization),
}

/// A recorded common FP8 projection retained by PreparedProgram. It holds the current
/// input-slot view, immutable encoded weights/scales, a resolved launch descriptor and
/// reusable quantization tensors. The enclosing operation closure owns the separate
/// BF16 destination. Prefill reserves quantization bytes and FP32 scales in the existing
/// typed program bank, allowing serialized layers to reuse storage; decode programs
/// without a shared bank retain independent allocations.
/// The producer preserves the BF16 intermediate before dynamic quantization.
///
/// prepare and prepare_prefill validate a single-row or chunk contract before
/// registering this adapter. InplaceOp1::cuda_fwd resolves guarded views, recomputes
/// activation quantization and enqueues FP32 GEMM arithmetic with a direct BF16 store.
/// name labels diagnostic failures and cpu_fwd rejects an implicit fallback.
/// Warmup/capture use the same adapter; fixed addresses still receive fresh values on
/// every token or chunk. Eligible prefill operations also retain tensor maps
/// bound to those addresses during preparation.
struct Prepared {
    input: Tensor,
    weight: Tensor,
    scales: Tensor,
    launch: ProjectionLaunch,
    quantized: Tensor,
    input_scales: Tensor,
    quantization: Quantization,
    tma: Option<PreparedFp8Tma>,
}

/// Builds a fixed-output FP8 linear operation after checking the complete storage
/// contract. Linear::prepare uses this for dense/shared MLP and attention/GDN
/// projections; unquantized projections retain their existing prepared backend.
pub(in crate::components) fn prepare(
    program: &mut PreparedProgram,
    layer: &Linear,
    input: &Tensor,
) -> Result<Tensor> {
    prepare_rows(program, layer, input, false, Quantization::Rows, None)
}

/// Reserves multi-row quantization scratch; GEMM writes its BF16 output slot.
pub(in crate::components) fn prepare_prefill(
    program: &mut PreparedProgram,
    layer: &Linear,
    input: &Tensor,
    output_role: Option<Fp8TmaOutputRole>,
) -> Result<Tensor> {
    prepare_rows(program, layer, input, true, Quantization::Rows, output_role)
}

/// Records packed SiLU and quantization as one producer for an MLP down projection.
/// The caller selects qualified policy before this checked builder reserves slots.
pub(in crate::components) fn prepare_prefill_silu(
    program: &mut PreparedProgram,
    layer: &Linear,
    input: &Tensor,
) -> Result<Tensor> {
    prepare_rows(
        program,
        layer,
        input,
        true,
        Quantization::Silu,
        Some(Fp8TmaOutputRole::MlpDown),
    )
}

/// Registers a prepared FP8 projection with the validated GDN quantizer.
pub(in crate::components) fn prepare_prefill_gdn(
    program: &mut PreparedProgram,
    layer: &Linear,
    input: &Tensor,
    producer: PrefillGdnQuantization,
) -> Result<Tensor> {
    prepare_rows(
        program,
        layer,
        input,
        true,
        Quantization::Gdn(producer),
        Some(Fp8TmaOutputRole::GdnOutput),
    )
}

/// Shares native execution while keeping decode/prefill eligibility explicit.
fn prepare_rows(
    program: &mut PreparedProgram,
    layer: &Linear,
    input: &Tensor,
    multi_row: bool,
    quantization: Quantization,
    output_role: Option<Fp8TmaOutputRole>,
) -> Result<Tensor> {
    let Linear::BlockFp8 {
        weight,
        scales,
        accumulation,
        prefill,
        decode,
    } = layer
    else {
        candle::bail!("prepared FP8 requires native FP8 weights")
    };
    let (n, k) = weight.dims2()?;
    let silu = matches!(quantization, Quantization::Silu);
    let gdn = matches!(quantization, Quantization::Gdn(_));
    let supported = if gdn {
        [n, k] == [2560, GDN_WIDTH]
            && layer.supports_prepared_weights()
            && input.device().same_device(weight.device())
    } else if silu {
        multi_row
            && layer.supports_prepared_weights()
            && input.dtype() == DType::BF16
            && input.is_contiguous()
            && input.device().same_device(weight.device())
            && input
                .dims3()
                .is_ok_and(|(b, t, h)| b == 1 && t > 1 && h == 2 * k)
    } else if multi_row {
        layer.supports_prepared_prefill(input)
    } else {
        layer.supports_prepared_input(input)
    };
    if !supported || !input.device().same_device(program.device()) {
        candle::bail!("unsupported prepared FP8 linear storage/geometry/device")
    }
    integer(weight.elem_count())?;
    integer(input.elem_count())?;
    let rows = input.elem_count() / (k * if silu { 2 } else { 1 });
    let profile = output_role
        .and_then(|role| prefill.prepared_output_tma(rows, role))
        .or_else(|| {
            if silu {
                None
            } else {
                prefill.prepared_tma(rows)
            }
        });
    let prefill_kernel = if multi_row && profile.is_none() {
        prefill.effective(rows)?
    } else {
        crate::Fp8PrefillKernel::Baseline
    };
    if prefill_kernel.uses_vector_loads()
        && !weight.layout().start_offset().is_multiple_of(16)
    {
        candle::bail!("prepared vector FP8 prefill weight requires 16-byte alignment")
    }
    let launch = ProjectionLaunch {
        rows: integer(rows)?,
        columns: integer(n)?,
        inner: integer(k)?,
        accumulation: *accumulation,
        prefill_kernel,
        decode_kernel: decode.effective,
    };
    // Quantized values are opaque E4M3 bytes. The shared bank budgets both slots
    // at maximum geometry before sealed plans take stable prefix views. Distinct
    // ordinals prevent two projections within a region from aliasing live scratch.
    let quantized = program.buffer_dtype((rows, k), DType::U8)?;
    let input_scales = program.buffer_dtype((rows, k / 128), DType::F32)?;
    let tma = profile
        .map(|profile| {
            prefill.validate_tma(profile)?;
            bind_tensor_maps(profile, &quantized, weight)
        })
        .transpose()?;
    let operation = Prepared {
        input: input.clone(),
        weight: weight.clone(),
        scales: scales.clone(),
        launch,
        quantized,
        input_scales,
        quantization,
        tma,
    };
    let output = if gdn {
        program.buffer((1, rows, n))?
    } else {
        let mut shape = input.dims().to_vec();
        *shape.last_mut().unwrap() = n;
        program.buffer(shape)?
    };
    #[cfg(test)]
    if !multi_row {
        crate::test_support::tensor_capture::projection(input, weight, scales, &output);
    }
    let target = output.clone();
    program.push(Box::new(move || target.inplace_op1(&operation)));
    Ok(output)
}

/// Bind the exact retained views before the prepared program can record a graph.
fn bind_tensor_maps(
    profile: Fp8TmaProfile,
    quantized: &Tensor,
    weight: &Tensor,
) -> Result<PreparedFp8Tma> {
    let (qs, ql) = quantized.storage_and_layout();
    let (ws, wl) = weight.storage_and_layout();
    let (Storage::Cuda(qs), Storage::Cuda(ws)) = (&*qs, &*ws) else {
        candle::bail!("expected CUDA storage for prepared FP8 tensor maps")
    };
    let stream = qs.device.cuda_stream();
    stream
        .context()
        .bind_to_thread()
        .map_err(candle::Error::wrap)?;
    let q = qs.as_cuda_slice::<u8>()?.slice(range(ql)?);
    let w = ws.as_cuda_slice::<F8E4M3>()?.slice(range(wl)?);
    let (qp, _q) = q.device_ptr(&stream);
    let (wp, _w) = w.device_ptr(&stream);
    // SAFETY: The program retains both checked contiguous allocations. The
    // quantization and GEMM run in order on the program's guarded stream.
    unsafe { PreparedFp8Tma::prepare(profile, qp as *const _, wp as *const _) }
        .map_err(candle::Error::wrap)
}

impl InplaceOp1 for Prepared {
    /// Identifies the retained FP8 projection in execution diagnostics.
    fn name(&self) -> &'static str {
        "tau-prepared-fp8-linear"
    }

    /// Prepared FP8 has no CPU or expanded-weight fallback.
    fn cpu_fwd(&self, _: &mut CpuStorage, _: &Layout) -> Result<()> {
        candle::bail!("prepared FP8 projection is CUDA-only")
    }

    /// Enqueues quantization and native FP8 MMA into retained BF16 storage.
    /// FP32 accumulation rounds once at the old cast boundary. No global FP32
    /// projection output or separate cast is needed. Offsets preserve weight views;
    /// guarded pointers and private-stream ordering cover every asynchronous use.
    fn cuda_fwd(&self, out: &mut CudaStorage, layout: &Layout) -> Result<()> {
        if layout.start_offset() != 0
            || !layout.is_contiguous()
            || layout.shape().elem_count()
                != self.launch.rows as usize * self.launch.columns as usize
        {
            candle::bail!("prepared FP8 output slot changed")
        }
        let (xs, xl) = self.input.storage_and_layout();
        let (ws, wl) = self.weight.storage_and_layout();
        let (ss, sl) = self.scales.storage_and_layout();
        let (qs, ql) = self.quantized.storage_and_layout();
        let (as_, al) = self.input_scales.storage_and_layout();
        let (
            Storage::Cuda(xs),
            Storage::Cuda(ws),
            Storage::Cuda(ss),
            Storage::Cuda(qs),
            Storage::Cuda(as_),
        ) = (&*xs, &*ws, &*ss, &*qs, &*as_)
        else {
            candle::bail!("expected CUDA FP8 storage")
        };
        let stream = out.device.cuda_stream();
        let w = ws.as_cuda_slice::<F8E4M3>()?.slice(range(wl)?);
        let s = ss.as_cuda_slice::<f32>()?.slice(range(sl)?);
        let q = qs.as_cuda_slice::<u8>()?.slice(range(ql)?);
        let a = as_.as_cuda_slice::<f32>()?.slice(range(al)?);
        let (wp, wg) = w.device_ptr(&stream);
        let (sp, sg) = s.device_ptr(&stream);
        let (qp, qg) = q.device_ptr(&stream);
        let (ap, ag) = a.device_ptr(&stream);
        let (yp, yg) = out.as_cuda_slice_mut::<bf16>()?.device_ptr_mut(&stream);
        if let Quantization::Gdn(gdn) = &self.quantization {
            let x = xs.as_cuda_slice::<f32>()?.slice(range(xl)?);
            let (xp, _x) = x.device_ptr(&stream);
            gdn.enqueue(&stream, xp, qp, ap)?;
        } else {
            let x = xs.as_cuda_slice::<bf16>()?.slice(range(xl)?);
            let (xp, _x) = x.device_ptr(&stream);
            let quantize = if matches!(self.quantization, Quantization::Silu) {
                tau_cuda_kernels::launch_fp8_quantize_silu
            } else {
                tau_cuda_kernels::launch_fp8_quantize
            };
            // SAFETY: The checked input and disjoint scratch views remain
            // guarded through this activation quantization launch.
            unsafe {
                quantize(
                    xp as *const _,
                    qp as *mut _,
                    ap as *mut f32,
                    self.launch.rows,
                    self.launch.inner,
                    stream.cu_stream().cast(),
                )
            }
            .map_err(candle::Error::wrap)?;
        }
        // SAFETY: Quantization has queued a complete overwrite of scratch.
        // Disjoint output/weight views are guarded and regions serialize reuse.
        unsafe {
            let output = Fp8Output::Bf16(yp as *mut u16);
            let cuda_stream = stream.cu_stream().cast();
            if let Some(tma) = &self.tma {
                tma.enqueue(
                    ap as *const f32,
                    sp as *const f32,
                    output,
                    self.launch.accumulation == super::ScaleAccumulation::Combined,
                    cuda_stream,
                )
                .map_err(candle::Error::wrap)?;
            } else {
                self.launch.enqueue(
                    [qp, wp, ap, sp],
                    output,
                    std::ptr::null_mut(),
                    cuda_stream,
                )?;
            }
        }
        drop((yg, ag, qg, sg, wg));
        Ok(())
    }
}
