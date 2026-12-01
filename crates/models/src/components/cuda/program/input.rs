//! Allocation-free input/state copies and zero fills outside prepared execution.

use super::PreparedProgram;
use candle::backend::BackendStorage;
use candle::{
    CpuStorage, CudaStorage, DType, InplaceOp1, Layout, Result, Storage, Tensor,
};
use half::bf16;

/// Copies a contiguous CUDA tensor view into a retained input/state slot, or
/// clears that slot to zero. Callers stage token IDs and seed GDN convolution
/// history/recurrent memory before prepared execution. Some(input) retains the
/// source view for a same-device copy; None selects zero fill. The caller owns
/// the existing destination allocation; this adapter does not clone its storage.
///
/// PreparedProgram::copy_now and zero_now construct this short-lived adapter outside
/// graph capture. Its cuda_fwd handles typed contiguous views on the same ordered
/// stream, keeping replay addresses stable without allocating an intermediate tensor.
/// name reports transfer errors; cpu_fwd rejects an implicit host fallback.
struct CopyOrZeroTensor {
    input: Option<Tensor>,
}

impl PreparedProgram {
    /// Seeds a retained contiguous slot without creating an intermediate tensor.
    /// This stays outside capture, on the same ordered stream as replay.
    pub(crate) fn copy_now(input: &Tensor, output: &Tensor) -> Result<()> {
        if input.id() == output.id() {
            return Ok(());
        }
        if input.shape() != output.shape()
            || input.dtype() != output.dtype()
            || !input.is_contiguous()
            || !output.is_contiguous()
            || !input.device().same_device(output.device())
        {
            candle::bail!("prepared input copy requires matching packed views")
        }
        output.inplace_op1(&CopyOrZeroTensor {
            input: Some(input.clone()),
        })
    }

    /// Clears retained incoming state for a new request without allocating zeros.
    pub(crate) fn zero_now(output: &Tensor) -> Result<()> {
        if !output.is_contiguous() {
            candle::bail!("prepared zero requires packed output")
        }
        output.inplace_op1(&CopyOrZeroTensor { input: None })
    }
}

impl InplaceOp1 for CopyOrZeroTensor {
    /// Identifies state/input transfer failures independently from arithmetic.
    fn name(&self) -> &'static str {
        "tau-prepared-input-copy"
    }
    /// GPU preparation does not silently move data through CPU execution.
    fn cpu_fwd(&self, _: &mut CpuStorage, _: &Layout) -> Result<()> {
        candle::bail!("prepared input copies require CUDA")
    }
    /// Uses typed same-stream copies/zeros over validated contiguous extents.
    fn cuda_fwd(&self, out: &mut CudaStorage, layout: &Layout) -> Result<()> {
        let stream = out.device.cuda_stream();
        let (start, end) = layout.contiguous_offsets().ok_or_else(|| {
            candle::Error::Msg("prepared output became strided".to_owned())
        })?;
        macro_rules! copy {
            ($ty:ty) => {{
                let mut destination =
                    out.as_cuda_slice_mut::<$ty>()?.slice_mut(start..end);
                if let Some(input) = &self.input {
                    let (held, source_layout) = input.storage_and_layout();
                    let Storage::Cuda(source) = &*held else {
                        candle::bail!("prepared source requires CUDA")
                    };
                    let (a, b) = source_layout.contiguous_offsets().unwrap();
                    let source = source.as_cuda_slice::<$ty>()?.slice(a..b);
                    stream
                        .memcpy_dtod(&source, &mut destination)
                        .map_err(candle::Error::wrap)?;
                } else {
                    stream
                        .memset_zeros(&mut destination)
                        .map_err(candle::Error::wrap)?;
                }
            }};
        }
        match out.dtype() {
            DType::BF16 => copy!(bf16),
            DType::F32 => copy!(f32),
            DType::U32 => copy!(u32),
            _ => candle::bail!("unsupported prepared copy dtype"),
        }
        Ok(())
    }
}
