//! Shared whole-chunk embedding and tensor operations for prepared prefill.

use super::PreparedProgram;
use candle::cuda_backend::{
    cudarc::driver::{LaunchConfig, PushKernelArg},
    kernels,
};
use candle::{DType, Result, Tensor};

impl PreparedProgram {
    /// Embeds an entire chunk with the eager index-select kernel. Token IDs stay
    /// device values; no host token readback or model-weight copy is required.
    pub fn embed(&mut self, ids: &Tensor, weights: &Tensor) -> Result<Tensor> {
        let (vocabulary, hidden) = weights.dims2()?;
        let count_ids = ids.elem_count();
        if ids.dtype() != DType::U32
            || weights.dtype() != DType::BF16
            || !ids.is_contiguous()
            || !weights.is_contiguous()
            || count_ids == 0
            || vocabulary == 0
            || hidden == 0
        {
            candle::bail!("unsupported prepared embedding contract")
        }
        let output = self.buffer((1, count_ids, hidden))?;
        let function = self
            .device()
            .as_cuda_device()?
            .get_or_load_func("is_u32_bf16", &kernels::INDEXING)?
            .into_cuda_function();
        // Index-select always consumes ID dimensions/strides, even when IDs
        // are contiguous. Retain that exact eager ABI rather than using null.
        let metadata = self.tensor_metadata(vec![count_ids, 1])?;
        self.enqueue_into(
            output,
            &[weights, ids],
            Box::new(move |p, out, device| {
                use candle::cuda_backend::cudarc::driver::DevicePtr;
                let stream = device.cuda_stream();
                let metadata = metadata.lock().map_err(|_| {
                    candle::Error::Msg(
                        "prepared embedding metadata lock poisoned".to_owned(),
                    )
                })?;
                let (meta, _guard) = metadata.device_ptr(&stream);
                let (count, rank, left, right) =
                    (count_ids * hidden, 1usize, 1usize, hidden);
                // SAFETY: Input IDs/weights and output have the validated geometry.
                unsafe {
                    device
                        .cuda_stream()
                        .launch_builder(&function)
                        .arg(&count)
                        .arg(&rank)
                        .arg(&meta)
                        .arg(&p[1])
                        .arg(&p[0])
                        .arg(&out)
                        .arg(&left)
                        .arg(&vocabulary)
                        .arg(&count_ids)
                        .arg(&right)
                        .launch(LaunchConfig::for_num_elems(count as u32))
                }
                .map_err(candle::Error::wrap)?;
                Ok(())
            }),
        )
    }

    /// Writes the current causal mask once for reuse by all attention layers.
    pub fn causal_mask(
        &mut self,
        metadata: &Tensor,
        rows: usize,
        columns: usize,
    ) -> Result<Tensor> {
        if metadata.dtype() != DType::U32
            || metadata.dims() != [2]
            || !metadata.is_contiguous()
            || rows == 0
            || columns == 0
        {
            candle::bail!("invalid prepared causal-mask metadata/geometry")
        }
        let output = self.buffer((1, 1, rows, columns))?;
        let (rows, columns) = (
            i32::try_from(rows).map_err(candle::Error::wrap)?,
            i32::try_from(columns).map_err(candle::Error::wrap)?,
        );
        self.enqueue_into(
            output,
            &[metadata],
            Box::new(move |p, out, device| {
                // SAFETY: Reserved BF16 mask and U32 position packet stay live.
                unsafe {
                    tau_cuda_kernels::launch_prefill_mask(
                        out as *mut _,
                        p[0] as *const u32,
                        rows,
                        columns,
                        device.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(candle::Error::wrap)
            }),
        )
    }

    /// Applies the same rotary kernel/FMA ordering as eager prefill to packed
    /// F32 or BF16 rotary dimensions. The caller handles partial-head concatenation.
    pub fn rotary(
        &mut self,
        input: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let (batch, heads, tokens, dim) = input.dims4()?;
        let kernel = match input.dtype() {
            DType::F32 => "rope_f32",
            DType::BF16 => "rope_bf16",
            _ => candle::bail!("unsupported prepared rotary dtype"),
        };
        if cos.dtype() != input.dtype()
            || sin.dtype() != input.dtype()
            || cos.dims() != [tokens, dim / 2]
            || sin.dims() != cos.dims()
            || [input, cos, sin].iter().any(|t| !t.is_contiguous())
            || batch == 0
            || heads == 0
            || tokens == 0
            || dim == 0
            || !dim.is_multiple_of(2)
        {
            candle::bail!("unsupported prepared rotary contract")
        }
        let output = self.buffer_dtype(input.shape().clone(), input.dtype())?;
        let function = self
            .device()
            .as_cuda_device()?
            .get_or_load_func(kernel, &kernels::REDUCE)?
            .into_cuda_function();
        self.enqueue_into(
            output,
            &[input, cos, sin],
            Box::new(move |p, out, device| {
                let (bh, td, d, stride) = (
                    (batch * heads) as u32,
                    (tokens * dim) as u32,
                    dim as u32,
                    0u32,
                );
                // SAFETY: Packed rotary inputs/tables match the eager kernel ABI.
                unsafe {
                    device
                        .cuda_stream()
                        .launch_builder(&function)
                        .arg(&p[0])
                        .arg(&p[1])
                        .arg(&p[2])
                        .arg(&out)
                        .arg(&bh)
                        .arg(&td)
                        .arg(&d)
                        .arg(&stride)
                        .launch(LaunchConfig::for_num_elems(bh * td / 2))
                }
                .map_err(candle::Error::wrap)?;
                Ok(())
            }),
        )
    }
}
