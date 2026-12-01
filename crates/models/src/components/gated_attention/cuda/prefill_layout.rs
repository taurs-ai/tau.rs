//! Rotary, KV append, and gate operations for prepared prefill layouts.

use crate::components::PreparedProgram;
use crate::components::cuda::program::{error, validate_disjoint_prefill_views};
use candle::{DType, Result, Tensor};

impl PreparedProgram {
    /// Registers partial RoPE with BF16 storage and FP32 internal arithmetic.
    /// Query/key norm outputs may remain token-major views; the kernel writes
    /// packed head-major rows directly and preserves the non-rotary tail.
    pub fn rotary_bf16_storage(
        &mut self,
        input: &Tensor,
        cosine: &Tensor,
        sine: &Tensor,
        rotary: usize,
    ) -> Result<Tensor> {
        let (batch, heads, rows, dim) = input.dims4()?;
        if batch != 1
            || heads == 0
            || rows == 0
            || dim == 0
            || rotary == 0
            || rotary > dim
            || !rotary.is_multiple_of(2)
            || input.dtype() != DType::BF16
            || input.stride()[3] != 1
            || input.stride()[1] == 0
            || input.stride()[2] == 0
            || cosine.dtype() != DType::F32
            || sine.dtype() != DType::F32
            || cosine.dims() != [rows, rotary / 2]
            || sine.shape() != cosine.shape()
            || !cosine.is_contiguous()
            || !sine.is_contiguous()
            || [
                heads,
                rows,
                dim,
                input.elem_count(),
                input.stride()[1],
                input.stride()[2],
            ]
            .iter()
            .any(|v| i32::try_from(*v).is_err())
        {
            candle::bail!("unsupported BF16-storage prefill rotary contract")
        }
        let (head_stride, token_stride) = (input.stride()[1], input.stride()[2]);
        let output = self.buffer(input.shape().clone())?;
        self.enqueue_into(
            output,
            &[input, cosine, sine],
            Box::new(move |p, out, d| {
                // SAFETY: Validated feature-contiguous BF16 view and packed FP32
                // coefficient tables remain retained with disjoint packed output.
                unsafe {
                    tau_cuda_kernels::launch_prefill_rotary(
                        p[0] as *const _,
                        p[1] as *const f32,
                        p[2] as *const f32,
                        out as *mut _,
                        rows as i32,
                        heads as i32,
                        dim as i32,
                        rotary as i32,
                        head_stride as i32,
                        token_stride as i32,
                        d.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(error)
            }),
        )
    }

    /// Rotates BF16 normalized Q/K directly into packed query rows or a strided
    /// live key-cache view. The destination is disjoint from the input and the
    /// coefficient slices. The tables select the existing BF16 or FP32 arithmetic.
    /// Every element of the live view is overwritten.
    pub(crate) fn rotary_bf16_layout_into(
        &mut self,
        input: &Tensor,
        cosine: &Tensor,
        sine: &Tensor,
        rotary: usize,
        output: Tensor,
    ) -> Result<Tensor> {
        let (batch, heads, rows, dim) = input.dims4()?;
        let stride = output.stride();
        let normal = stride.get(3) == Some(&1)
            && stride[2] == dim
            && rows.checked_mul(dim).is_some_and(|size| stride[1] >= size);
        let transposed = stride.get(3).is_some_and(|&s| s >= rows)
            && stride[2] == 1
            && dim
                .checked_mul(stride[3])
                .is_some_and(|size| stride[1] >= size);
        if batch != 1
            || heads == 0
            || rows == 0
            || dim == 0
            || rotary == 0
            || rotary > dim
            || !rotary.is_multiple_of(2)
            || input.dtype() != DType::BF16
            || output.dtype() != DType::BF16
            || input.shape() != output.shape()
            || input.stride()[3] != 1
            || input.stride()[1] == 0
            || input.stride()[2] == 0
            || !matches!(cosine.dtype(), DType::BF16 | DType::F32)
            || sine.dtype() != cosine.dtype()
            || cosine.dims() != [rows, rotary / 2]
            || sine.shape() != cosine.shape()
            || !cosine.is_contiguous()
            || !sine.is_contiguous()
            || !(normal || transposed)
            || [heads, rows, dim, input.elem_count()]
                .iter()
                .chain(&input.stride()[1..3])
                .chain(&output.stride()[1..])
                .any(|&n| i32::try_from(n).is_err())
        {
            candle::bail!("unsupported BF16 prefill rotary layout")
        }
        validate_disjoint_prefill_views(&output, &[input, cosine, sine])?;
        let a = [input.stride()[1] as i32, input.stride()[2] as i32];
        let b = [stride[1] as i32, stride[2] as i32, stride[3] as i32];
        let fp32_coefficients = cosine.dtype() == DType::F32;
        self.enqueue_into(
            output,
            &[input, cosine, sine],
            Box::new(move |p, out, d| {
                // SAFETY: Registration validates disjoint storage and bounds.
                // The program retains the views through enqueue and replay.
                unsafe {
                    tau_cuda_kernels::launch_prefill_rotary_bf16_layout(
                        p[0] as *const _,
                        p[1] as *const _,
                        p[2] as *const _,
                        out as *mut _,
                        rows as i32,
                        heads as i32,
                        dim as i32,
                        rotary as i32,
                        a,
                        b,
                        fp32_coefficients,
                        d.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(error)
            }),
        )
    }

    /// Publishes the token-major projected V directly in disjoint retained KV
    /// storage. Only the append's live rows and features are overwritten.
    pub(crate) fn append_prefill_value(
        &mut self,
        input: &Tensor,
        output: Tensor,
    ) -> Result<Tensor> {
        let (batch, rows, heads, dim) = input.dims4()?;
        if batch != 1
            || rows == 0
            || heads == 0
            || dim == 0
            || !input.is_contiguous()
            || input.dtype() != DType::BF16
            || output.dtype() != DType::BF16
            || output.dims() != [1, heads, rows, dim]
            || output.stride()[3] != 1
            || output.stride()[2] != dim
            || rows
                .checked_mul(dim)
                .is_none_or(|size| output.stride()[1] < size)
            || input.elem_count() > i32::MAX as usize
            || output.stride()[1] > i32::MAX as usize
        {
            candle::bail!("unsupported BF16 prefill value append layout")
        }
        validate_disjoint_prefill_views(&output, &[input])?;
        let output_head_stride = output.stride()[1] as i32;
        self.enqueue_into(
            output,
            &[input],
            Box::new(move |p, out, d| {
                // SAFETY: The packed projection and strided destination are
                // disjoint and retained for work on this device's stream.
                unsafe {
                    tau_cuda_kernels::launch_append_prefill_value(
                        p[0] as *const _,
                        out as *mut _,
                        rows as i32,
                        heads as i32,
                        dim as i32,
                        output_head_stride,
                        d.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(error)
            }),
        )
    }

    /// Combines context layout restoration and the FP32 output gate. Prepared
    /// FP8 prefill feeds the packed Q/gate projection directly, avoiding separate
    /// gate extraction and head-major-to-token-major context materializations.
    pub fn attention_gate_fp32(
        &mut self,
        context: &Tensor,
        query_gate: &Tensor,
    ) -> Result<Tensor> {
        self.attention_gate_layout(context, query_gate, true)
    }

    /// Applies the ordinary BF16 output gate while packing attention context
    /// for the output projection. The gate comes from the packed Q/gate tensor.
    pub(crate) fn attention_gate_bf16(
        &mut self,
        context: &Tensor,
        query_gate: &Tensor,
    ) -> Result<Tensor> {
        self.attention_gate_layout(context, query_gate, false)
    }

    fn attention_gate_layout(
        &mut self,
        context: &Tensor,
        query_gate: &Tensor,
        fp32_gate: bool,
    ) -> Result<Tensor> {
        let (batch, heads, rows, dim) = context.dims4()?;
        let packed_dim = dim
            .checked_mul(2)
            .ok_or_else(|| error("prefill gate width overflow"))?;
        let query_width = heads
            .checked_mul(dim)
            .ok_or_else(|| error("prefill query width overflow"))?;
        let token_major =
            !context.is_contiguous() && context.transpose(1, 2)?.is_contiguous();
        if batch != 1
            || heads == 0
            || rows == 0
            || dim == 0
            || query_gate.dims() != [1, rows, heads, packed_dim]
            || query_width
                .checked_mul(rows)
                .and_then(|count| count.checked_mul(2))
                .is_none_or(|count| i32::try_from(count).is_err())
            || context.dtype() != DType::BF16
            || (!context.is_contiguous() && !token_major)
            || query_gate.dtype() != DType::BF16
            || !query_gate.is_contiguous()
        {
            candle::bail!("unsupported prefill attention gate contract")
        }
        let shape = (1, rows, query_width);
        let output = if fp32_gate || self.has_buffer_bank() {
            self.buffer(shape)?
        } else {
            // SAFETY: The fused gate writes every row and feature before the
            // output projection on this stream consumes the allocation.
            unsafe { Tensor::empty(shape, DType::BF16, self.device())? }
        };
        let operands = [context, query_gate];
        validate_disjoint_prefill_views(&output, &operands)?;
        self.enqueue_into(
            output,
            &operands,
            Box::new(move |p, out, d| {
                // SAFETY: Both packed BF16 inputs and the disjoint packed output
                // have validated geometry and remain owned through graph teardown.
                unsafe {
                    tau_cuda_kernels::launch_prefill_attention_gate(
                        p[0] as *const _,
                        p[1] as *const _,
                        out as *mut _,
                        rows as i32,
                        heads as i32,
                        dim as i32,
                        fp32_gate,
                        token_major,
                        d.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(error)
            }),
        )
    }
}

/// Converts the written prefix once before the first linear decode step.
/// Both buffers are retained by the layer, so graph keys survive the handoff.
pub(in crate::components) fn linearize_prefill_pages(
    pages: (&Tensor, &Tensor),
    linear: (&Tensor, &Tensor),
    live: usize,
) -> Result<()> {
    use crate::components::cuda::program::{
        enqueue_eager, error, validate_disjoint_prefill_views,
    };
    use tau_cuda_kernels::FlashInferAttention;
    let (1, kv_heads, page_capacity, 256) = pages.0.dims4()? else {
        candle::bail!("paged KV handoff requires batch one and D256 heads");
    };
    let (1, linear_heads, capacity, 256) = linear.0.dims4()? else {
        candle::bail!("linear KV handoff requires batch one and D256 heads");
    };
    let inputs = [pages.0, pages.1, linear.1];
    let tensors = [pages.0, pages.1, linear.0, linear.1];
    if !matches!(kv_heads, 2 | 4)
        || linear_heads != kv_heads
        || live == 0
        || live > page_capacity.min(capacity)
        || i32::try_from(live).is_err()
        || !page_capacity.is_multiple_of(FlashInferAttention::PAGED_PAGE_TOKENS)
        || i32::try_from(capacity).is_err()
        || pages.0.dims() != pages.1.dims()
        || linear.0.dims() != linear.1.dims()
        || tensors.iter().any(|t| {
            t.dtype() != DType::BF16
                || !t.is_contiguous()
                || !t.layout().start_offset().is_multiple_of(8)
                || !t.device().same_device(pages.0.device())
        })
    {
        candle::bail!("invalid paged KV handoff storage or live length");
    }
    validate_disjoint_prefill_views(linear.0, &inputs)?;
    validate_disjoint_prefill_views(linear.1, &[pages.0, pages.1])?;
    enqueue_eager(
        linear.0.clone(),
        &inputs,
        Box::new(move |p, out, d| {
            // SAFETY: Aligned independent buffers have the validated head layout.
            unsafe {
                tau_cuda_kernels::launch_paged_prefill_to_linear_kv(
                    p[0] as *const _,
                    p[1] as *const _,
                    out as *mut _,
                    p[2] as *mut _,
                    live as i32,
                    capacity as i32,
                    kv_heads as i32,
                    d.cuda_stream().cu_stream().cast(),
                )
            }
            .map_err(error)
        }),
    )?;
    Ok(())
}
