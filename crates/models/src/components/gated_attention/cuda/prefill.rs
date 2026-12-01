//! Prepared prefill context launches, page plans, and score processing.

use super::super::capacity::prefill_score_context_limit;
use crate::components::cuda::program::{error, validate_disjoint_prefill_views};
use crate::components::{PreparedProgram, ProgramResources};
use candle::{DType, Result, Tensor};

/// Runs fused score processing for eager BF16 and FP8 prefill. It shares native
/// validation and arithmetic with prepared execution, allocating only ordinary
/// output storage and retaining no dedicated cuBLAS workspace.
pub(in crate::components) fn prefill_attention_probabilities(
    scores: &Tensor,
    mask: &Tensor,
    scale: f64,
) -> Result<Tensor> {
    let resources = ProgramResources::for_execution(scores.device())?;
    let mut program = PreparedProgram::with_resources(resources);
    let probabilities = program.prefill_attention_probabilities(scores, mask, scale)?;
    program.run()?;
    Ok(probabilities)
}

impl PreparedProgram {
    /// Binds a single causal context launch to the prepared program. Returns an
    /// empty selection for layouts outside the BF16 dense specialization so
    /// the attention owner can register grouped attention. The prefill layer's
    /// staging preference determines the score workspace before capture.
    pub(crate) fn fused_bf16_prefill_attention(
        &mut self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        shared_prefill_tile: bool,
    ) -> Result<Option<Tensor>> {
        self.fused_prefill_context(query, key, value, shared_prefill_tile, None)
    }

    /// Binds the model's FlashInfer context image to the prepared span. The
    /// output keeps token-major storage for the following attention gate.
    pub(crate) fn flashinfer_prefill_attention(
        &mut self,
        backend: tau_cuda_kernels::FlashInferAttention,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
    ) -> Result<Option<Tensor>> {
        self.fused_prefill_context(query, key, value, false, Some(backend))
    }

    /// Validates the retained cache views and sizes the selected prefill image's
    /// disjoint output and workspace before capturing the launch.
    fn fused_prefill_context(
        &mut self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        shared_prefill_tile: bool,
        backend: Option<tau_cuda_kernels::FlashInferAttention>,
    ) -> Result<Option<Tensor>> {
        let Ok((1, heads @ (16 | 24), rows @ 1..=2048, 256)) = query.dims4() else {
            return Ok(None);
        };
        let Ok((1, 4, live, 256)) = key.dims4() else {
            return Ok(None);
        };
        use candle::cuda_backend::cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT;
        let stream = self.device().as_cuda_device()?.cuda_stream();
        let context = stream.context();
        if rows > live
            || live > 4096
            || value.dims() != key.dims()
            || !context
                .compute_capability()
                .is_ok_and(|(major, _)| major >= 8)
        {
            return Ok(None);
        }
        let mut head_strides = [0; 3];
        for (slot, tensor) in head_strides.iter_mut().zip([query, key, value]) {
            let strides = tensor.stride();
            let Ok(stride) = i32::try_from(strides[1]) else {
                return Ok(None);
            };
            if tensor.dtype() != DType::BF16
                || !self.device().same_device(tensor.device())
                || strides[2..] != [256, 1]
                || strides[1] < tensor.dim(2)? * 256
                || !strides[1].is_multiple_of(8)
                || !tensor.layout().start_offset().is_multiple_of(8)
            {
                return Ok(None);
            }
            *slot = stride;
        }
        // The context is the leading view. The trailing region is either the
        // vendor adapter's staging area or Tau's bounded score slabs.
        let share = shared_prefill_tile && heads == 16;
        let (scratch_words, workers) = if let Some(backend) = backend {
            (
                backend
                    .workspace_bytes(heads as i32, rows as i32, live as i32)
                    .div_ceil(2),
                0,
            )
        } else {
            let sms = usize::try_from(
                context
                    .attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
                    .map_err(error)?,
            )
            .map_err(error)?;
            // A shared tile covers 12 positions from each of four query heads.
            let (score_rows, tiles) = if share {
                (48, rows.div_ceil(12) * 4)
            } else {
                (32, rows.div_ceil(32) * heads)
            };
            let workers = (2 * sms).min(tiles / 2).max(1);
            (workers * score_rows * live, workers as i32)
        };
        let words = query.elem_count();
        let storage = self.buffer((words + scratch_words,))?;
        validate_disjoint_prefill_views(&storage, &[query, key, value])?;
        let output = storage.narrow(0, 0, words)?;
        let output = if backend.is_some() {
            output.reshape((1, rows, heads, 256))?.transpose(1, 2)?
        } else {
            output.reshape(query.shape().clone())?
        };
        self.enqueue_into(
            storage,
            &[query, key, value],
            Box::new(move |p, out, d| {
                let scratch = if scratch_words == 0 {
                    std::ptr::null_mut()
                } else {
                    (out + (words * 2) as u64) as *mut _
                };
                if let Some(backend) = backend {
                    // SAFETY: The plan validates input strides and retains the
                    // disjoint output and staging region through graph replay.
                    return unsafe {
                        backend.launch(
                            p[0] as *const _,
                            p[1] as *const _,
                            p[2] as *const _,
                            out as *mut _,
                            scratch,
                            heads as i32,
                            rows as i32,
                            live as i32,
                            head_strides,
                            d.cuda_stream().cu_stream().cast(),
                        )
                    }
                    .map_err(error);
                }
                // SAFETY: The prepared program retains its validated operands and
                // owns both disjoint writable ranges for this serialized launch.
                unsafe {
                    tau_cuda_kernels::launch_fused_prefill_attention_bf16(
                        p[0] as *const _,
                        p[1] as *const _,
                        p[2] as *const _,
                        out as *mut _,
                        scratch,
                        rows as i32,
                        live as i32,
                        heads as i32,
                        head_strides,
                        workers,
                        share,
                        d.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(error)
            }),
        )?;
        Ok(Some(output))
    }

    /// Converts raw BF16 QK results into BF16 probabilities using the established
    /// BF16 scale/mask and FP32 softmax policy. One warp normalizes each complete
    /// live-prefix row, avoiding global FP32 intermediates without tile-local
    /// probability rounding. The causal mask remains shared across heads.
    pub fn prefill_attention_probabilities(
        &mut self,
        scores: &Tensor,
        mask: &Tensor,
        scale: f64,
    ) -> Result<Tensor> {
        self.register_prefill_attention_probabilities(scores, mask, scale, false)
    }

    /// Reuses the consumed QK slots for PV probabilities. Each CUDA lane
    /// writes its own score coordinates after the full-row reductions.
    pub fn prefill_attention_probabilities_in_place(
        &mut self,
        scores: &Tensor,
        mask: &Tensor,
        scale: f64,
    ) -> Result<Tensor> {
        self.register_prefill_attention_probabilities(scores, mask, scale, true)
    }

    fn register_prefill_attention_probabilities(
        &mut self,
        scores: &Tensor,
        mask: &Tensor,
        scale: f64,
        in_place: bool,
    ) -> Result<Tensor> {
        let (batch, heads, rows, columns) = scores.dims4()?;
        if batch != 1
            || heads == 0
            || rows == 0
            || columns == 0
            || mask.dims() != [1, 1, rows, columns]
            || [scores, mask]
                .iter()
                .any(|t| t.dtype() != DType::BF16 || !t.is_contiguous())
            || columns > prefill_score_context_limit(heads, rows)
            || !scale.is_finite()
            || scale <= 0.
        {
            candle::bail!("unsupported prefill attention probability contract")
        }
        let scale = half::bf16::from_f64(scale);
        if !scale.is_finite() || scale == half::bf16::ZERO {
            candle::bail!("invalid BF16 attention scale")
        }
        let (output, inputs) = if in_place {
            validate_disjoint_prefill_views(scores, &[mask])?;
            (scores.clone(), vec![mask])
        } else {
            (self.buffer(scores.shape().clone())?, vec![mask, scores])
        };
        self.enqueue_into(
            output,
            &inputs,
            Box::new(move |p, out, d| {
                let scores = if in_place { out } else { p[1] };
                // SAFETY: The packed BF16 inputs have checked extents. The
                // destination is the exact score view or a separate buffer.
                unsafe {
                    tau_cuda_kernels::launch_prefill_attention_probabilities(
                        scores as *const _,
                        p[0] as *const _,
                        out as *mut _,
                        rows as i32,
                        heads as i32,
                        columns as i32,
                        scale.to_bits(),
                        d.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(error)
            }),
        )
    }
}

impl PreparedProgram {
    /// Writes incoming BF16 K/V into retained pages and prepares Q for paged context.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_paged_prefill(
        &mut self,
        backend: tau_cuda_kernels::FlashInferAttention,
        qg: &Tensor,
        key: &Tensor,
        value: &Tensor,
        query_norm: (&Tensor, f64),
        key_norm: (&Tensor, f64),
        rotary: (&Tensor, &Tensor, usize),
        cache: (&Tensor, &Tensor),
        offset: usize,
    ) -> Result<Tensor> {
        use tau_cuda_kernels::FlashInferAttention;
        let page = FlashInferAttention::PAGED_PAGE_TOKENS;
        let (1, rows, query_heads, 512) = qg.dims4()? else {
            candle::bail!("paged prefill requires batch one and packed D256 Q/gate");
        };
        let (_, kv_heads, capacity, _) = cache.0.dims4()?;
        let (cos, sin, rotary_dim) = rotary;
        let live = offset
            .checked_add(rows)
            .ok_or_else(|| error("paged prefill bounds"))?;
        if !(1..=FlashInferAttention::PAGED_MAX_QUERY_TOKENS).contains(&rows)
            || i32::try_from(live).is_err()
            || live > capacity
            || !capacity.is_multiple_of(page)
            || !matches!((query_heads, kv_heads), (16, 2) | (16 | 24, 4))
            || key.dims() != [1, rows, kv_heads, 256]
            || key.dims() != value.dims()
            || cache.0.dims() != [1, kv_heads, capacity, 256]
            || cache.0.dims() != cache.1.dims()
            || query_norm.0.dims() != [256]
            || key_norm.0.dims() != [256]
            || rotary_dim == 0
            || rotary_dim > 256
            || !rotary_dim.is_multiple_of(2)
            || cos.dims() != sin.dims()
            || cos.dim(0)? < live
            || cos.dim(1)? != rotary_dim / 2
            || cos.dtype() != sin.dtype()
            || !matches!(cos.dtype(), DType::BF16 | DType::F32)
        {
            candle::bail!("invalid paged prefill operands");
        }
        let tensors = [qg, key, value, query_norm.0, key_norm.0, cache.0, cache.1];
        if tensors
            .iter()
            .any(|t| !t.is_contiguous() || t.dtype() != DType::BF16)
            || !cos.is_contiguous()
            || !sin.is_contiguous()
        {
            candle::bail!("paged prefill requires contiguous BF16 operands");
        }
        let query = self.buffer((1, rows, query_heads, 256))?;
        let (qe, ke) = (query_norm.1 as f32, key_norm.1 as f32);
        if ![qe, ke].iter().all(|e| e.is_finite() && *e > 0.0) {
            candle::bail!("invalid paged prefill epsilon");
        }
        let fp32_rope = i32::from(cos.dtype() == DType::F32);
        let query = self.enqueue_into(
            query,
            &[
                qg,
                key,
                value,
                query_norm.0,
                key_norm.0,
                cos,
                sin,
                cache.0,
                cache.1,
            ],
            Box::new(move |p, out, d| {
                // SAFETY: The builder validated the disjoint views, capacity and rows.
                unsafe {
                    tau_cuda_kernels::launch_paged_prefill_prepare(
                        p[0] as *const _,
                        p[1] as *const _,
                        p[2] as *const _,
                        p[3] as *const _,
                        p[4] as *const _,
                        p[5] as *const _,
                        p[6] as *const _,
                        out as *mut _,
                        p[7] as *mut _,
                        p[8] as *mut _,
                        rows as i32,
                        offset as i32,
                        rotary_dim as i32,
                        qe,
                        ke,
                        fp32_rope,
                        query_heads as i32,
                        kv_heads as i32,
                        d.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(error)
            }),
        )?;
        let pages = live.div_ceil(page) as u32;
        let tiles = (rows * (query_heads / kv_heads)).div_ceil(64);
        // This fixed batch-one plan uses identity pages and a single KV tile per Q tile.
        let mut data = vec![
            0,
            pages,
            ((live - 1) % page + 1) as u32,
            0,
            rows as u32,
            0,
            live as u32,
        ];
        data.extend(0..pages);
        data.resize(data.len() + tiles, 0);
        data.extend(0..tiles as u32);
        data.resize(data.len() + tiles, 0);
        let words = data.len();
        let metadata = Tensor::from_vec(data, words, self.device())?;
        let output = self.buffer((1, rows, query_heads, 256))?;
        let bytes = backend
            .paged_workspace_bytes(rows as i32, query_heads as i32)
            .map_err(error)?;
        let workspace = if bytes == 0 {
            None
        } else {
            Some(self.buffer((bytes.div_ceil(2),))?)
        };
        let mut operands = vec![&query, cache.0, cache.1, &metadata];
        operands.extend(workspace.iter());
        self.enqueue_into(
            output,
            &operands,
            Box::new(move |p, out, d| {
                // SAFETY: The packed context plan and its input tensors survive replay.
                unsafe {
                    backend.launch_paged(
                        p[0] as *const _,
                        p[1] as *const _,
                        p[2] as *const _,
                        p[3] as *const _,
                        out as *mut _,
                        p.get(4).map_or(std::ptr::null_mut(), |&ptr| ptr as *mut _),
                        rows as i32,
                        live as i32,
                        query_heads as i32,
                        kv_heads as i32,
                        d.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(error)
            }),
        )?
        .transpose(1, 2)
    }
}
