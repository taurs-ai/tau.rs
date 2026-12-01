//! Native recurrent prefill kernels and their retained output/state slots.

use super::producers::GdnGates;
use crate::components::PreparedProgram;
use candle::cuda_backend::cudarc::driver::DevicePtr;
use candle::{DType, Result, Storage, Tensor};

/// Borrowed gate operands for the compensated prefill recurrence. The recorder
/// retains their tensor handles for the lifetime of eager work or graph replay.
pub(crate) enum BlockDecay<'a> {
    Logs(&'a Tensor),
    Projected {
        ba: &'a Tensor,
        bias: &'a Tensor,
        gain: &'a Tensor,
    },
}
impl PreparedProgram {
    /// Advances recurrence into a packed readout/final-state allocation, keeping
    /// the incoming memory read-only until the model publishes successful output.
    pub fn gdn_recurrence(
        &mut self,
        packed: &Tensor,
        initial: &Tensor,
        warps: crate::GdnPrefillWarps,
        reserve_full_block: bool,
    ) -> Result<(Tensor, Tensor)> {
        if warps == crate::GdnPrefillWarps::Auto {
            candle::bail!("prepared GDN recurrence requires resolved warp count")
        }
        let (_, tokens, heads, _) = packed.dims4()?;
        if packed.dtype() != DType::F32
            || initial.dtype() != DType::F32
            || !packed.is_contiguous()
            || !initial.is_contiguous()
            || packed.dims() != [1, tokens, heads, 386]
            || tokens <= 1
            || heads == 0
            || initial.dims() != [1, heads, 128, 128]
        {
            candle::bail!("unsupported prepared recurrence storage")
        }
        let readout = tokens * heads * 128;
        let count = readout + heads * 128 * 128;
        // The 256-row block uses more scratch than the ordered path at some
        // larger lengths. Reserve its capacity in the same ordinal when a
        // larger maximum is planned, so a later 256-row view can bind it.
        let capacity = if reserve_full_block && tokens > 256 {
            count.max(tau_cuda_kernels::gdn_block_output_words())
        } else {
            count
        };
        let output = self.buffer_dtype(capacity, DType::F32)?;
        let output = self.enqueue_into(
            output,
            &[packed, initial],
            Box::new(move |p, out, d| {
                // SAFETY: Validated packed prefill data and disjoint final state.
                unsafe {
                    tau_cuda_kernels::launch_gdn_prefill_recurrence_warps(
                        p[0] as *const f32,
                        p[1] as *const f32,
                        out as *mut f32,
                        tokens as i32,
                        heads as i32,
                        warps,
                        d.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(candle::Error::wrap)
            }),
        )?;
        Ok((
            output
                .narrow(0, 0, readout)?
                .reshape((1, tokens, heads, 128))?,
            output
                .narrow(0, readout, heads * 128 * 128)?
                .reshape((1, heads, 128, 128))?,
        ))
    }

    /// Records the fused BF16 producer and W2 recurrence for one qualified C256
    /// layer. Maps bind before either operation is recorded, so unsupported
    /// storage or maps can use the stock producer and recurrence. Both launches
    /// retain the packed tensor, and capture copies the maps into the kernel node.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_gdn_tma_prefill(
        &mut self,
        input: &Tensor,
        history: &Tensor,
        weight: &Tensor,
        gates: [&Tensor; 2],
        heads: (usize, usize),
        round: bool,
        initial: &Tensor,
    ) -> Result<Option<(Tensor, Tensor)>> {
        const TOKENS: usize = 256;
        const HEADS: usize = 32;
        const READOUT: usize = TOKENS * HEADS * 128;
        const STATE: usize = HEADS * 128 * 128;
        if input.dims() != [1, 8192, TOKENS]
            || heads != (16, HEADS)
            || initial.dims() != [1, HEADS, 128, 128]
            || initial.dtype() != DType::F32
            || !initial.is_contiguous()
            || !input.device().same_device(self.device())
            || !initial.device().same_device(self.device())
        {
            return Ok(None);
        }
        let packed = self.buffer_dtype((1, TOKENS, HEADS, 388), DType::F32)?;
        let stream = self.device().as_cuda_device()?.cuda_stream();
        stream
            .context()
            .bind_to_thread()
            .map_err(candle::Error::wrap)?;
        let binding = {
            let (storage, layout) = packed.storage_and_layout();
            let Storage::Cuda(storage) = &*storage else {
                candle::bail!("GDN prefetch panels require CUDA")
            };
            let (address, _guard) = storage.as_cuda_slice::<f32>()?.device_ptr(&stream);
            let input = address + (layout.start_offset() * size_of::<f32>()) as u64;
            if !input.is_multiple_of(16) {
                return Ok(None);
            }
            // SAFETY: This is a bounded contiguous CUDA tensor and its
            // allocation is retained in the enqueued inputs.
            unsafe { tau_cuda_kernels::PreparedGdnPanel::prepare(input as *const f32) }
                .map_err(candle::Error::wrap)?
        };
        let Some(binding) = binding else {
            return Ok(None);
        };
        let packed = self.projected_gdn(
            input,
            history,
            weight,
            GdnGates::LegacyPrepared {
                gates,
                panel: Some(&packed),
            },
            heads,
            round,
        )?;
        #[cfg(test)]
        crate::test_support::tensor_capture::tensor("gdn-tma-packed", &packed);
        let output = self.buffer_dtype(READOUT + STATE, DType::F32)?;
        let output = self.enqueue_into(
            output,
            &[&packed, initial],
            Box::new(move |p, out, d| {
                // SAFETY: The captured inputs own the bound storage, and the
                // output and state occupy independent bounded views.
                unsafe {
                    binding.launch(
                        p[0] as *const f32,
                        p[1] as *const f32,
                        out as *mut f32,
                        d.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(candle::Error::wrap)
            }),
        )?;
        Ok(Some((
            output
                .narrow(0, 0, READOUT)?
                .reshape((1, TOKENS, HEADS, 128))?,
            output
                .narrow(0, READOUT, STATE)?
                .reshape((1, HEADS, 128, 128))?,
        )))
    }

    /// Records one full dense GDN block. A single typed slot owns the readout,
    /// FP32 final state and aligned private scratch. Returning views into that
    /// slot preserves the surrounding layer's buffer order for shorter chunks.
    pub(crate) fn gdn_block_recurrence(
        &mut self,
        packed: &Tensor,
        initial: &Tensor,
        decay: BlockDecay<'_>,
    ) -> Result<(Tensor, Tensor)> {
        let (t, h) = (256, 32);
        if packed.dims() != [1, t, h, 386]
            || initial.dims() != [1, h, 128, 128]
            || [packed, initial]
                .iter()
                .any(|x| x.dtype() != DType::F32 || !x.is_contiguous())
        {
            candle::bail!("invalid block GDN input or state");
        }
        let mut inputs = vec![packed, initial];
        let projected = match decay {
            BlockDecay::Logs(g) => {
                if g.dims() != [1, t, h]
                    || !g.is_contiguous()
                    || g.dtype() != DType::F32
                {
                    candle::bail!("invalid block GDN log decay");
                }
                inputs.push(g);
                None
            }
            BlockDecay::Projected { ba, bias, gain } => {
                if ba.dims() != [1, t, 2 * h]
                    || ba.dtype() != DType::BF16
                    || ba.stride()[2] != 1
                    || ba.stride()[1] < 2 * h
                    || bias.dims() != [h]
                    || !bias.is_contiguous()
                    || !matches!(bias.dtype(), DType::F32 | DType::BF16)
                    || gain.dims() != [h]
                    || gain.dtype() != DType::F32
                    || !gain.is_contiguous()
                {
                    candle::bail!("invalid projected block GDN gates");
                }
                inputs.extend([ba, bias, gain]);
                Some((
                    i32::try_from(ba.stride()[1]).map_err(candle::Error::wrap)?,
                    bias.dtype() == DType::BF16,
                ))
            }
        };
        let words = tau_cuda_kernels::gdn_block_output_words();
        let output = self.buffer_dtype(words, DType::F32)?;
        let output = self.enqueue_into(
            output,
            &inputs,
            Box::new(move |p, out, dev| {
                use tau_cuda_kernels::GdnBlockGates;
                let gates = match projected {
                    Some((stride, bf16_bias)) => GdnBlockGates::Projected {
                        ba: p[2] as _,
                        bias: p[3] as _,
                        gain: p[4] as _,
                        stride,
                        bf16_bias,
                    },
                    None => GdnBlockGates::Logs(p[2] as _),
                };
                // SAFETY: Geometry, dtype and stride are checked during recording;
                // enqueue_into checks the common device and retains the disjoint slot.
                unsafe {
                    tau_cuda_kernels::launch_gdn_block(
                        p[0] as _,
                        p[1] as _,
                        gates,
                        out as _,
                        words,
                        dev.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(candle::Error::wrap)
            }),
        )?;
        let readout = t * h * 128;
        Ok((
            output.narrow(0, 0, readout)?.reshape((1, t, h, 128))?,
            output
                .narrow(0, readout, h * 128 * 128)?
                .reshape((1, h, 128, 128))?,
        ))
    }

    /// Records fixed BF16 B64 prefill on the existing grouped input and original
    /// FP32 log decay. The enqueue retains private scratch until packing, factors
    /// and carry finish. The returned readout and state retain their own allocation.
    pub(crate) fn gdn_bf16_b64_recurrence(
        &mut self,
        packed: &Tensor,
        log_decay: &Tensor,
        initial: &Tensor,
        inplace: bool,
    ) -> Result<(Tensor, Tensor)> {
        const TOKENS: usize = 256;
        const HEADS: usize = 32;
        const DIM: usize = 128;
        const READOUT: usize = TOKENS * HEADS * DIM;
        const STATE: usize = HEADS * DIM * DIM;
        if packed.dims() != [1, TOKENS, HEADS, 386]
            || log_decay.dims() != [1, TOKENS, HEADS]
            || initial.dims() != [1, HEADS, DIM, DIM]
            || [packed, log_decay, initial]
                .iter()
                .any(|tensor| tensor.dtype() != DType::F32 || !tensor.is_contiguous())
        {
            candle::bail!("unsupported BF16 B64 GDN input or state")
        }
        if inplace {
            // The retained state is the mutable output of this recorded operation.
            // Distinct warp-owned state slices are loaded before each warp stores.
            let readout = unsafe {
                Tensor::empty((1, TOKENS, HEADS, DIM), DType::F32, self.device())?
            };
            let scratch = unsafe {
                Tensor::empty(
                    tau_cuda_kernels::bf16_gdn_b64_scratch_words(),
                    DType::F32,
                    self.device(),
                )?
            };
            self.enqueue_into(
                initial.clone(),
                &[packed, log_decay, &readout, &scratch],
                Box::new(move |p, state, device| {
                    // SAFETY: Exact B64 input/state geometry was checked. Readout
                    // and scratch are private, complete writes on the same stream.
                    unsafe {
                        tau_cuda_kernels::launch_bf16_gdn_b64_inplace(
                            p[0] as _,
                            p[1] as _,
                            state as _,
                            p[2] as _,
                            p[3] as _,
                            device.cuda_stream().cu_stream().cast(),
                        )
                    }
                    .map_err(candle::Error::wrap)
                }),
            )?;
            return Ok((readout, initial.clone()));
        }
        // SAFETY: Carry writes every readout and state element before publication.
        // Pack and factors initialize every scratch location consumed by carry.
        let (output, scratch) = unsafe {
            (
                Tensor::empty(READOUT + STATE, DType::F32, self.device())?,
                Tensor::empty(
                    tau_cuda_kernels::bf16_gdn_b64_scratch_words(),
                    DType::F32,
                    self.device(),
                )?,
            )
        };
        let output = self.enqueue_into(
            output,
            &[packed, log_decay, initial, &scratch],
            Box::new(move |p, out, device| {
                // SAFETY: The validated operands and private buffers are disjoint
                // and retained by enqueue_into on the same device and stream.
                unsafe {
                    tau_cuda_kernels::launch_bf16_gdn_b64(
                        p[0] as _,
                        p[1] as _,
                        p[2] as _,
                        out as _,
                        p[3] as _,
                        device.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(candle::Error::wrap)
            }),
        )?;
        Ok((
            output
                .narrow(0, 0, READOUT)?
                .reshape((1, TOKENS, HEADS, DIM))?,
            output
                .narrow(0, READOUT, STATE)?
                .reshape((1, HEADS, DIM, DIM))?,
        ))
    }
}
