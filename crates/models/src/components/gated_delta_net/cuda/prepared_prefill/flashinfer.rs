//! FlashInfer prefill binding and aligned retained scratch.

use super::super::supports_reference_convolution;
use crate::components::PreparedProgram;
use crate::components::cuda::program::validate_disjoint_prefill_views;
use candle::{DType, Result, Tensor};

impl PreparedProgram {
    /// Records the optional FlashInfer backend from raw projections. The direct
    /// producer fills backend scratch and the final CUDA launch publishes both
    /// Tau output views. The caller retains the convolution history separately.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gdn_flashinfer_direct(
        &mut self,
        backend: &'static tau_cuda_kernels::FlashInferGdn,
        input: &Tensor,
        history: &Tensor,
        weight: &Tensor,
        gates: [&Tensor; 2],
        initial: &Tensor,
        round_normalized: bool,
        inplace: bool,
    ) -> Result<(Tensor, Tensor)> {
        const DIM: usize = 128;
        let tokens = input.dim(2)?;
        let heads = backend.value_heads();
        let channels = (16 * 2 + heads) * DIM;
        let state_len = heads * DIM * DIM;
        let [alpha, beta] = gates;
        if !backend.supports_tokens(tokens)
            || input.dims() != [1, channels, tokens]
            || !supports_reference_convolution(input, history, weight)
            || input.stride()[1] != 1
            || input.stride()[2] < channels
            || !history.is_contiguous()
            || alpha.dims() != [1, tokens, heads]
            || alpha.dtype() != DType::F32
            || !alpha.is_contiguous()
            || beta.dims() != alpha.dims()
            || beta.dtype() != DType::BF16
            || !beta.is_contiguous()
            || initial.dims() != [1, heads, DIM, DIM]
            || initial.dtype() != DType::F32
            || !initial.is_contiguous()
        {
            candle::bail!("unsupported direct FlashInfer GDN input or state")
        }
        let readout_len = tokens * heads * DIM;
        let scratch_words = backend.scratch_words(tokens).ok_or_else(|| {
            candle::Error::Msg("unsupported FlashInfer scratch geometry".to_owned())
        })?;
        let token_stride =
            i64::try_from(input.stride()[2]).map_err(candle::Error::wrap)?;
        let scratch = self.flashinfer_prefill_buffer(scratch_words)?;
        if inplace {
            // SAFETY: The adapter fills the private readout before any consumer.
            let readout = unsafe {
                Tensor::empty((1, tokens, heads, DIM), DType::F32, self.device())?
            };
            let inputs = [input, history, weight, alpha, beta, &readout, &scratch];
            validate_disjoint_prefill_views(initial, &inputs)?;
            self.enqueue_into(
                initial.clone(),
                &inputs,
                Box::new(move |p, state, device| {
                    // SAFETY: The producer reads the retained state before the
                    // last adapter publishes the successor into the same state
                    // slot. The validated readout and scratch are private writes.
                    unsafe {
                        backend.launch_prefill(
                            tokens,
                            p[0] as _,
                            p[1] as _,
                            p[2] as _,
                            p[3] as _,
                            p[4] as _,
                            state as _,
                            p[5] as _,
                            state as _,
                            p[6] as _,
                            token_stride,
                            round_normalized,
                            device.cuda_stream().cu_stream().cast(),
                        )
                    }
                    .map_err(candle::Error::wrap)
                }),
            )?;
            return Ok((readout, initial.clone()));
        }
        let buffer = self.flashinfer_prefill_buffer(readout_len + state_len)?;
        let inputs = [input, history, weight, alpha, beta, initial, &scratch];
        validate_disjoint_prefill_views(&buffer, &inputs)?;
        let output = self.enqueue_into(
            buffer,
            &inputs,
            Box::new(move |p, out, device| {
                // SAFETY: The final state and readout use separate checked
                // views in the same private allocation. The enqueue retains
                // the initial state, input views and scratch on this stream.
                unsafe {
                    let readout = out as *mut f32;
                    backend.launch_prefill(
                        tokens,
                        p[0] as _,
                        p[1] as _,
                        p[2] as _,
                        p[3] as _,
                        p[4] as _,
                        p[5] as _,
                        readout,
                        readout.add(readout_len),
                        p[6] as _,
                        token_stride,
                        round_normalized,
                        device.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(candle::Error::wrap)
            }),
        )?;
        #[cfg(test)]
        self.observe_flashinfer_operands(&scratch, tokens, heads)?;
        Ok((
            output
                .narrow(0, 0, readout_len)?
                .reshape((1, tokens, heads, DIM))?,
            output
                .narrow(0, readout_len, state_len)?
                .reshape((1, heads, DIM, DIM))?,
        ))
    }

    /// Records the initialized operand ranges of the live CUDA adapter. The
    /// test observer treats the paired BF16 entries as raw 32-bit words.
    #[cfg(test)]
    fn observe_flashinfer_operands(
        &mut self,
        scratch: &Tensor,
        tokens: usize,
        heads: usize,
    ) -> Result<()> {
        use crate::test_support::tensor_capture::eager_prefill_stage;
        use candle::{Storage, cuda_backend::cudarc::driver::DevicePtr};

        if std::env::var_os("TAU_CORRECTNESS_PREFILL_STAGES").is_none() {
            return Ok(());
        }
        let stream = self.cuda_stream()?;
        let (storage, layout) = scratch.storage_and_layout();
        let Storage::Cuda(storage) = &*storage else {
            candle::bail!("FlashInfer observation requires CUDA scratch");
        };
        let slice = storage.as_cuda_slice::<f32>()?;
        let (address, _guard) = slice.device_ptr(&stream);
        let start = address as usize + layout.start_offset() * 4;
        let alignment_words = (start.next_multiple_of(128) - start) / 4;
        // Keep these offsets with the CUDA Workspace's Q/K/V/output/gate order.
        let capacity = if tokens <= 256 { 256 } else { 2048 };
        let grouped = capacity * 16 * 128 / 2;
        let value = capacity * heads * 128 / 2;
        let gates = capacity * heads;
        let gate_offset = 2 * (grouped + value);
        for (name, offset, length) in [
            ("gdn-flashinfer-q-words", 0, tokens * 16 * 128 / 2),
            ("gdn-flashinfer-k-words", grouped, tokens * 16 * 128 / 2),
            (
                "gdn-flashinfer-v-words",
                2 * grouped,
                tokens * heads * 128 / 2,
            ),
            ("gdn-flashinfer-alpha", gate_offset, tokens * heads),
            ("gdn-flashinfer-beta", gate_offset + gates, tokens * heads),
        ] {
            let operand = scratch.narrow(0, alignment_words + offset, length)?;
            eager_prefill_stage(self, name, &operand);
        }
        Ok(())
    }

    /// Uses reserved capture slots when present. A direct eager launch still
    /// leaves initialization to the adapter that owns every written range.
    fn flashinfer_prefill_buffer(&self, elements: usize) -> Result<Tensor> {
        if self.has_buffer_bank() {
            self.buffer_dtype(elements, DType::F32)
        } else {
            // SAFETY: The FlashInfer producer and adapter initialize their
            // active scratch and all published elements before consumption.
            unsafe { Tensor::empty(elements, DType::F32, self.device()) }
        }
    }
}
