//! Prepared GDN prefill with direct operand, history and recurrent-state storage.

use super::super::prefill::prefill_storage_end;
use crate::components::PreparedProgram;
use candle::cuda_backend::cudarc::driver::{CudaStream, DevicePtr};
use candle::{DType, Result, Storage, Tensor};
use std::rc::Rc;
use tau_cuda_kernels::PreparedGdnDirect;

const TOKENS: usize = 256;
const HEADS: usize = 32;
const HEAD_WIDTH: usize = 128;
const CHANNELS: usize = 8192;
const HISTORY: usize = 4;

/// Holds checked operand and state views while the layer builds its prefill
/// region. `record_history` publishes the raw convolution window before the
/// Z slot, and `record_recurrence` binds the readout and workspace after it.
/// Both operations retain the native plan and their tensor handles for replay.
/// The layer's incoming history and FP32 memory stay immutable until the
/// enclosing model advances its sequence state after successful execution.
pub(crate) struct DirectGdnPrefill<'a> {
    inputs: [&'a Tensor; 7],
    history_out: &'a Tensor,
    state_out: &'a Tensor,
    native: Rc<PreparedGdnDirect>,
}

impl PreparedProgram {
    /// Cold-binds the TMA path for a caller whose device and layer qualify for
    /// compensated dense FP8 prefill. An unsupported layout or TMA backend
    /// leaves the program untouched so the caller can record the ordinary path.
    pub(crate) fn bind_gdn_direct_prefill<'a>(
        &self,
        raw: &'a Tensor,
        weight: &'a Tensor,
        [ba, bias, gain]: [&'a Tensor; 3],
        [history, history_out]: [&'a Tensor; 2],
        [initial, state_out]: [&'a Tensor; 2],
    ) -> Result<Option<DirectGdnPrefill<'a>>> {
        if !super::super::supports_reference_convolution(raw, history, weight)
            || raw.dims() != [1, CHANNELS, TOKENS]
            || raw.stride()[1] != 1
            || raw.stride()[2] < CHANNELS
            || [history, history_out].iter().any(|x| {
                x.dims() != [1, CHANNELS, HISTORY]
                    || x.dtype() != DType::BF16
                    || !x.is_contiguous()
            })
            || ba.dims() != [1, TOKENS, 2 * HEADS]
            || ba.dtype() != DType::BF16
            || ba.stride()[2] != 1
            || ba.stride()[1] < 2 * HEADS
            || bias.dims() != [HEADS]
            || !matches!(bias.dtype(), DType::F32 | DType::BF16)
            || !bias.is_contiguous()
            || gain.dims() != [HEADS]
            || gain.dtype() != DType::F32
            || !gain.is_contiguous()
            || [initial, state_out].iter().any(|x| {
                x.dims() != [1, HEADS, HEAD_WIDTH, HEAD_WIDTH]
                    || x.dtype() != DType::F32
                    || !x.is_contiguous()
            })
        {
            return Ok(None);
        }
        let inputs = [raw, history, weight, ba, bias, gain, initial];
        if inputs
            .iter()
            .copied()
            .chain([history_out, state_out])
            .any(|x| !x.device().same_device(self.device()))
        {
            candle::bail!("direct GDN prefill requires one CUDA device")
        }
        let (Ok(raw_stride), Ok(gate_stride)) = (
            i64::try_from(raw.stride()[2]),
            i64::try_from(ba.stride()[1]),
        ) else {
            return Ok(None);
        };
        let stream = self.device().as_cuda_device()?.cuda_stream();
        stream
            .context()
            .bind_to_thread()
            .map_err(candle::Error::wrap)?;
        let (history_base, history_address) = view_addresses(history_out, &stream)?;
        let (state_base, state_address) = view_addresses(state_out, &stream)?;
        // Reject shared allocations even for disjoint views. The enqueue bridge
        // holds an exclusive output-storage guard while borrowing the inputs.
        if history_base == state_base {
            candle::bail!("direct GDN prefill output slots share storage")
        }
        for input in inputs {
            let (base, _) = view_addresses(input, &stream)?;
            if base == history_base || base == state_base {
                candle::bail!("direct GDN prefill input and output slots share storage")
            }
        }
        if !history_address.is_multiple_of(16) || !state_address.is_multiple_of(16) {
            return Ok(None);
        }
        // SAFETY: Checked CUDA storage covers the fixed FP32 state extent.
        // The two launch closures keep the bound destination on this stream.
        let native = unsafe {
            PreparedGdnDirect::new(
                state_address as *mut f32,
                raw_stride,
                gate_stride,
                bias.dtype() == DType::BF16,
            )
        }
        .map_err(candle::Error::wrap)?;
        Ok(native.map(|native| DirectGdnPrefill {
            inputs,
            history_out,
            state_out,
            native: Rc::new(native),
        }))
    }
}

impl DirectGdnPrefill<'_> {
    /// Writes the four raw rows for the next prefill or decode chunk. Visiting
    /// the ordinary four history slots preserves the bank's typed ordinals.
    pub(crate) fn record_history(&self, program: &mut PreparedProgram) -> Result<()> {
        for _ in 0..HISTORY {
            let _ = program.buffer((1, CHANNELS, 1))?;
        }
        let native = Rc::clone(&self.native);
        program.enqueue_into(
            self.history_out.clone(),
            &[self.inputs[0]],
            Box::new(move |p, target, d| {
                // SAFETY: Raw projections and retained history have checked
                // disjoint storage, strides and alignment on the owning stream.
                unsafe {
                    native.launch_history(
                        p[0] as *const _,
                        target as *mut _,
                        d.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(candle::Error::wrap)
            }),
        )?;
        Ok(())
    }

    /// Enqueues grouped preparation, coefficient construction and recurrence
    /// into the retained state destination and returns the readout view. The
    /// ordinary packed and workspace capacities are reserved so mixed-shape
    /// graphs can reuse the bank without moving any later typed slot.
    pub(crate) fn record_recurrence(
        self,
        program: &mut PreparedProgram,
    ) -> Result<Tensor> {
        let _ = program.buffer_dtype((1, TOKENS, HEADS, 386), DType::F32)?;
        let scratch = program
            .buffer_dtype(tau_cuda_kernels::gdn_block_output_words(), DType::F32)?;
        let [raw, history, weight, ba, bias, gain, initial] = self.inputs;
        let native = self.native;
        program.enqueue_into(
            self.state_out.clone(),
            &[raw, history, weight, ba, bias, gain, initial, &scratch],
            Box::new(move |p, state, d| {
                // SAFETY: The retained bank serializes this private workspace
                // on the program's stream. Binding checked operand extents and
                // the native launch validates distinct recurrent/scratch ranges.
                unsafe {
                    native.launch(
                        [
                            p[0] as _, p[1] as _, p[2] as _, p[3] as _, p[4] as _,
                            p[5] as _,
                        ],
                        p[6] as *const f32,
                        state as *mut f32,
                        p[7] as *mut f32,
                        d.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(candle::Error::wrap)
            }),
        )?;
        scratch
            .narrow(0, 0, TOKENS * HEADS * HEAD_WIDTH)?
            .reshape((1, TOKENS, HEADS, HEAD_WIDTH))
    }
}

/// Resolves the allocation and first view byte while binding direct prefill.
/// Check the last element of strided operands before passing them to native code.
fn view_addresses(tensor: &Tensor, stream: &CudaStream) -> Result<(u64, u64)> {
    let (storage, layout) = tensor.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        candle::bail!("direct GDN prefill requires CUDA storage")
    };
    let (capacity, base, _guard) = match tensor.dtype() {
        DType::BF16 => {
            let slice = storage.as_cuda_slice::<half::bf16>()?;
            let (base, guard) = slice.device_ptr(stream);
            (slice.len(), base, guard)
        }
        DType::F32 => {
            let slice = storage.as_cuda_slice::<f32>()?;
            let (base, guard) = slice.device_ptr(stream);
            (slice.len(), base, guard)
        }
        _ => candle::bail!("unsupported direct GDN prefill dtype"),
    };
    if prefill_storage_end(layout).is_none_or(|end| end > capacity) {
        candle::bail!("direct GDN prefill view exceeds CUDA storage")
    }
    Ok((
        base,
        base + (layout.start_offset() * tensor.dtype().size_in_bytes()) as u64,
    ))
}

#[cfg(test)]
mod tests {
    use super::super::BlockDecay;
    use super::*;
    use crate::components::{CapturedGraph, ProgramBuffers, ProgramResources};
    use candle::Var;

    fn exact(actual: &Tensor, expected: &Tensor) {
        assert_eq!(actual.dims(), expected.dims());
        let bits = |x: &Tensor| {
            x.to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(actual), bits(expected));
    }

    /// A packed plan reserves the exact bank used by the direct replay. The
    /// latter must preserve the next BF16/FP32 slots and publish state/history
    /// for each input update without changing the incoming state.
    #[test]
    fn direct_gdn_replays_state_and_history_from_sealed_bank() {
        // SAFETY: Both programs, input updates and CUDA replay use one private
        // serialized stream, and all captured tensors outlive the graph.
        let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
        let resources = ProgramResources::for_execution(&device).unwrap();
        let bank = ProgramBuffers::new(&device);
        let raw_storage =
            Var::zeros((1, TOKENS, CHANNELS + 16), DType::BF16, &device).unwrap();
        let raw = raw_storage
            .narrow(2, 8, CHANNELS)
            .unwrap()
            .transpose(1, 2)
            .unwrap();
        let bf16 = |x: f32, shape| {
            Tensor::full(x, shape, &device)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
        };
        let history = bf16(0.03125, (1, CHANNELS, HISTORY));
        let history_out = bf16(-1., (1, CHANNELS, HISTORY));
        let weight = bf16(0.125, (CHANNELS, 1, HISTORY));
        let ba = bf16(0.25, (1, TOKENS, 2 * HEADS));
        let bias = Tensor::full(-0.25f32, HEADS, &device).unwrap();
        let gain = Tensor::full(-0.125f32, HEADS, &device).unwrap();
        let state_shape = (1, HEADS, HEAD_WIDTH, HEAD_WIDTH);
        let initial = Var::zeros(state_shape, DType::F32, &device).unwrap();
        let state_out = Tensor::full(-1f32, state_shape, &device).unwrap();
        let gates = [&ba, &bias, &gain];
        let histories = [&history, &history_out];
        let bind = |program: &PreparedProgram| {
            program.bind_gdn_direct_prefill(
                &raw,
                &weight,
                gates,
                histories,
                [&initial, &state_out],
            )
        };
        let reference = |p: &mut PreparedProgram| {
            for slot in 0..HISTORY {
                p.materialize(&raw.narrow(2, TOKENS - HISTORY + slot, 1).unwrap())
                    .unwrap();
            }
            let _ = p.buffer((1, TOKENS, HEADS * HEAD_WIDTH)).unwrap();
            let packed = p
                .gdn_projected_gates(&raw, &history, &weight, gates, (16, HEADS), true)
                .unwrap();
            p.gdn_block_recurrence(
                &packed,
                &initial,
                BlockDecay::Projected {
                    ba: &ba,
                    bias: &bias,
                    gain: &gain,
                },
            )
            .unwrap()
        };
        let mut control = PreparedProgram::with_resources(resources.clone());
        assert!(
            control
                .bind_gdn_direct_prefill(
                    &raw,
                    &weight,
                    gates,
                    histories,
                    [&initial, &initial],
                )
                .is_err()
        );
        if bind(&control).unwrap().is_none() {
            // Older CUDA image or driver. Production keeps the packed path.
            return;
        }
        let tail = raw.narrow(2, 0, 17).unwrap();
        assert!(
            control
                .bind_gdn_direct_prefill(
                    &tail,
                    &weight,
                    gates,
                    histories,
                    [&initial, &state_out],
                )
                .unwrap()
                .is_none()
        );
        let (expected, expected_state) = reference(&mut control);

        let stream = device.as_cuda_device().unwrap().cuda_stream();
        let next_slots = |p: &PreparedProgram| {
            let bf16 = p.buffer(1).unwrap();
            let f32 = p.buffer_dtype(1, DType::F32).unwrap();
            [
                view_addresses(&bf16, &stream).unwrap(),
                view_addresses(&f32, &stream).unwrap(),
            ]
        };
        let mut planner =
            PreparedProgram::with_buffers(resources.clone(), bank.clone());
        let _ = reference(&mut planner);
        let reserved_slots = next_slots(&planner);
        let reserved_bytes = bank.borrow().tensor_bytes();
        drop(planner);
        bank.borrow_mut().rewind(false);
        let mut actual = PreparedProgram::with_buffers(resources, bank.clone());
        let direct = bind(&actual).unwrap().unwrap();
        direct.record_history(&mut actual).unwrap();
        let _ = actual.buffer((1, TOKENS, HEADS * HEAD_WIDTH)).unwrap();
        let actual_readout = direct.record_recurrence(&mut actual).unwrap();
        assert_eq!(next_slots(&actual), reserved_slots);
        assert_eq!(bank.borrow().tensor_bytes(), reserved_bytes);

        actual.run().unwrap();
        device.synchronize().unwrap();
        // SAFETY: The graph's prepared operations retain their input/output
        // slots. Each replay is synchronized before their contents change.
        let mut graph =
            unsafe { CapturedGraph::capture(&device, || actual.run()) }.unwrap();
        assert_eq!(graph.allocation_nodes().unwrap(), 0);
        for seed in [3, 7, 3] {
            let values = (0..TOKENS * (CHANNELS + 16))
                .map(|i| ((i * 17 + seed * 11) % 127) as f32 / 128. - 0.5)
                .collect::<Vec<_>>();
            raw_storage
                .set(
                    &Tensor::from_vec(values, raw_storage.shape(), &device)
                        .unwrap()
                        .to_dtype(DType::BF16)
                        .unwrap(),
                )
                .unwrap();
            let incoming =
                Tensor::full(seed as f32 / 512., state_shape, &device).unwrap();
            initial.set(&incoming).unwrap();
            control.run().unwrap();
            graph.replay().unwrap();
            graph.synchronize().unwrap();
            exact(&actual_readout, &expected);
            exact(&state_out, &expected_state);
            exact(
                &history_out,
                &raw.narrow(2, TOKENS - HISTORY, HISTORY).unwrap(),
            );
            exact(&initial, &incoming);
        }
    }
}
