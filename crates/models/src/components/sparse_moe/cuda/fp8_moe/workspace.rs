//! Bounded mutable FP8 intermediates; immutable expert banks live in the runner.
//! Prefill capacity follows the worst-case padded assignment count, while
//! decode holds exactly eight routes. Whole-layer scratch is reported in tests.

use super::*;
use candle::cuda_backend::cudarc::driver::CudaSlice;

/// Reusable GPU scratch for one layer's grouped FP8 routed-expert execution.
/// Fp8MoeRunner keeps separate instances for prefill and single-token decode,
/// behind phase-specific mutexes. Its launch_into method allocates or grows eager
/// scratch before enqueue; the prepared routed-region adapter reserves it before
/// capture. Prepared enqueues reject growth so captured addresses remain stable.
///
/// These buffers form one execution pipeline: routing chooses experts, dispatch
/// maps token/rank assignments to expert rows, projections and activation consume
/// those rows, and weighted down outputs return to canonical contribution slots.
/// Keeping them together gives every stage one consistent capacity and lifetime.
/// Growth builds a complete replacement before publishing it, so related buffers
/// cannot accidentally retain different capacities from different calls.
///
/// enqueue borrows all scratch pointers as one launch packet. Pointer guards and
/// the retained owner keep allocations alive for asynchronous stream execution;
/// the runner's mutex serializes submission/replacement and the stream orders GPU
/// reuse. Each launch rewrites its active extents and initializes prefill padding,
/// preventing shorter calls or changed routes from consuming previous work.
///
/// This is a logical ownership unit, not one contiguous device allocation. It
/// contains activation/dispatch scratch rather than weights or KV/GDN history.
/// Immutable expert banks stay in the runner, and input/logits/output allocations
/// remain caller-owned; later scratch reuse therefore cannot overwrite a retained
/// eager output. Keeping scratch separate also makes its memory cost measurable
/// per layer/phase and avoids allocating FP8 intermediates for BF16 execution.
#[derive(Debug)]
pub(super) struct Workspace {
    /// Allocated input-row budget, which may exceed the current short call's T.
    /// Decode reserves one token; the actual current T travels in the packet.
    pub tokens: usize,
    /// Expert-row budget: worst-case padded assignments for prefill, eight
    /// selected routes for decode. Every row-indexed intermediate fits this bound.
    pub capacity: usize,

    /// Encoded original token rows [tokens,H], shared by their selected experts.
    pub quantized_input: CudaSlice<u8>,
    /// FP32 dequantization scales [tokens,H/128] for those encoded input rows.
    pub input_scale: CudaSlice<f32>,
    /// Encoded activated expert rows [capacity,I]. Different experts produce
    /// different activations, so down-input values/scales are not shared by token.
    pub quantized_down: CudaSlice<u8>,
    /// FP32 scales [capacity,I/128], paired with each encoded activated expert row.
    pub activated_scale: CudaSlice<f32>,

    /// Per-token routing rows [tokens,16]: eight expert IDs followed by eight
    /// normalized FP32 weights. Decode consumes these small worklists directly.
    pub routes: CudaSlice<f32>,
    /// Prefill counts/cursors, invalid-route status and padded-row count. Decode
    /// uses only the status word; unused prefill metadata must not be consumed.
    pub meta: CudaSlice<i32>,
    /// Prefill's 257 prefix boundaries delimit the 256 experts' padded row ranges.
    pub offsets: CudaSlice<i32>,
    /// Prefill rows map back to token*8+rank. Padding uses the current assignment
    /// count as a sentinel, allowing kernels to mask it without host readback.
    pub slots: CudaSlice<i32>,
    /// Prefill's tile-to-expert worklist, one entry per 16-row tile. Decode skips
    /// this grouping structure and schedules its eight selected routes directly.
    pub tiles: CudaSlice<i32>,

    /// BF16 packed gate/up results [capacity,2I] at the established rounding point.
    pub projected: CudaSlice<bf16>,
    /// BF16 SiLU(gate)*up rows [capacity,I], ready for down-input quantization.
    pub activated: CudaSlice<bf16>,
    /// Weighted BF16 down outputs [tokens*8,H] in canonical token/rank order.
    /// Each valid slot has one writer; combine sums ranks in FP32 independently
    /// of expert scheduling, without floating-point scatter atomics.
    pub contributions: CudaSlice<bf16>,

    /// Test-only device headers and per-expert CTA counters prove actual execution
    /// rather than trusting a host-selected profile or a reference fallback.
    #[cfg(test)]
    pub receipts: CudaSlice<u32>,
    /// Test-only down accumulators before routing/BF16 rounding, used to localize
    /// numerical errors. Production scratch contains no corresponding FP32 buffer.
    #[cfg(test)]
    pub diagnostic_down: CudaSlice<f32>,
}

impl Workspace {
    /// Allocate one phase's exact checked capacity outside enqueue/capture.
    /// No buffer contains expanded expert weights; each is activation/metadata.
    pub fn new(
        device: &candle::CudaDevice,
        tokens: usize,
        h: usize,
        i: usize,
        decode: bool,
    ) -> Result<Self> {
        let capacity = if decode {
            8
        } else {
            tau_cuda_kernels::moe_prefill_capacity(tokens).ok_or_else(|| {
                candle::Error::Msg("FP8 MoE capacity overflow".to_owned())
            })?
        };
        let product = |a: usize, b: usize| {
            a.checked_mul(b)
                .filter(|n| i32::try_from(*n).is_ok())
                .ok_or_else(|| {
                    candle::Error::Msg("FP8 MoE workspace overflow".to_owned())
                })
        };
        let x = product(tokens, h)?;
        let up = product(capacity, 2 * i)?;
        let active = product(capacity, i)?;
        let contribution = product(product(tokens, 8)?, h)?;
        // SAFETY: The native composer initializes every active extent before
        // use; dispatch initializes padding and inactive tiles on every call.
        unsafe {
            Ok(Self {
                tokens,
                capacity,
                quantized_input: device.alloc::<u8>(x)?,
                input_scale: device.alloc::<f32>(x / 128)?,
                quantized_down: device.alloc::<u8>(active)?,
                activated_scale: device.alloc::<f32>(active / 128)?,
                routes: device.alloc::<f32>(tokens * 16)?,
                meta: device.alloc::<i32>(514)?,
                offsets: device.alloc::<i32>(257)?,
                slots: device.alloc::<i32>(capacity)?,
                tiles: device.alloc::<i32>(capacity.div_ceil(16))?,
                projected: device.alloc::<bf16>(up)?,
                activated: device.alloc::<bf16>(active)?,
                contributions: device.alloc::<bf16>(contribution)?,
                #[cfg(test)]
                receipts: device.alloc::<u32>(524)?,
                #[cfg(test)]
                diagnostic_down: device.alloc::<f32>(contribution)?,
            })
        }
    }

    /// Retain typed pointer guards through asynchronous submission. The caller
    /// supplies guarded input/weight pointers; this owner guards mutable scratch
    /// and the disjoint output. Prepared execution uses the same packet/kernel.
    pub fn enqueue(
        &mut self,
        device: &candle::CudaDevice,
        output: &mut CudaStorage,
        inputs: [u64; 6],
        dims: [usize; 3],
        kernel: Fp8MoeKernel,
        decode: bool,
    ) -> Result<()> {
        let stream = device.cuda_stream();
        let (qx, qxg) = self.quantized_input.device_ptr_mut(&stream);
        let (sx, sxg) = self.input_scale.device_ptr_mut(&stream);
        let (qa, qag) = self.quantized_down.device_ptr_mut(&stream);
        let (sa, sag) = self.activated_scale.device_ptr_mut(&stream);
        let (r, rg) = self.routes.device_ptr_mut(&stream);
        let (m, mg) = self.meta.device_ptr_mut(&stream);
        let (o, og) = self.offsets.device_ptr_mut(&stream);
        let (s, sg) = self.slots.device_ptr_mut(&stream);
        let (t, tg) = self.tiles.device_ptr_mut(&stream);
        let (p, pg) = self.projected.device_ptr_mut(&stream);
        let (a, ag) = self.activated.device_ptr_mut(&stream);
        let (c, cg) = self.contributions.device_ptr_mut(&stream);
        let (y, yg) = output.as_cuda_slice_mut::<bf16>()?.device_ptr_mut(&stream);
        #[cfg(test)]
        let (receipt, receipt_guard) = self.receipts.device_ptr_mut(&stream);
        #[cfg(test)]
        let (diagnostic, diagnostic_guard) =
            self.diagnostic_down.device_ptr_mut(&stream);
        #[cfg(not(test))]
        let receipt = 0u64;
        #[cfg(not(test))]
        let diagnostic = 0u64;
        let packet = tau_cuda_kernels::Fp8MoeLaunch {
            input: inputs[0] as *const _,
            logits: inputs[1] as *const _,
            gate_up: inputs[2] as *const _,
            down: inputs[3] as *const _,
            gate_scale: inputs[4] as *const _,
            down_scale: inputs[5] as *const _,
            quantized_input: qx as *mut _,
            input_scale: sx as *mut _,
            quantized_down: qa as *mut _,
            activated_scale: sa as *mut _,
            routes: r as *mut _,
            meta: m as *mut _,
            offsets: o as *mut _,
            slots: s as *mut _,
            tiles: t as *mut _,
            projected: p as *mut _,
            activated: a as *mut _,
            contributions: c as *mut _,
            output: y as *mut _,
            receipts: receipt as *mut _,
            diagnostic_down: diagnostic as *mut _,
            tokens: dims[0] as i32,
            hidden: dims[1] as i32,
            intermediate: dims[2] as i32,
            capacity: self.capacity as i32,
            tile_n: kernel as i32,
            decode: i32::from(decode),
        };
        // SAFETY: Checked typed views and disjoint allocations cover the packet's
        // documented capacities. All input and scratch guards survive enqueue.
        unsafe { tau_cuda_kernels::launch_fp8_moe(&packet, stream.cu_stream().cast()) }
            .map_err(candle::Error::wrap)?;
        drop((yg, cg, ag, pg, tg, sg, og, mg, rg, sag, qag, sxg, qxg));
        #[cfg(test)]
        drop(receipt_guard);
        #[cfg(test)]
        drop(diagnostic_guard);
        Ok(())
    }

    /// Account all test workspace bytes, including worst-case padding and
    /// diagnostic FP32 down/counter buffers. These debug totals are distinct
    /// from production residency, which the external memory run measures.
    #[cfg(test)]
    pub fn bytes(&self) -> usize {
        self.quantized_input.len()
            + self.quantized_down.len()
            + 4 * (self.input_scale.len()
                + self.activated_scale.len()
                + self.routes.len()
                + self.meta.len()
                + self.offsets.len()
                + self.slots.len()
                + self.tiles.len())
            + 2 * (self.projected.len()
                + self.activated.len()
                + self.contributions.len())
            + 4 * self.receipts.len()
            + 4 * self.diagnostic_down.len()
    }
}
