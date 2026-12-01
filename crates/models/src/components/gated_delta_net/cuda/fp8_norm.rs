//! Fused gated norm and activation quantization for the FP8 GDN output projection.

use crate::components::linear::prepare_prefill_gdn;
use crate::components::{Linear, PreparedProgram};
use candle::cuda_backend::cudarc::driver::{CudaStream, DevicePtr};
use candle::{DType, Result, Storage, Tensor};
use half::bf16;

const GDN_TOKENS: usize = 256;
const GDN_HEADS: usize = 32;
const GDN_HEAD_WIDTH: usize = 128;
pub(in crate::components) const GDN_WIDTH: usize = GDN_HEADS * GDN_HEAD_WIDTH;
const GDN_Z_STRIDE: usize = 3 * GDN_WIDTH;

/// The GDN output projection's fused producer retains the packed Z slice and
/// learned gain so their addresses survive warm-up, capture and replay. The
/// GDN builder checks them before choosing the full-chunk path. Once recurrence
/// is recorded, prepare consumes the producer and binds the compact FP32 readout.
pub(in crate::components) struct PrefillGdnQuantization {
    gate: Tensor,
    gain: Tensor,
    epsilon: f32,
}

impl PrefillGdnQuantization {
    /// Selects the measured dense C256 layout. The caller checks block-prefill
    /// policy and keeps ordinary materialization available for other layouts.
    pub(in crate::components) fn new(
        layer: &Linear,
        gate: &Tensor,
        gain: &Tensor,
        epsilon: f64,
    ) -> Option<Self> {
        let epsilon = epsilon as f32;
        if !layer.is_fp8()
            || layer.weight().dims() != [2560, GDN_WIDTH]
            || !layer.supports_prepared_weights()
            || !layer.weight().device().same_device(gate.device())
            || !gain.device().same_device(gate.device())
            || gate.dims() != [1, GDN_TOKENS, GDN_WIDTH]
            || gate.stride()[1..] != [GDN_Z_STRIDE, 1]
            || gate.dtype() != DType::BF16
            || gain.dims() != [GDN_HEAD_WIDTH]
            || !epsilon.is_finite()
            || epsilon <= 0.0
        {
            return None;
        }
        let (zs, zl) = gate.storage_and_layout();
        let (gs, gl) = gain.storage_and_layout();
        let (Storage::Cuda(zs), Storage::Cuda(gs)) = (&*zs, &*gs) else {
            return None;
        };
        let end = zl
            .start_offset()
            .checked_add((GDN_TOKENS - 1) * GDN_Z_STRIDE + GDN_WIDTH)?;
        let gain_capacity = match gain.dtype() {
            DType::BF16 => gs.as_cuda_slice::<bf16>().ok()?.len(),
            DType::F32 => gs.as_cuda_slice::<f32>().ok()?.len(),
            _ => return None,
        };
        if end > zs.as_cuda_slice::<bf16>().ok()?.len()
            || gl.contiguous_offsets()?.1 > gain_capacity
        {
            return None;
        }
        Some(Self {
            gate: gate.clone(),
            gain: gain.clone(),
            epsilon,
        })
    }

    /// Records the GDN output projection with its checked packed gate and
    /// compact recurrence readout. Reserve the ordinary norm output's BF16 slot
    /// so tail plans can reuse the same typed ordinal and capacity.
    pub(in crate::components) fn prepare(
        self,
        program: &mut PreparedProgram,
        layer: &Linear,
        readout: &Tensor,
    ) -> Result<Tensor> {
        if readout.dims() != [1, GDN_TOKENS, GDN_HEADS, GDN_HEAD_WIDTH]
            || readout.dtype() != DType::F32
            || !readout.is_contiguous()
            || !readout.device().same_device(self.gate.device())
        {
            candle::bail!("unsupported fused GDN readout storage")
        }
        let _ = program.buffer(readout.shape().clone())?;
        prepare_prefill_gdn(program, layer, readout, self)
    }

    /// Writes the prepared projection's E4M3 bytes and FP32 group scales. The
    /// caller guards the readout and both outputs until this launch is queued.
    pub(in crate::components) fn enqueue(
        &self,
        stream: &CudaStream,
        input: u64,
        quantized: u64,
        scales: u64,
    ) -> Result<()> {
        let (zs, zl) = self.gate.storage_and_layout();
        let (gs, gl) = self.gain.storage_and_layout();
        let (Storage::Cuda(zs), Storage::Cuda(gs)) = (&*zs, &*gs) else {
            candle::bail!("fused GDN quantization requires CUDA operands")
        };
        let (zp, _z) = zs.as_cuda_slice::<bf16>()?.device_ptr(stream);
        let bf16_gain = self.gain.dtype() == DType::BF16;
        let (gp, _g) = if bf16_gain {
            gs.as_cuda_slice::<bf16>()?.device_ptr(stream)
        } else {
            gs.as_cuda_slice::<f32>()?.device_ptr(stream)
        };
        // SAFETY: Preparation checked the fixed layouts and complete spans on
        // one device. The producer and projection retain these guarded slots.
        unsafe {
            tau_cuda_kernels::launch_gdn_prefill_strided_norm_quant(
                input as *const f32,
                (zp + (zl.start_offset() * self.gate.dtype().size_in_bytes()) as u64)
                    as *const _,
                (gp + (gl.start_offset() * self.gain.dtype().size_in_bytes()) as u64)
                    as *const _,
                quantized as *mut u8,
                scales as *mut f32,
                (GDN_TOKENS * GDN_HEADS) as i32,
                self.epsilon,
                i32::from(bf16_gain),
                stream.cu_stream().cast(),
            )
        }
        .map_err(candle::Error::wrap)
    }
}
