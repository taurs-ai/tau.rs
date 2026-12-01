//! TMA selection and launch binding for prefill probability/value products.

use crate::components::cuda::program::{bf16_matrix_address, error};
use crate::components::{PreparedProgram, ProgramResources};
use candle::{DType, Result, Tensor};

impl PreparedProgram {
    /// Records grouped FP8-model prefill's BF16 probability/value product.
    /// Long contexts use cuBLAS. An explicit TMA request requires its preset.
    pub(crate) fn grouped_prefill_pv(
        &mut self,
        p: &Tensor,
        v: &Tensor,
    ) -> Result<Tensor> {
        match self.register_prefill_pv_tma(p, v)? {
            Some(output) => Ok(output),
            None => self.grouped_matmul(p, v),
        }
    }

    /// Registers the BF16 probability/value tile for eager BF16 and prepared
    /// FP8 prefill. Binding validates both views before the program retains them
    /// and allocates a separate output. `None` selects grouped cuBLAS.
    fn register_prefill_pv_tma(
        &mut self,
        p: &Tensor,
        v: &Tensor,
    ) -> Result<Option<Tensor>> {
        match std::env::var("TAU_PREFILL_PV") {
            Ok(value) if value == "grouped" => return Ok(None),
            Ok(value) if value == "tma" => {}
            Err(std::env::VarError::NotPresent) => {
                // The TMA preset is a short-context operator. Long cache
                // reservations use grouped GEMM from the first span onward.
                let preset = &PREFILL_PV_TMA_PRESET;
                let (_, _, _, dim) = v.dims4()?;
                if p.dim(3)? > preset.max_live
                    || v.stride()[1]
                        .checked_div(dim)
                        .is_some_and(|capacity| capacity > preset.max_capacity)
                {
                    return Ok(None);
                }
            }
            value => {
                candle::bail!("TAU_PREFILL_PV must be tma or grouped, got {value:?}")
            }
        }
        let operation = prepared_pv_tma(p, v, self.device())?.ok_or_else(|| {
            candle::Error::Msg("selected prefill probability/value TMA profile is unavailable for this device and input; set TAU_PREFILL_PV=grouped to select cuBLAS explicitly".to_owned())
        })?;
        let context = self.buffer((1, p.dim(1)?, p.dim(2)?, v.dim(3)?))?;
        self.enqueue_into(
            context,
            &[p, v],
            Box::new(move |input, output, device| {
                // SAFETY: Binding checked both retained input views. This
                // slot is a separate packed BF16 output on the same stream.
                unsafe {
                    operation.launch(
                        input[0] as *const _,
                        input[1] as *const _,
                        output as *mut _,
                        device.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(candle::Error::wrap)
            }),
        )
        .map(Some)
    }
}

/// Holds the hardware and geometry qualified for dense prefill's BF16 PV.
/// Eager BF16 dispatch and FP8 graph preparation consult it before launch.
/// Prepared replay uses the retained tensors and descriptor directly.
struct PrefillPvTmaPreset {
    capability: (i32, i32),
    multiprocessors: i32,
    rows: usize,
    live_alignment: usize,
    max_live: usize,
    max_capacity: usize,
}

const PREFILL_PV_TMA_PRESET: PrefillPvTmaPreset = PrefillPvTmaPreset {
    capability: (12, 0),
    multiprocessors: 36,
    rows: 256,
    live_alignment: 256,
    max_live: 4096,
    max_capacity: 8192,
};

/// Resolves the BF16 probability and V cache views before launching PV.
/// The descriptor maps each live KV head with its physical capacity stride.
/// Callers use grouped pointer-table GEMM when an otherwise valid request falls
/// outside this preset, including the final incomplete chunk.
pub(in crate::components::gated_attention) fn prepared_pv_tma(
    p: &Tensor,
    v: &Tensor,
    device: &candle::Device,
) -> Result<Option<tau_cuda_kernels::PreparedPrefillPvTma>> {
    let preset = &PREFILL_PV_TMA_PRESET;
    // The native tensor-map ABI uses 16 query heads, four KV heads, and D256.
    let [1, 16, rows, live] = p.dims() else {
        return Ok(None);
    };
    let (rows, live) = (*rows, *live);
    if rows != preset.rows
        || live == 0
        || live > preset.max_live
        || !live.is_multiple_of(preset.live_alignment)
        || v.dims() != [1, 4, live, 256]
        || p.dtype() != DType::BF16
        || v.dtype() != DType::BF16
        || !device.is_cuda()
        || !p.device().same_device(device)
        || !v.device().same_device(device)
        || !p.is_contiguous()
        || v.stride()[2..] != [256, 1]
        || !v.stride()[1].is_multiple_of(256)
    {
        return Ok(None);
    }
    let capacity = v.stride()[1] / 256;
    if capacity < live || capacity > preset.max_capacity {
        return Ok(None);
    }
    let (Ok(rows), Ok(live), Ok(capacity)) = (
        i32::try_from(rows),
        i32::try_from(live),
        i32::try_from(capacity),
    ) else {
        return Ok(None);
    };

    use candle::cuda_backend::cudarc::driver::sys::CUdevice_attribute::{
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR as MAJOR,
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR as MINOR,
        CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT as SMS,
    };
    let stream = device.as_cuda_device()?.cuda_stream();
    let context = stream.context();
    if context.attribute(MAJOR).map_err(error)? != preset.capability.0
        || context.attribute(MINOR).map_err(error)? != preset.capability.1
        || context.attribute(SMS).map_err(error)? != preset.multiprocessors
    {
        return Ok(None);
    }
    context.bind_to_thread().map_err(error)?;
    let (p_addr, v_addr) = (
        bf16_matrix_address(p, &stream)?,
        bf16_matrix_address(v, &stream)?,
    );
    if (p_addr | v_addr) % 16 != 0 {
        return Ok(None);
    }
    // SAFETY: The device, extents, strides, and alignment have been checked.
    // The enclosing program owns both views through execution or graph replay.
    unsafe {
        tau_cuda_kernels::PreparedPrefillPvTma::prepare(
            v_addr as *const _,
            rows,
            live,
            capacity,
        )
    }
    .map_err(candle::Error::wrap)
}

/// Runs uncaptured BF16-model PV with the same calibrated TMA implementation
/// as prepared FP8-model PV. Other valid shapes use grouped GEMM on the
/// device's existing handle. The eager owner supplies the just-computed BF16
/// probabilities and a view of the live V prefix.
pub(crate) fn grouped_prefill_pv_eager(p: &Tensor, v: &Tensor) -> Result<Tensor> {
    let resources = ProgramResources::for_execution(p.device())?;
    let mut program = PreparedProgram::with_resources(resources);
    let output = match program.register_prefill_pv_tma(p, v)? {
        Some(output) => output,
        None => program.grouped_matmul_eager(p, v)?,
    };
    program.run()?;
    Ok(output)
}
