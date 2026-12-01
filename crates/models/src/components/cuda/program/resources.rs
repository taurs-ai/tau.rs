//! Stream-local library resources shared by prepared layer or full programs.
//! Operations retain this owner so capture/replay cannot outlive its workspace.

use super::blas::{Bf16Reduction, PreparedBlas};
use super::error;
use candle::{Device, Result, cuda_backend::cudarc::driver::CudaStream};
use std::sync::Arc;
use std::{cell::RefCell, rc::Rc};

/// The auxiliary decode stream and its cuBLAS handle and workspace. Prepared
/// GDN, full-attention, and MoE subprograms retain this owner across replay.
/// Each fork joins the main stream before later operations reuse its resources.
pub(super) struct AuxiliaryDecodeResources {
    pub(super) stream: Arc<CudaStream>,
    pub(super) blas: Rc<PreparedBlas>,
}

/// Library resources shared by prepared programs on one serialized CUDA stream. The
/// device identifies that stream. Each cuBLAS owner retains its handle and workspace
/// independently of per-operation inputs, outputs and prefix geometry.
///
/// PreparedProgram constructors retain this owner, and prepared graph owners retain
/// their programs. Builders create each handle lazily. BF16 FlashInfer prefill B/A
/// projections share the FP32-reduction handle across layers and prefix plans. The
/// remaining prepared GEMMs use the standard handle. Native FP8 and expert launchers
/// retain their own component scratch.
///
/// new requires the private capture-device policy up front; for_execution also permits
/// tracked uncaptured execution and leaves capture eligibility to the caller. The
/// handle/workspace serve both prefill and decode through ordered use. blas_identity
/// exposes ownership only to lifecycle tests.
pub(crate) struct ProgramResources {
    pub(super) device: Device,
    blas: RefCell<Option<Rc<PreparedBlas>>>,
    fp32_reduction_blas: RefCell<Option<Rc<PreparedBlas>>>,
    auxiliary_decode: RefCell<Option<Rc<AuxiliaryDecodeResources>>>,
}

impl std::fmt::Debug for ProgramResources {
    /// Reports resource readiness without exposing library handles or storage.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProgramResources")
            .field("blas_ready", &self.blas.borrow().is_some())
            .field(
                "fp32_reduction_blas_ready",
                &self.fp32_reduction_blas.borrow().is_some(),
            )
            .finish_non_exhaustive()
    }
}

impl ProgramResources {
    /// Validates stream ownership before any program can allocate or advance
    /// model state. Event tracking must be disabled before loading its tensors.
    pub fn new(device: &Device) -> Result<Rc<Self>> {
        if device.as_cuda_device()?.is_event_tracking() {
            candle::bail!("prepared decode requires a private capture device")
        }
        Self::for_execution(device)
    }

    /// Creates resources on the model's serialized stream without requiring
    /// capture. Tracked devices are legal here; graph capture separately requires
    /// tracking disabled before model allocation. Decode/prefill owners select
    /// execution policy without exposing this workspace to other streams.
    pub(crate) fn for_execution(device: &Device) -> Result<Rc<Self>> {
        device.as_cuda_device()?;
        Ok(Rc::new(Self {
            device: device.clone(),
            blas: RefCell::new(None),
            fp32_reduction_blas: RefCell::new(None),
            auxiliary_decode: RefCell::new(None),
        }))
    }

    /// Resolves the standard prepared GEMM handle during program construction.
    pub(super) fn blas(&self) -> Result<Rc<PreparedBlas>> {
        self.blas_with_reduction(Bf16Reduction::Default)
    }

    /// Creates the auxiliary stream once, before a decode plan records any work.
    pub(super) fn auxiliary_decode(&self) -> Result<Rc<AuxiliaryDecodeResources>> {
        let mut slot = self.auxiliary_decode.borrow_mut();
        if let Some(ready) = slot.as_ref() {
            return Ok(Rc::clone(ready));
        }
        let device = self.device.as_cuda_device()?;
        let stream = device.cuda_stream().context().new_stream().map_err(error)?;
        let blas = Rc::new(PreparedBlas::on_stream(
            Arc::clone(&stream),
            Bf16Reduction::Default,
            true,
        )?);
        // Finish initialization on the new stream before capture can include it.
        stream.synchronize().map_err(error)?;
        let resources = Rc::new(AuxiliaryDecodeResources { stream, blas });
        *slot = Some(Rc::clone(&resources));
        Ok(resources)
    }

    /// Reuses a handle with the requested reduction policy on this stream.
    pub(super) fn blas_with_reduction(
        &self,
        reduction: Bf16Reduction,
    ) -> Result<Rc<PreparedBlas>> {
        let slot = match reduction {
            Bf16Reduction::Default => &self.blas,
            Bf16Reduction::Fp32 => &self.fp32_reduction_blas,
        };
        let mut blas = slot.borrow_mut();
        if blas.is_none() {
            *blas = Some(Rc::new(PreparedBlas::new(&self.device, reduction)?));
        }
        Ok(Rc::clone(blas.as_ref().unwrap()))
    }

    /// Lets lifecycle tests prove that model depth retains one library owner.
    #[cfg(test)]
    pub(crate) fn blas_identity(&self) -> Option<usize> {
        self.blas.borrow().as_ref().map(|b| Rc::as_ptr(b) as usize)
    }
}
