//! Shared prepared cuBLAS handle and owned scratch lifetime.
//!
//! Bind the stream before assigning workspace: later stream changes reset that
//! assignment. Prepared dense projections borrow this owner; routed experts
//! use their separate persistent tensor-core workspace.

use super::error;
use candle::cuda_backend::cudarc::{
    cublas,
    driver::{CudaSlice, CudaStream, DevicePtrMut},
};
use candle::{Device, Result};
use std::sync::Arc;

/// Each prepared cuBLAS handle retains this workspace on the model stream.
const BLAS_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;

/// Selects the reduction policy when creating a prepared BF16 GEMM handle.
/// The FP32 policy keeps split-K partials wide through their final reduction.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Bf16Reduction {
    Default,
    Fp32,
}

/// A retained cuBLAS context for prepared decode and prefill GEMMs. It owns a handle
/// bound to the model stream and a 32 MiB device workspace; projection weights,
/// activations and output slots remain with their recorded operations.
///
/// ProgramResources creates one lazily per reduction policy and shares it across layers.
/// NativeOp and prepared matmul closures retain it while issuing library GEMMs. During
/// capture those calls record GPU nodes referring to the stable workspace; the graph
/// owner manages capture/replay and keeps this context alive.
///
/// new selects the stream before assigning workspace because changing a cuBLAS stream
/// resets that assignment. All users serialize GEMMs on this stream, so one workspace
/// serves model depth. Concurrent streams require separate contexts. Graph owners wait
/// for outstanding work before releasing these resources; field order destroys the
/// handle before its scratch allocation.
pub(in crate::components::cuda) struct PreparedBlas {
    // Destroy the handle before releasing its workspace. The graph owner waits
    // for replay before dropping the program and these retained resources.
    pub(super) handle: cublas::CudaBlas,
    workspace: CudaSlice<u8>,
    clear_on_drop: bool,
}

impl PreparedBlas {
    /// Creates the stable cuBLAS context requested lazily by ProgramResources.
    /// It binds the model stream first, then allocates and assigns owned scratch
    /// before GEMM warmup/capture. This ordering preserves the workspace binding;
    /// the requested math mode is set before the first launch. Construction
    /// executes no model projection and records no graph.
    pub(super) fn new(device: &Device, reduction: Bf16Reduction) -> Result<Self> {
        Self::on_stream(device.as_cuda_device()?.cuda_stream(), reduction, false)
    }

    /// Binds a dedicated handle before the decode branch is warmed or captured.
    pub(super) fn on_stream(
        stream: Arc<CudaStream>,
        reduction: Bf16Reduction,
        clear_on_drop: bool,
    ) -> Result<Self> {
        let handle = cublas::CudaBlas::new(Arc::clone(&stream)).map_err(error)?;
        if reduction == Bf16Reduction::Fp32 {
            // SAFETY: This new handle belongs to the model stream and no
            // prepared operation can use it until construction succeeds.
            unsafe {
                cublas::sys::cublasSetMathMode(
                    *handle.handle(),
                    cublas::sys::cublasMath_t::CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION,
                )
                .result()
                .map_err(error)?;
            }
        }
        let mut workspace = stream
            .alloc_zeros::<u8>(BLAS_WORKSPACE_BYTES)
            .map_err(error)?;
        let (pointer, guard) = workspace.device_ptr_mut(&stream);
        // SAFETY: CUDA allocation supplies the required 256-byte alignment. The
        // handle retains this stream; its workspace remains owned until handle
        // teardown. All projections and graph replay use this one ordered stream.
        unsafe {
            cublas::sys::cublasSetWorkspace_v2(
                *handle.handle(),
                pointer as *mut core::ffi::c_void,
                BLAS_WORKSPACE_BYTES,
            )
            .result()
            .map_err(error)?;
        }
        drop(guard);
        Ok(Self {
            handle,
            workspace,
            clear_on_drop,
        })
    }
}

impl Drop for PreparedBlas {
    fn drop(&mut self) {
        if self.clear_on_drop {
            let stream = Arc::clone(self.workspace.stream());
            let cleared = stream
                .memset_zeros(&mut self.workspace)
                .and_then(|()| stream.synchronize());
            if let Err(error) = cleared {
                crate::components::cuda::graph::exit_on_decode_teardown_failure(error);
            }
        }
    }
}
