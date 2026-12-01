//! Allocation-free enqueue into caller-owned tensor views for prepared prefill.
//! Builders validate operation geometry; this bridge retains storage and guards.

use super::PreparedProgram;
use candle::backend::BackendStorage;
use candle::cuda_backend::cudarc::driver::{CudaStream, DevicePtr, DevicePtrMut};
use candle::{CpuStorage, CudaDevice, CudaStorage, DType, InplaceOp1, Layout};
use candle::{Result, Storage, Tensor};
use half::bf16;
use std::sync::Arc;

pub(in crate::components) type Enqueue =
    Box<dyn Fn(&[u64], u64, &CudaDevice) -> Result<()>>;

/// One prepared tensor operation within a PreparedProgram, primarily used by
/// prefill tensor/view arithmetic. It retains input tensors and an enqueue closure
/// owning any additional scratch, immutable layout words and launch parameters.
/// That closure can issue the GPU calls needed for this operation; the enclosing
/// program separately retains its destination and orders it with other operations.
///
/// PreparedProgram::enqueue_into constructs this adapter once while registering work.
/// Its InplaceOp1::cuda_fwd resolves current storage/views into guarded byte addresses
/// and queues the closure into the existing output allocation. name labels failures and
/// cpu_fwd rejects an implicit CPU fallback. Warmup and capture call the same adapter;
/// graph replay directly executes the recorded GPU nodes.
struct PreparedTensorOp {
    inputs: Vec<Tensor>,
    enqueue: Enqueue,
    auxiliary_stream: Option<Arc<CudaStream>>,
}

impl PreparedProgram {
    /// Appends an already validated native enqueue. The closure must retain all
    /// additional buffers, enqueue on this device's stream, and never allocate
    /// GPU storage or read data back while running. Copy/view operations preserve
    /// offsets; the owning model handles state publication outside the program.
    pub(in crate::components) fn enqueue_into(
        &mut self,
        output: Tensor,
        inputs: &[&Tensor],
        enqueue: Enqueue,
    ) -> Result<Tensor> {
        if !output.device().same_device(self.device())
            || inputs
                .iter()
                .any(|t| !t.device().same_device(self.device()))
        {
            candle::bail!("prepared operation device mismatch")
        }
        let operation = PreparedTensorOp {
            inputs: inputs.iter().map(|t| (*t).clone()).collect(),
            enqueue,
            auxiliary_stream: self
                .auxiliary_decode
                .as_ref()
                .map(|branch| Arc::clone(&branch.resources.stream)),
        };
        let target = output.clone();
        self.push(Box::new(move || target.inplace_op1(&operation)));
        Ok(output)
    }
}

/// Executes the same checked CUDA pointer adapter without retaining a program
/// or requiring a capture device. Storage guards keep each allocation ordered.
pub(in crate::components) fn enqueue_eager(
    output: Tensor,
    inputs: &[&Tensor],
    enqueue: Enqueue,
) -> Result<Tensor> {
    let operation = PreparedTensorOp {
        inputs: inputs.iter().map(|t| (*t).clone()).collect(),
        enqueue,
        auxiliary_stream: None,
    };
    output.inplace_op1(&operation)?;
    Ok(output)
}

impl InplaceOp1 for PreparedTensorOp {
    /// Names failures at the prepared prefill storage/launch boundary.
    fn name(&self) -> &'static str {
        "tau-prepared-prefill"
    }

    /// Native preparation has no implicit CPU fallback.
    fn cpu_fwd(&self, _: &mut CpuStorage, _: &Layout) -> Result<()> {
        candle::bail!("prepared tensor operations require CUDA")
    }

    /// Keeps input/output access guards live until the asynchronous enqueue is
    /// submitted. Static layouts are checked before converting offsets to bytes.
    fn cuda_fwd(&self, output: &mut CudaStorage, layout: &Layout) -> Result<()> {
        let device = output.device.clone();
        let stream = self
            .auxiliary_stream
            .clone()
            .unwrap_or_else(|| device.cuda_stream());
        let held = self
            .inputs
            .iter()
            .map(Tensor::storage_and_layout)
            .collect::<Vec<_>>();
        let pointers = held
            .iter()
            .map(|(storage, view)| {
                let Storage::Cuda(storage) = &**storage else {
                    candle::bail!("prepared inputs must use CUDA")
                };
                if storage.device.id() != device.id() {
                    candle::bail!("prepared input changed device")
                }
                let (pointer, guard) = match storage.dtype() {
                    DType::BF16 => storage.as_cuda_slice::<bf16>()?.device_ptr(&stream),
                    DType::F32 => storage.as_cuda_slice::<f32>()?.device_ptr(&stream),
                    DType::U32 => storage.as_cuda_slice::<u32>()?.device_ptr(&stream),
                    DType::U8 => storage.as_cuda_slice::<u8>()?.device_ptr(&stream),
                    _ => candle::bail!("unsupported prepared input dtype"),
                };
                Ok((
                    pointer
                        + (view.start_offset() * storage.dtype().size_in_bytes())
                            as u64,
                    guard,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let dtype = output.dtype();
        let (pointer, guard) = match dtype {
            DType::BF16 => output.as_cuda_slice_mut::<bf16>()?.device_ptr_mut(&stream),
            DType::F32 => output.as_cuda_slice_mut::<f32>()?.device_ptr_mut(&stream),
            DType::U32 => output.as_cuda_slice_mut::<u32>()?.device_ptr_mut(&stream),
            DType::U8 => output.as_cuda_slice_mut::<u8>()?.device_ptr_mut(&stream),
            _ => candle::bail!("unsupported prepared output dtype"),
        };
        let output = pointer + (layout.start_offset() * dtype.size_in_bytes()) as u64;
        let inputs = pointers.iter().map(|p| p.0).collect::<Vec<_>>();
        (self.enqueue)(&inputs, output, &device)?;
        drop(guard);
        drop(pointers);
        Ok(())
    }
}

/// Checks the full strided address range before publishing into retained
/// storage. Disallow shared allocations because the enqueue owns an exclusive
/// write guard on the output and read guards on each input.
pub(in crate::components) fn validate_disjoint_prefill_views(
    output: &Tensor,
    inputs: &[&Tensor],
) -> Result<()> {
    fn storage_identity(tensor: &Tensor) -> Result<*const Storage> {
        let (owner, layout) = tensor.storage_and_layout();
        let Storage::Cuda(storage) = &*owner else {
            candle::bail!("bound prefill requires CUDA storage")
        };
        let end = layout.start_offset().checked_add(1).and_then(|start| {
            layout.shape().dims().iter().zip(layout.stride()).try_fold(
                start,
                |end, (&dim, &stride)| {
                    end.checked_add(dim.checked_sub(1)?.checked_mul(stride)?)
                },
            )
        });
        let len = match storage.dtype() {
            DType::BF16 => storage.as_cuda_slice::<bf16>()?.len(),
            DType::F32 => storage.as_cuda_slice::<f32>()?.len(),
            _ => candle::bail!("bound prefill requires BF16 or FP32 storage"),
        };
        if end.is_none_or(|end| end > len) {
            candle::bail!("bound prefill view exceeds storage")
        }
        Ok(std::ptr::from_ref(&*owner))
    }

    let output = storage_identity(output)?;
    for input in inputs {
        if std::ptr::eq(storage_identity(input)?, output) {
            candle::bail!("bound prefill input aliases output storage")
        }
    }
    Ok(())
}
