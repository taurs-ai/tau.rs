//! Prepared GPU operation lists with explicit output/scratch ownership.
//! Decode allocates its fixed slots during construction. Prefill plans reserve
//! chunk/context capacities first, then bind live views without growing storage.
//! Run queues kernels/cuBLAS on the main stream and joins auxiliary decode work,
//! without tensor allocation or host readback. Model owners manage state and graphs.
use candle::backend::BackendStorage;
use candle::cuda_backend::cudarc::driver::CudaStream;
use candle::{
    CpuStorage, CudaStorage, DType, Device, InplaceOp1, Layout, Result, Storage,
    Tensor, op::BackpropOp,
};
use std::sync::Arc;
use std::{cell::RefCell, rc::Rc};
#[cfg(test)]
mod prefill_tests;
#[cfg(test)]
pub(in crate::components) mod test_support;
#[cfg(test)]
mod tests;

mod buffers;
mod elementwise;
pub(crate) use buffers::ProgramBuffers;
mod blas;
mod graph;
mod input;
pub(super) mod launch;
pub(in crate::components) use launch::{
    Enqueue, enqueue_eager, validate_disjoint_prefill_views,
};
mod matmul;
pub(in crate::components) use matmul::bf16_matrix_address;
pub(crate) use matmul::grouped_prefill_matmul;
mod prefill;
mod tensor;
pub(crate) use graph::PreparedExecution;
mod operation;
mod resources;
pub(super) use blas::PreparedBlas;
use operation::NativeOp;
pub(in crate::components) use operation::NativeOpKind;
pub(crate) use resources::ProgramResources;

type Operation = Box<dyn Fn() -> Result<()>>;

/// An ordered set of GPU operations for prepared decode and prefill.
/// Layer and complete-forward owners build a program by registering operations
/// such as projections, normalization, attention and expert execution. BF16 and
/// native FP8 layers use the same program interface with their own launchers.
///
/// Preparation separates buffer allocation and library setup from execution.
/// Each operation retains the inputs, weights, output slots and scratch it uses;
/// an earlier operation's output slot can feed a later operation directly. This
/// gives CUDA capture stable addresses and keeps every referenced allocation
/// alive. Recorded operations must enqueue into reserved device storage without
/// allocating GPU buffers or reading results back to the host during capture.
///
/// `run` queues operations in dependency order. Prepared GDN and full-attention
/// projections and routed MoE decode can fork and rejoin before output consumption.
/// Callers use `run` for warm-up, uncaptured execution and graph recording.
/// `PreparedExecution` retains the program alongside its captured graph; subsequent
/// replay executes the recorded GPU nodes without calling the Rust operation
/// loop. Inputs, FP8 activation scales and routing values are still recomputed
/// for each token/chunk, while their storage addresses remain fixed.
///
/// The layer/model owner manages token positions, cache reset/reseed, warm-up
/// state restoration and publication of logical KV lengths. Operations here do
/// update the actual KV/GDN buffers. The owner also serializes input writes and
/// output consumption before a later execution reuses those slots; sampling and
/// request scheduling stay outside the program. Prefill uses bounded buffer
/// banks shared only by serialized regions; model owners select complete-layer
/// or whole-chunk capture without changing the registered arithmetic.
pub(crate) struct PreparedProgram {
    /// Launch closures in dependency order, retaining their operands and slots.
    operations: Vec<Operation>,
    /// Stream-local library resources retained through execution and graph use.
    /// Layer programs share this owner to avoid a cuBLAS workspace per layer.
    resources: Rc<ProgramResources>,
    buffers: Option<Rc<RefCell<ProgramBuffers>>>,
    // Set on the subprogram that owns the auxiliary decode launches and slots.
    auxiliary_decode: Option<AuxiliaryDecodeBranch>,
    has_decode_fork: bool,
}

/// Holds the auxiliary stream's output and scratch allocations through replay.
/// GDN uses it for B/A and attention for K/V. FlashInfer MoE uses it for routed
/// experts, and native MoE uses it for the shared MLP.
/// `PreparedProgram` joins the main stream's last reads before wiping these slots
/// and releasing the branch.
struct AuxiliaryDecodeBranch {
    resources: Rc<resources::AuxiliaryDecodeResources>,
    buffers: RefCell<Vec<Tensor>>,
}

impl AuxiliaryDecodeBranch {
    fn clear_and_join(&self, main: &CudaStream) -> Result<()> {
        let stream = &self.resources.stream;
        stream.join(main).map_err(error)?;
        let clear = ClearAuxiliaryDecodeBuffer { stream };
        for buffer in self.buffers.borrow().iter() {
            buffer.inplace_op1(&clear)?;
        }
        stream.synchronize().map_err(error)?;
        main.join(stream).map_err(error)
    }
}

/// Clears the full CUDA slice held by an auxiliary decode buffer after retirement.
/// The branch passes only original allocation owners to this operation.
struct ClearAuxiliaryDecodeBuffer<'a> {
    stream: &'a Arc<CudaStream>,
}

impl InplaceOp1 for ClearAuxiliaryDecodeBuffer<'_> {
    fn name(&self) -> &'static str {
        "clear-auxiliary-decode-buffer"
    }

    fn cpu_fwd(&self, _: &mut CpuStorage, _: &Layout) -> Result<()> {
        candle::bail!("auxiliary decode teardown requires CUDA storage")
    }

    fn cuda_fwd(&self, storage: &mut CudaStorage, _: &Layout) -> Result<()> {
        match storage.dtype() {
            DType::BF16 => self
                .stream
                .memset_zeros(storage.as_cuda_slice_mut::<half::bf16>()?),
            DType::U8 => self.stream.memset_zeros(storage.as_cuda_slice_mut::<u8>()?),
            dtype => {
                candle::bail!("unsupported auxiliary decode buffer dtype {dtype:?}")
            }
        }
        .map_err(error)
    }
}

impl Drop for PreparedProgram {
    fn drop(&mut self) {
        let Some(auxiliary) = &self.auxiliary_decode else {
            return;
        };
        let cleared = self
            .resources
            .device
            .as_cuda_device()
            .and_then(|device| auxiliary.clear_and_join(&device.cuda_stream()));
        if let Err(error) = cleared {
            super::graph::exit_on_decode_teardown_failure(error);
        }
    }
}

impl PreparedProgram {
    /// Lets precision-specific builders validate placement before retaining an
    /// operation. Every slot and input must belong to this private stream/device.
    pub(in crate::components) fn device(&self) -> &Device {
        &self.resources.device
    }
    /// Resolves the cuBLAS handle and workspace dedicated to this program's stream.
    pub(super) fn prepared_blas(&mut self) -> Result<Rc<PreparedBlas>> {
        match &self.auxiliary_decode {
            Some(branch) => Ok(Rc::clone(&branch.resources.blas)),
            None => self.resources.blas(),
        }
    }

    /// Reserves main and auxiliary decode operation lists. Attention, GDN, and
    /// MoE share the auxiliary stream across separate, joined regions.
    pub(in crate::components) fn decode_branches(&mut self) -> Result<(Self, Self)> {
        let main = Self::with_resources(Rc::clone(&self.resources));
        let mut auxiliary = Self::with_resources(Rc::clone(&self.resources));
        auxiliary.auxiliary_decode = Some(AuxiliaryDecodeBranch {
            resources: self.resources.auxiliary_decode()?,
            buffers: RefCell::new(Vec::new()),
        });
        self.has_decode_fork = true;
        Ok((main, auxiliary))
    }

    /// Records independent BF16 decode work from one normalized input. GDN,
    /// full attention, and native MoE enqueue their main branch first. The
    /// parent can read both output slots after the auxiliary completion event.
    pub(in crate::components) fn prepare_decode_fork<T>(
        &mut self,
        main: impl FnOnce(&mut Self) -> Result<Tensor>,
        auxiliary: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<(Tensor, T)> {
        let (mut main_branch, mut auxiliary_branch) = self.decode_branches()?;
        let main = main(&mut main_branch)?;
        let auxiliary = auxiliary(&mut auxiliary_branch)?;
        let main_stream = main_branch.cuda_stream()?;
        let auxiliary_stream = auxiliary_branch.cuda_stream()?;
        let input_ready = main_stream.context().new_event(None).map_err(error)?;
        let auxiliary_done = main_stream.context().new_event(None).map_err(error)?;
        self.push(Box::new(move || {
            input_ready.record(&main_stream).map_err(error)?;
            main_branch.run()?;
            auxiliary_stream.wait(&input_ready).map_err(error)?;
            let auxiliary_result = auxiliary_branch.run();
            // Preserve the join if the auxiliary enqueue reports an error.
            auxiliary_done.record(&auxiliary_stream).map_err(error)?;
            main_stream.wait(&auxiliary_done).map_err(error)?;
            auxiliary_result
        }));
        Ok((main, auxiliary))
    }

    /// Resolves the stream used by this operation list before it is captured.
    pub(in crate::components) fn cuda_stream(&self) -> Result<Arc<CudaStream>> {
        match &self.auxiliary_decode {
            Some(branch) => Ok(Arc::clone(&branch.resources.stream)),
            None => Ok(self.device().as_cuda_device()?.cuda_stream()),
        }
    }

    /// Starts an empty operation list on a private CUDA stream. Event tracking
    /// must be disabled because the program explicitly orders its retained buffers.
    pub fn new(device: &Device) -> Result<Self> {
        Ok(Self::with_resources(ProgramResources::new(device)?))
    }

    /// Builds an independent operation list sharing the model's stream-local
    /// library workspace. Inputs/outputs and FP8 scratch remain program-owned.
    pub fn with_resources(resources: Rc<ProgramResources>) -> Self {
        Self {
            operations: Vec::new(),
            resources,
            buffers: None,
            auxiliary_decode: None,
            has_decode_fork: false,
        }
    }

    /// Records prefill operations against a previously budgeted tensor/scratch
    /// owner. Allocation is controlled by the owner's explicit planning phase.
    pub fn with_buffers(
        resources: Rc<ProgramResources>,
        buffers: Rc<RefCell<ProgramBuffers>>,
    ) -> Self {
        Self {
            operations: Vec::new(),
            resources,
            buffers: Some(buffers),
            auxiliary_decode: None,
            has_decode_fork: false,
        }
    }

    /// Reuses native scratch when rebuilding a prefill plan. Ordinary decode
    /// keeps its original independent workspace lifetime and constructor.
    pub(in crate::components) fn resource<T: 'static>(
        &self,
        create: impl FnOnce() -> Result<T>,
    ) -> Result<Rc<T>> {
        match &self.buffers {
            Some(buffers) => buffers.borrow_mut().resource(create),
            None => Ok(Rc::new(create()?)),
        }
    }

    /// Queues the prepared operations for warm-up, eager checks or graph capture.
    /// CUDA graph replay executes the recorded nodes without calling this loop.
    pub fn run(&self) -> Result<()> {
        for operation in &self.operations {
            operation()?;
        }
        Ok(())
    }

    /// Appends a launch closure that retains its inputs, output slots and state.
    pub fn push(&mut self, operation: Operation) {
        self.operations.push(operation);
    }

    /// Allocates a reusable BF16 output slot while building the program, before
    /// capture begins. Later operations can use the returned tensor as an input.
    pub fn buffer(&self, shape: impl Into<candle::Shape>) -> Result<Tensor> {
        self.buffer_dtype(shape, DType::BF16)
    }

    /// Reports whether prepared outputs draw from the reserved buffer bank.
    pub(in crate::components) fn has_buffer_bank(&self) -> bool {
        self.buffers.is_some()
    }

    /// Reserves activations or metadata with the stream that writes them.
    /// Prefill may suballocate from its previously budgeted arena.
    pub fn buffer_dtype(
        &self,
        shape: impl Into<candle::Shape>,
        dtype: DType,
    ) -> Result<Tensor> {
        let shape = Into::<candle::Shape>::into(shape);
        if let Some(auxiliary) = &self.auxiliary_decode {
            let device = self.device().as_cuda_device()?;
            let stream = &auxiliary.resources.stream;
            let elements = shape.elem_count();
            let storage = match dtype {
                DType::BF16 => {
                    let slot =
                        stream.alloc_zeros::<half::bf16>(elements).map_err(error)?;
                    CudaStorage::wrap_cuda_slice(slot, device.clone())
                }
                DType::U8 => {
                    let slot = stream.alloc_zeros::<u8>(elements).map_err(error)?;
                    CudaStorage::wrap_cuda_slice(slot, device.clone())
                }
                _ => {
                    candle::bail!(
                        "unsupported auxiliary decode workspace dtype {dtype:?}"
                    )
                }
            };
            let buffer = Tensor::from_storage(
                Storage::Cuda(storage),
                shape,
                BackpropOp::none(),
                false,
            );
            auxiliary.buffers.borrow_mut().push(buffer.clone());
            return Ok(buffer);
        }
        match &self.buffers {
            Some(buffers) => buffers.borrow_mut().tensor(shape, dtype),
            None => Tensor::zeros(shape, dtype, self.device()),
        }
    }

    /// Checks input storage and records a launch into the supplied output slot.
    /// Most inputs are BF16; metadata is U32 and attention scratch is FP32. The
    /// closure retains all tensors so their addresses survive capture and replay.
    pub(in crate::components) fn operation(
        &mut self,
        output: Tensor,
        inputs: &[&Tensor],
        kind: NativeOpKind,
    ) -> Result<Tensor> {
        let metadata_index = match kind {
            NativeOpKind::Elementwise { kind: 0 | 4, .. } => Some(1),
            #[cfg(test)]
            NativeOpKind::Rope { .. } => Some(3),
            NativeOpKind::AttentionPrepare { .. } => Some(9),
            NativeOpKind::Attention { .. } => Some(4),
            NativeOpKind::AttentionBf16Storage { .. } => Some(3),
            _ => None,
        };
        for (index, input) in inputs.iter().enumerate() {
            let dtype = if Some(index) == metadata_index {
                DType::U32
            } else if (matches!(kind, NativeOpKind::Attention { .. }) && index == 3)
                || (matches!(kind, NativeOpKind::AttentionPrepare { fp32_rope: 1, .. })
                    && matches!(index, 5 | 6))
            {
                DType::F32
            } else {
                DType::BF16
            };
            if !input.is_contiguous()
                || !input.device().same_device(self.device())
                || input.dtype() != dtype
                || (Some(index) == metadata_index
                    && !matches!(input.elem_count(), 2 | 3))
            {
                candle::bail!("invalid prepared decode input storage")
            }
        }
        let blas = if matches!(kind, NativeOpKind::Linear { .. }) {
            Some(self.prepared_blas()?)
        } else {
            None
        };
        let op = NativeOp {
            inputs: inputs.iter().map(|t| (*t).clone()).collect(),
            kind,
            blas,
            auxiliary_stream: self
                .auxiliary_decode
                .as_ref()
                .map(|branch| Arc::clone(&branch.resources.stream)),
        };
        let target = output.clone();
        self.push(Box::new(move || target.inplace_op1(&op)));
        Ok(output)
    }
}

/// Converts dimension/launch errors into the tensor runtime's error type.
pub(in crate::components) fn error(e: impl std::fmt::Display) -> candle::Error {
    candle::Error::Msg(e.to_string())
}

/// Updates the retained two-word U32 metadata slot before execution. Decode uses
/// `[token_id, position]`; prefill uses `[chunk_tokens, prefix_length]`. The copy
/// stays on the graph's stream, preserving addresses and ordering new values
/// before kernels read them.
pub(crate) fn write_metadata<const N: usize>(
    target: &Tensor,
    values: [u32; N],
) -> Result<()> {
    /// Host values for one immediate metadata update. write_metadata passes this
    /// adapter to the retained U32 slot before replay; cuda_fwd checks the fixed
    /// layout and copies the values on the model stream. The graph reads that slot
    /// later, so updating token/prefix values preserves every captured address.
    struct Write<const N: usize>([u32; N]);
    impl<const N: usize> InplaceOp1 for Write<N> {
        /// Identifies the in-place metadata update in tensor error diagnostics.
        fn name(&self) -> &'static str {
            "tau-decode-metadata"
        }
        /// Rejects CPU storage because these metadata belong to a CUDA graph.
        fn cpu_fwd(&self, _: &mut CpuStorage, _: &Layout) -> Result<()> {
            candle::bail!("CUDA-only")
        }
        /// Checks the metadata slot and copies the host values into its existing
        /// U32 storage, rather than allocating a replacement token tensor.
        fn cuda_fwd(&self, storage: &mut CudaStorage, layout: &Layout) -> Result<()> {
            if layout.shape().dims() != [N] || layout.start_offset() != 0 {
                candle::bail!("metadata shape mismatch")
            }
            storage
                .device
                .clone()
                .memcpy_htod(&self.0, storage.as_cuda_slice_mut::<u32>()?)
        }
    }
    target.inplace_op1(&Write(values))
}

#[cfg(test)]
mod precision_tests;
