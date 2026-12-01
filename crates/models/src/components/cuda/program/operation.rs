//! Typed execution of prepared operations into preallocated output slots.
use super::{PreparedBlas, error};
use crate::components::linear::cuda::enqueue_prepared_linear;
use crate::components::mlp::cuda::enqueue_silu_and_mul;
use crate::components::rms_norm::cuda::enqueue_centered_rms_norm;
use candle::backend::BackendStorage;
use candle::cuda_backend::cudarc::driver::{CudaStream, DevicePtr, DevicePtrMut};
use candle::{
    CpuStorage, CudaStorage, DType, InplaceOp1, Layout, Result, Storage, Tensor,
};
use core::ffi::c_void;
use half::bf16;
use std::rc::Rc;
use tau_cuda_kernels::{SiluAndMulBf16Prefill, SiluAndMulDType};

/// Selects a native operation and retains its fixed geometry and numerical policy.
/// PreparedProgram builders validate these parameters when reserving output slots;
/// NativeOp::cuda_fwd later uses them to dispatch into those slots during warm-up,
/// prepared execution or graph capture. Captured replay runs the resulting GPU
/// nodes directly. Tensor ownership stays in NativeOp and the enclosing program.
pub(in crate::components) enum NativeOpKind {
    /// Single-token grouped-query attention with the FP8 model's BF16 intermediate
    /// storage boundaries for QK dot scores, scaled scores and probabilities. Reads
    /// the live KV prefix selected by metadata and writes a BF16 context vector;
    /// this policy keeps prepared decode aligned with eager FP8-model attention.
    AttentionBf16Storage {
        heads: i32,
        kv_heads: i32,
        dim: i32,
        capacity: i32,
        transposed: i32,
    },
    /// Bias-free BF16 projection for one decode token, using the eager cuBLAS
    /// entrypoint and arithmetic policy with a retained workspace and output.
    /// `m` is the output width and `k` is the input width; FP8 projections and
    /// multi-token prefill GEMMs are registered through separate launch builders.
    Linear { m: i32, k: i32 },
    /// Centered RMS normalization across each token row in prefill or decode.
    /// Normalizes in FP32, applies the learned `1 + weight` scale, and stores BF16
    /// output using the retained row width and stabilization epsilon.
    Norm { rows: i32, width: i32, epsilon: f32 },
    /// Gated MLP activation for prefill or decode: splits each packed gate/up row,
    /// computes SiLU(gate) * up, and writes a BF16 row of `width` elements. The
    /// packed projection and subsequent down projection remain separate steps.
    Silu {
        rows: i32,
        width: i32,
        prefill_vector: Option<SiluAndMulBf16Prefill>,
    },
    /// Small decode operation selected by the native kernel's integer code:
    /// 0 embeds the current token, 1 adds residuals, 2 extracts packed queries,
    /// 3 applies a packed attention gate with BF16 sigmoid/product rounding,
    /// 4 appends one KV token, and 5 applies a scalar gate with BF16 rounding.
    /// Codes 6 and 7 use FP32 sigmoid/product with one BF16 store, taking the gate
    /// from a packed query/gate row or a separate vector, respectively. Embedding
    /// and KV append read changing token/position values from retained metadata.
    Elementwise {
        kind: i32,
        n: i32,
        width: i32,
        capacity: i32,
        transposed: i32,
    },
    #[cfg(test)]
    /// Standalone partial rotary position embedding for single-token tests.
    /// Reads the current position from metadata, rotates the leading `rotary`
    /// dimensions of each head, and copies the rest. Production decode uses the
    /// fused AttentionPrepare operation instead.
    Rope { n: i32, dim: i32, rotary: i32 },
    /// Fused single-token attention setup: extracts queries from packed query/gate
    /// rows, normalizes Q/K, applies partial RoPE, and appends K/V to retained cache
    /// slots at the metadata position. Produces normalized/rotated BF16 queries
    /// for the attention step; `fp32_rope` identifies the retained table dtype.
    AttentionPrepare {
        heads: i32,
        kv_heads: i32,
        dim: i32,
        capacity: i32,
        rotary: i32,
        layout: tau_cuda_kernels::DecodeKvLayout,
        fp32_rope: i32,
        query_epsilon: f32,
        key_epsilon: f32,
    },
    /// Single-token grouped-query attention using tiled FP32 score/softmax
    /// accumulation and retained FP32 partial-result scratch. Metadata limits KV
    /// reads to the live prefix, and a combine kernel merges multiple tiles.
    /// `bf16_products` selects BF16 rounding of unnormalized probability products;
    /// output is BF16. AttentionBf16Storage preserves the FP8 model's additional
    /// intermediate rounding boundaries through a separate implementation.
    Attention {
        heads: i32,
        kv_heads: i32,
        dim: i32,
        capacity: i32,
        transposed: i32,
        block_size: i32,
        bf16_products: i32,
    },
}

/// A retained native operation in a prepared decode or prefill program. It owns the
/// tensors needed by its inputs/state/scratch, checked geometry and numerical
/// parameters in NativeOpKind, and an optional shared cuBLAS context for
/// library-backed projections. The enclosing program retains its destination slot.
///
/// PreparedProgram builders create this once after choosing a supported native path.
/// InplaceOp1::cuda_fwd resolves view offsets with live pointer guards, then dispatches
/// the selected CUDA kernel or cuBLAS call into that destination. name provides
/// diagnostic identity and cpu_fwd rejects unsupported CPU execution. No device
/// allocation or result readback belongs to this enqueue boundary.
pub(super) struct NativeOp {
    pub(super) inputs: Vec<Tensor>,
    pub(super) kind: NativeOpKind,
    pub(super) blas: Option<Rc<PreparedBlas>>,
    pub(super) auxiliary_stream: Option<std::sync::Arc<CudaStream>>,
}

impl InplaceOp1 for NativeOp {
    /// Identifies prepared launches in the tensor runtime's error diagnostics.
    fn name(&self) -> &'static str {
        "tau-prepared-native-operation"
    }
    /// Rejects CPU storage; the recorded operations require native CUDA launches.
    fn cpu_fwd(&self, _: &mut CpuStorage, _: &Layout) -> Result<()> {
        candle::bail!("prepared decode is CUDA-only")
    }

    /// Resolves retained tensor views to device pointers and queues the selected
    /// native kernel or cuBLAS projection into the existing output slot. Pointer
    /// offsets preserve views; the private stream orders output and scratch writes.
    fn cuda_fwd(&self, output: &mut CudaStorage, layout: &Layout) -> Result<()> {
        let device = output.device.clone();
        let stream = self
            .auxiliary_stream
            .clone()
            .unwrap_or_else(|| device.cuda_stream());
        let inputs = self
            .inputs
            .iter()
            .map(Tensor::storage_and_layout)
            .collect::<Vec<_>>();
        // Allocations predate execution. Captured use requires tracking disabled;
        // uncaptured use retains pointer guards through enqueue for tracked devices.
        // Owners retain every tensor and order output reads after the producing
        // stream, including the explicit join for auxiliary decode launches.
        // Attention also owns its fourth retained tensor as mutable FP32 scratch;
        // both tile and combine kernels use it only on this serialized stream.
        // Attention preparation similarly writes its retained K/V cache inputs.
        // These buffers are exclusively owned, disjoint, and used on this same
        // private stream; no other device operation can observe a partial append.
        let pointers = inputs
            .iter()
            .map(|(storage, layout)| {
                let Storage::Cuda(storage) = &**storage else {
                    candle::bail!("expected CUDA storage")
                };
                if storage.device.id() != device.id() {
                    candle::bail!("prepared device mismatch")
                }
                let offset = layout.start_offset();
                let (pointer, guard) = match storage.dtype() {
                    DType::BF16 => storage.as_cuda_slice::<bf16>()?.device_ptr(&stream),
                    DType::F32 => storage.as_cuda_slice::<f32>()?.device_ptr(&stream),
                    DType::U32 => storage.as_cuda_slice::<u32>()?.device_ptr(&stream),
                    _ => candle::bail!("prepared dtype mismatch"),
                };
                Ok((
                    pointer + (offset * storage.dtype().size_in_bytes()) as u64,
                    guard,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let (out, guard) = output.as_cuda_slice_mut::<bf16>()?.device_ptr_mut(&stream);
        let out = (out + (layout.start_offset() * 2) as u64) as *mut c_void;
        let p = |i: usize| pointers[i].0 as *const c_void;
        let meta = || pointers.last().unwrap().0 as *const u32;
        let cuda_stream = stream.cu_stream() as *mut c_void;
        // SAFETY: Builders validate device/dtype/shape contracts and retain every
        // input/output allocation. Metadata is validated before each real replay.
        unsafe {
            match self.kind {
                NativeOpKind::AttentionBf16Storage {
                    heads,
                    kv_heads,
                    dim,
                    capacity,
                    transposed,
                } => {
                    tau_cuda_kernels::launch_attention_bf16_storage(
                        p(0),
                        p(1),
                        p(2),
                        out,
                        meta(),
                        heads,
                        kv_heads,
                        dim,
                        capacity,
                        transposed,
                        cuda_stream,
                    )
                    .map_err(error)?;
                }
                NativeOpKind::Linear { m, k } => {
                    let blas = self.blas.as_ref().ok_or_else(|| {
                        error("prepared projection has no owned cuBLAS workspace")
                    })?;
                    enqueue_prepared_linear(&blas.handle, p(0), p(1), out, m, k)?;
                }
                NativeOpKind::Norm {
                    rows,
                    width,
                    epsilon,
                } => {
                    enqueue_centered_rms_norm(
                        p(0),
                        p(1),
                        out,
                        rows,
                        width,
                        epsilon,
                        cuda_stream,
                    )
                    .map_err(error)?;
                }
                NativeOpKind::Silu {
                    rows,
                    width,
                    prefill_vector,
                } => {
                    enqueue_silu_and_mul(
                        p(0),
                        out,
                        rows,
                        width,
                        SiluAndMulDType::BF16,
                        prefill_vector,
                        cuda_stream,
                    )
                    .map_err(error)?;
                }
                NativeOpKind::Elementwise {
                    kind,
                    n,
                    width,
                    capacity,
                    transposed,
                } => {
                    tau_cuda_kernels::launch_decode_elementwise(
                        kind,
                        p(0),
                        if pointers.len() > 1 {
                            p(1)
                        } else {
                            std::ptr::null()
                        },
                        out,
                        if matches!(kind, 0 | 4) {
                            meta()
                        } else {
                            std::ptr::null()
                        },
                        n,
                        width,
                        capacity,
                        transposed,
                        cuda_stream,
                    )
                    .map_err(error)?;
                }
                #[cfg(test)]
                NativeOpKind::Rope { n, dim, rotary } => {
                    tau_cuda_kernels::launch_decode_rope(
                        p(0),
                        p(1),
                        p(2),
                        out,
                        meta(),
                        n,
                        dim,
                        rotary,
                        cuda_stream,
                    )
                    .map_err(error)?;
                }
                NativeOpKind::AttentionPrepare {
                    heads,
                    kv_heads,
                    dim,
                    capacity,
                    rotary,
                    layout,
                    fp32_rope,
                    query_epsilon,
                    key_epsilon,
                } => {
                    tau_cuda_kernels::launch_decode_attention_prepare(
                        p(0),
                        p(1),
                        p(2),
                        p(3),
                        p(4),
                        p(5),
                        p(6),
                        out,
                        p(7) as *mut c_void,
                        p(8) as *mut c_void,
                        meta(),
                        heads,
                        kv_heads,
                        dim,
                        capacity,
                        rotary,
                        layout,
                        fp32_rope,
                        query_epsilon,
                        key_epsilon,
                        cuda_stream,
                    )
                    .map_err(error)?;
                }
                NativeOpKind::Attention {
                    heads,
                    kv_heads,
                    dim,
                    capacity,
                    transposed,
                    block_size,
                    bf16_products,
                } => {
                    tau_cuda_kernels::launch_decode_attention(
                        p(0),
                        p(1),
                        p(2),
                        out,
                        meta(),
                        p(3) as *mut f32,
                        heads,
                        kv_heads,
                        dim,
                        capacity,
                        transposed,
                        block_size,
                        bf16_products,
                        cuda_stream,
                    )
                    .map_err(error)?;
                }
            }
        }
        drop(guard);
        drop(pointers);
        Ok(())
    }
}
