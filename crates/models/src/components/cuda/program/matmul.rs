//! Prepared BF16 matrix products with the eager vendor entrypoint and strides.

use super::PreparedProgram;
use super::blas::Bf16Reduction;
use candle::cuda_backend::cudarc::cublas;
use candle::{DType, Result, Tensor};
use cublas::sys::{cublasComputeType_t as Compute, cublasGemmAlgo_t as Algo};
use cublas::sys::{cublasOperation_t as Op, cudaDataType_t as Type};

/// Checks a retained BF16 view and resolves its first byte address. Grouped
/// attention captures this address in pointer tables or a value-cache map
/// before the prepared program can enqueue any operation.
pub(in crate::components) fn bf16_matrix_address(
    t: &Tensor,
    stream: &candle::cuda_backend::cudarc::driver::CudaStream,
) -> Result<u64> {
    use candle::cuda_backend::cudarc::driver::DevicePtr;
    use half::bf16;
    let (storage, layout) = t.storage_and_layout();
    let candle::Storage::Cuda(storage) = &*storage else {
        candle::bail!("grouped prefill GEMM requires CUDA")
    };
    let slice = storage.as_cuda_slice::<bf16>()?;
    let end = layout.start_offset().checked_add(1).and_then(|start| {
        t.dims()
            .iter()
            .zip(t.stride())
            .try_fold(start, |end, (&dim, &stride)| {
                end.checked_add(dim.checked_sub(1)?.checked_mul(stride)?)
            })
    });
    if end.is_none_or(|end| end > slice.len()) {
        candle::bail!("grouped prefill GEMM view exceeds storage")
    }
    let (pointer, _guard) = slice.device_ptr(stream);
    Ok(pointer + (layout.start_offset() * 2) as u64)
}

/// Checks row-major or transposed last-two-axis storage. Leading batch axes
/// must collapse into a constant stride; prefill materializes expanded KV first.
fn matrix_layout(t: &Tensor) -> Result<(i32, Op, i64)> {
    let rank = t.rank();
    if !(2..=4).contains(&rank) {
        candle::bail!("prepared matmul requires matrix dimensions")
    }
    let (rows, columns) = (t.dims()[rank - 2], t.dims()[rank - 1]);
    let strides = t.stride();
    let (minor, major) = (strides[rank - 1], strides[rank - 2]);
    let (leading, operation) =
        if (minor == 1 || columns == 1) && (major == columns || rows == 1) {
            (columns, Op::CUBLAS_OP_N)
        } else if (minor == rows || columns == 1) && (major == 1 || rows == 1) {
            (rows, Op::CUBLAS_OP_T)
        } else {
            candle::bail!("unsupported prepared matmul strides")
        };
    let batch_stride = match rank {
        2 => rows * columns,
        3 => strides[0],
        4 if t.dims()[0] == 1 || strides[0] == strides[1] * t.dims()[1] => strides[1],
        4 if t.dims()[1] == 1 => strides[0],
        _ => candle::bail!("prepared matmul batches do not have a constant stride"),
    };
    Ok((
        i32::try_from(leading).map_err(candle::Error::wrap)?,
        operation,
        i64::try_from(batch_stride).map_err(candle::Error::wrap)?,
    ))
}

impl PreparedProgram {
    /// Records BF16 batched GEMM without changing compute mode, shape or output
    /// dtype. Ordinary excluded projections and attention QK/PV use this owner.
    pub fn matmul(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.matmul_output(a, b, None)
    }

    /// Writes the projection into the stable input of the post-attention graph.
    pub(crate) fn matmul_output(
        &mut self,
        a: &Tensor,
        b: &Tensor,
        destination: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.matmul_with_reduction(a, b, destination, Bf16Reduction::Default)
    }

    /// Records a BF16 GEMM with FP32 accumulation and split-K reduction.
    /// GDN prefill uses this for its packed B/A projection before computing gates.
    pub(crate) fn matmul_fp32_reduction(
        &mut self,
        a: &Tensor,
        b: &Tensor,
    ) -> Result<Tensor> {
        self.matmul_with_reduction(a, b, None, Bf16Reduction::Fp32)
    }

    fn matmul_with_reduction(
        &mut self,
        a: &Tensor,
        b: &Tensor,
        destination: Option<&Tensor>,
        reduction: Bf16Reduction,
    ) -> Result<Tensor> {
        let (ar, br) = (a.rank(), b.rank());
        if ar < 2 || br < 2 || a.dtype() != DType::BF16 || b.dtype() != DType::BF16 {
            candle::bail!("prepared matmul requires BF16 matrix inputs")
        }
        let (m, k, kb, n) = (
            a.dims()[ar - 2],
            a.dims()[ar - 1],
            b.dims()[br - 2],
            b.dims()[br - 1],
        );
        let batches = a.dims()[..ar - 2].iter().product::<usize>();
        if k != kb
            || batches != b.dims()[..br - 2].iter().product::<usize>()
            || [batches, m, n, k]
                .iter()
                .any(|v| *v == 0 || i32::try_from(*v).is_err())
        {
            candle::bail!("prepared matmul geometry mismatch")
        }
        let (ldb, transb, stride_b) = matrix_layout(a)?;
        let (lda, transa, stride_a) = matrix_layout(b)?;
        let mut shape = a.dims().to_vec();
        *shape.last_mut().unwrap() = n;
        let output = if let Some(destination) = destination {
            if destination.dims() != shape
                || destination.dtype() != DType::BF16
                || !destination.is_contiguous()
            {
                candle::bail!("invalid BF16 matmul destination");
            }
            super::launch::validate_disjoint_prefill_views(destination, &[a, b])?;
            destination.clone()
        } else {
            self.buffer(shape)?
        };
        let blas = self.resources.blas_with_reduction(reduction)?;
        self.enqueue_into(
            output,
            &[a, b],
            Box::new(move |p, output, _device| {
                let (alpha, beta) = (1f32, 0f32);
                let compute = if reduction == Bf16Reduction::Default
                    && candle::cuda_backend::gemm_reduced_precision_bf16()
                {
                    Compute::CUBLAS_COMPUTE_32F_FAST_16BF
                } else {
                    Compute::CUBLAS_COMPUTE_32F
                };
                // SAFETY: Checked BF16 matrices, batch strides, signed dimensions
                // and reserved output match the eager column-major GEMM contract.
                unsafe {
                    cublas::result::gemm_strided_batched_ex(
                        *blas.handle.handle(),
                        transa,
                        transb,
                        n as i32,
                        m as i32,
                        k as i32,
                        (&alpha as *const f32).cast(),
                        p[1] as *const _,
                        Type::CUDA_R_16BF,
                        lda,
                        stride_a,
                        p[0] as *const _,
                        Type::CUDA_R_16BF,
                        ldb,
                        stride_b,
                        (&beta as *const f32).cast(),
                        output as *mut _,
                        Type::CUDA_R_16BF,
                        n as i32,
                        (m * n) as i64,
                        batches as i32,
                        compute,
                        Algo::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                    )
                }
                .map_err(candle::Error::wrap)?;
                Ok(())
            }),
        )
    }
}

/// Immutable device pointer tables for one grouped-query attention GEMM. Each
/// query head owns its left matrix and output, while consecutive query heads
/// reference the same right KV-head matrix. No expanded K/V tensor is stored.
///
/// grouped_matmul builds the tables after reserving tensor slots; enqueue retains
/// this object, the operand tensors and the shared cuBLAS owner. launch borrows
/// the tables during warmup/capture without rebuilding or allocating them. Each
/// prefix plan owns its tables because matrix/head strides differ by live shape;
/// captured nodes keep them alive until that plan's graph is destroyed.
struct GroupedMatmul {
    pointers: candle::cuda_backend::cudarc::driver::CudaSlice<u64>,
    m: i32,
    n: i32,
    k: i32,
    lda: i32,
    ldb: i32,
    transa: Op,
    transb: Op,
    heads: i32,
}

impl GroupedMatmul {
    /// Resolves stable addresses and uploads three head-indexed pointer arrays.
    /// The surrounding program owns tensors; read guards cover address lookup,
    /// and all later tensor/table use is serialized on the same private stream.
    fn new(a: &Tensor, b: &Tensor, output: &Tensor) -> Result<Self> {
        let (batch, heads, m, k) = a.dims4()?;
        let (bb, kv_heads, kb, n) = b.dims4()?;
        if batch != 1
            || bb != 1
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || k != kb
            || [heads, m, n, k]
                .iter()
                .any(|v| *v == 0 || i32::try_from(*v).is_err())
            || [a, b, output].iter().any(|t| {
                t.dtype() != DType::BF16 || !t.device().same_device(a.device())
            })
        {
            candle::bail!("invalid grouped prefill GEMM geometry/storage")
        }
        let stream = a.device().as_cuda_device()?.cuda_stream();
        let (lda, transa, _) = padded_matrix_layout(b)?;
        let (ldb, transb, _) = padded_matrix_layout(a)?;
        let (ap, bp, cp) = (
            bf16_matrix_address(a, &stream)?,
            bf16_matrix_address(b, &stream)?,
            bf16_matrix_address(output, &stream)?,
        );
        let mut pointers = Vec::with_capacity(heads * 3);
        // cuBLAS consumes column-major B*A and writes the transpose of each
        // row-major output. Repeating a KV address expresses sharing explicitly.
        for head in 0..heads {
            pointers.push(bp + (head / (heads / kv_heads) * b.stride()[1] * 2) as u64);
        }
        for head in 0..heads {
            pointers.push(ap + (head * a.stride()[1] * 2) as u64);
        }
        for head in 0..heads {
            pointers.push(cp + (head * m * n * 2) as u64);
        }
        Ok(Self {
            pointers: stream.clone_htod(&pointers).map_err(super::error)?,
            m: m as i32,
            n: n as i32,
            k: k as i32,
            lda,
            ldb,
            transa,
            transb,
            heads: heads as i32,
        })
    }

    /// Issues one pointer-batched cuBLAS call with the ordinary BF16 compute mode.
    /// Live KV lengths are encoded in this prepared plan's matrix dimensions;
    /// padding and stale cache tails are excluded from both GEMMs.
    fn launch(
        &self,
        blas: &cublas::CudaBlas,
        device: &candle::CudaDevice,
    ) -> Result<()> {
        use candle::cuda_backend::cudarc::driver::DevicePtr;
        use core::ffi::c_void;
        let stream = device.cuda_stream();
        let (pointer, _guard) = self.pointers.device_ptr(&stream);
        let pointer = pointer as *const u64;
        let (alpha, beta) = (1f32, 0f32);
        let compute = if candle::cuda_backend::gemm_reduced_precision_bf16() {
            Compute::CUBLAS_COMPUTE_32F_FAST_16BF
        } else {
            Compute::CUBLAS_COMPUTE_32F
        };
        // SAFETY: Builders check BF16 layouts/dimensions and retain all operands,
        // disjoint outputs and immutable pointer tables on this serialized stream.
        unsafe {
            cublas::sys::cublasGemmBatchedEx(
                *blas.handle(),
                self.transa,
                self.transb,
                self.n,
                self.m,
                self.k,
                (&alpha as *const f32).cast(),
                pointer.cast(),
                Type::CUDA_R_16BF,
                self.lda,
                pointer.add(self.heads as usize).cast(),
                Type::CUDA_R_16BF,
                self.ldb,
                (&beta as *const f32).cast(),
                pointer.add(2 * self.heads as usize).cast::<*mut c_void>(),
                Type::CUDA_R_16BF,
                self.n,
                self.heads,
                compute,
                Algo::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
            .result()
            .map_err(super::error)
        }
    }
}

/// Accepts normal or transposed matrices with padding between rows and heads.
/// Unlike ordinary matmul, direct-cache attention must retain capacity strides
/// while limiting each matrix to the live prefix. Input views enforce bounds.
fn padded_matrix_layout(t: &Tensor) -> Result<(i32, Op, i64)> {
    let (_, heads, rows, columns) = t.dims4()?;
    let s = t.stride();
    let (leading, operation, extent) = if s[3] == 1 && s[2] >= columns {
        (
            s[2],
            Op::CUBLAS_OP_N,
            (rows - 1)
                .checked_mul(s[2])
                .and_then(|n| n.checked_add(columns)),
        )
    } else if s[2] == 1 && s[3] >= rows {
        (
            s[3],
            Op::CUBLAS_OP_T,
            (columns - 1)
                .checked_mul(s[3])
                .and_then(|n| n.checked_add(rows)),
        )
    } else {
        candle::bail!("unsupported grouped prefill GEMM strides")
    };
    if extent.is_none_or(|extent| heads > 1 && s[1] < extent) {
        candle::bail!("overlapping grouped prefill GEMM heads")
    }
    Ok((
        i32::try_from(leading).map_err(super::error)?,
        operation,
        i64::try_from(s[1]).map_err(super::error)?,
    ))
}

impl PreparedProgram {
    /// Multiplies each query head by its shared KV-head matrix without expanding
    /// KV storage. Prefill QK passes transposed K views; PV passes ordinary V.
    /// Geometry is fixed per prefix plan and all pointer tables predate capture.
    pub fn grouped_matmul(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        let blas = self.prepared_blas()?;
        self.register_grouped_matmul(a, b, Some(blas))
    }

    /// Records a grouped multiply using the eager device handle.
    pub(in crate::components) fn grouped_matmul_eager(
        &mut self,
        a: &Tensor,
        b: &Tensor,
    ) -> Result<Tensor> {
        self.register_grouped_matmul(a, b, None)
    }

    /// Shares pointer-table construction and launch validation between prepared
    /// execution and uncaptured eager attention. Only prepared programs retain a
    /// dedicated library workspace; eager execution borrows its device's handle.
    fn register_grouped_matmul(
        &mut self,
        a: &Tensor,
        b: &Tensor,
        blas: Option<std::rc::Rc<super::PreparedBlas>>,
    ) -> Result<Tensor> {
        let (batch, heads, rows, _) = a.dims4()?;
        let (_, _, _, columns) = b.dims4()?;
        let output = self.buffer((batch, heads, rows, columns))?;
        let operation = GroupedMatmul::new(a, b, &output)?;
        self.enqueue_into(
            output,
            &[a, b],
            Box::new(move |_, _, device| match &blas {
                Some(blas) => operation.launch(&blas.handle, device),
                None => operation.launch(&device.cublas_handle(), device),
            }),
        )
    }
}

/// Runs direct grouped-KV GEMM without graph preparation. Eager prefill uses
/// it for BF16 and FP8 QK and ordinary FP8 PV. It allocates the output and small
/// pointer tables and uses the device's existing cuBLAS handle.
pub(crate) fn grouped_prefill_matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let resources = super::ProgramResources::for_execution(a.device())?;
    let mut program = PreparedProgram::with_resources(resources);
    let output = program.grouped_matmul_eager(a, b)?;
    program.run()?;
    Ok(output)
}
