//! Existing tensor-runtime arithmetic kernels with reserved output ownership.
//! Keeping the same kernel/launch geometry preserves eager prefill's roundings.

use super::PreparedProgram;
use candle::cuda_backend::{
    cudarc::driver::{CudaSlice, DevicePtr, LaunchConfig, PushKernelArg},
    kernels,
};
use candle::{DType, Result, Tensor};
use half::bf16;
use std::{
    rc::Rc,
    sync::{Mutex, MutexGuard},
};

type Metadata = Rc<Mutex<CudaSlice<usize>>>;

/// Guards retained layout words while their kernel launch is queued.
fn lock_metadata(meta: &Metadata) -> Result<MutexGuard<'_, CudaSlice<usize>>> {
    meta.lock().map_err(|_| {
        candle::Error::Msg("prepared layout metadata lock poisoned".to_owned())
    })
}

impl PreparedProgram {
    /// Retains one immutable FP32 zero for broadcast operations during prefill.
    /// Its allocation belongs to preparation, not the executable operation list.
    pub fn zero_constant(&self) -> Result<Tensor> {
        Ok((*self.resource(|| Tensor::zeros(1, DType::F32, self.device()))?).clone())
    }
    /// Owns immutable layout words for this program. Prefix graph variants may
    /// share activation/native scratch, but must never mutate another graph's
    /// captured stride/dimension array. Allocation belongs to cold preparation.
    pub(super) fn tensor_metadata(&self, words: Vec<usize>) -> Result<Metadata> {
        let device = self.device().as_cuda_device()?;
        Ok(Rc::new(Mutex::new(device.clone_htod(&words)?)))
    }

    /// Records one unary operation with the same contiguous/strided dispatch as
    /// eager tensor arithmetic. Kernel loading and metadata upload precede run.
    pub fn unary(&mut self, root: &str, input: &Tensor) -> Result<Tensor> {
        let output = self.buffer_dtype(input.shape().clone(), input.dtype())?;
        self.tensor_unary_into(root, input, output)
    }

    /// Copies a strided view into reserved contiguous storage without arithmetic.
    /// Always registering the copy keeps buffer order independent of live prefix.
    pub fn materialize(&mut self, input: &Tensor) -> Result<Tensor> {
        self.unary("ucopy", input)
    }

    /// Copies a runtime input or final state into an existing contiguous slot.
    pub fn copy_into(&mut self, input: &Tensor, output: &Tensor) -> Result<Tensor> {
        if input.shape() != output.shape()
            || input.dtype() != output.dtype()
            || !output.is_contiguous()
        {
            candle::bail!(
                "prepared copy requires equal shapes/dtypes and packed output"
            )
        }
        self.tensor_unary_into("ucopy", input, output.clone())
    }

    /// Shares unary/copy launch ownership, preserving nonzero source offsets.
    fn tensor_unary_into(
        &mut self,
        root: &str,
        input: &Tensor,
        output: Tensor,
    ) -> Result<Tensor> {
        let function = self
            .device()
            .as_cuda_device()?
            .get_or_load_func(
                &format!("{root}_{}", input.dtype().as_str()),
                &kernels::UNARY,
            )?
            .into_cuda_function();
        let meta = self.tensor_metadata([input.dims(), input.stride()].concat())?;
        let (count, rank, contiguous) =
            (input.elem_count(), input.rank(), input.is_contiguous());
        self.enqueue_into(
            output,
            &[input],
            Box::new(move |p, output, device| {
                let stream = device.cuda_stream();
                let meta = lock_metadata(&meta)?;
                let (pointer, _guard) = meta.device_ptr(&stream);
                let pointer = if contiguous { 0 } else { pointer };
                // SAFETY: Builder retains checked views, metadata and disjoint output.
                unsafe {
                    stream
                        .launch_builder(&function)
                        .arg(&count)
                        .arg(&rank)
                        .arg(&pointer)
                        .arg(&p[0])
                        .arg(&output)
                        .launch(LaunchConfig::for_num_elems(count as u32))
                }
                .map_err(candle::Error::wrap)?;
                Ok(())
            }),
        )
    }

    /// Records an explicit storage conversion; unchanged dtypes need no work.
    pub fn cast(&mut self, input: &Tensor, dtype: DType) -> Result<Tensor> {
        if input.dtype() == dtype {
            return Ok(input.clone());
        }
        let output = self.buffer_dtype(input.shape().clone(), dtype)?;
        self.record_cast(input, output)
    }

    /// Converts embedding values directly into a fixed residual output.
    pub(crate) fn cast_into(
        &mut self,
        input: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor> {
        let dtype = target.dtype();
        if input.shape() != target.shape()
            || !target.is_contiguous()
            || dtype == input.dtype()
        {
            candle::bail!("unsupported prepared cast destination");
        }
        super::launch::validate_disjoint_prefill_views(target, &[input])?;
        self.record_cast(input, target.clone())
    }

    /// Records one cast after the caller has reserved or checked the destination.
    fn record_cast(&mut self, input: &Tensor, output: Tensor) -> Result<Tensor> {
        let dtype = output.dtype();
        let function = self
            .device()
            .as_cuda_device()?
            .get_or_load_func(
                &format!("cast_{}_{}", input.dtype().as_str(), dtype.as_str()),
                &kernels::CAST,
            )?
            .into_cuda_function();
        let meta = self.tensor_metadata([input.dims(), input.stride()].concat())?;
        let (count, rank, contiguous) =
            (input.elem_count(), input.rank(), input.is_contiguous());
        self.enqueue_into(
            output,
            &[input],
            Box::new(move |p, output, device| {
                let stream = device.cuda_stream();
                let meta = lock_metadata(&meta)?;
                let (pointer, _guard) = meta.device_ptr(&stream);
                let pointer = if contiguous { 0 } else { pointer };
                // SAFETY: The named cast matches the validated source/destination.
                unsafe {
                    stream
                        .launch_builder(&function)
                        .arg(&count)
                        .arg(&rank)
                        .arg(&pointer)
                        .arg(&p[0])
                        .arg(&output)
                        .launch(LaunchConfig::for_num_elems(count as u32))
                }
                .map_err(candle::Error::wrap)?;
                Ok(())
            }),
        )
    }

    /// Preserves the eager affine operation, including BF16 scalar storage.
    pub fn affine(&mut self, input: &Tensor, mul: f64, add: f64) -> Result<Tensor> {
        let dtype = input.dtype();
        if !matches!(dtype, DType::BF16 | DType::F32) {
            candle::bail!("prepared affine supports BF16/F32 activations")
        }
        let output = self.buffer_dtype(input.shape().clone(), dtype)?;
        let function = self
            .device()
            .as_cuda_device()?
            .get_or_load_func(&format!("affine_{}", dtype.as_str()), &kernels::AFFINE)?
            .into_cuda_function();
        let meta = self.tensor_metadata([input.dims(), input.stride()].concat())?;
        let (count, rank, contiguous) =
            (input.elem_count(), input.rank(), input.is_contiguous());
        self.enqueue_into(
            output,
            &[input],
            Box::new(move |p, output, device| {
                let stream = device.cuda_stream();
                let meta = lock_metadata(&meta)?;
                let (pointer, _guard) = meta.device_ptr(&stream);
                let pointer = if contiguous { 0 } else { pointer };
                let (a, b) = (mul as f32, add as f32);
                let (ab, bb) = (bf16::from_f64(mul), bf16::from_f64(add));
                let mut call = stream.launch_builder(&function);
                call.arg(&count)
                    .arg(&rank)
                    .arg(&pointer)
                    .arg(&p[0])
                    .arg(&output);
                if dtype == DType::BF16 {
                    call.arg(&ab).arg(&bb);
                } else {
                    call.arg(&a).arg(&b);
                }
                // SAFETY: Retained metadata and typed scalars match the kernel ABI.
                unsafe { call.launch(LaunchConfig::for_num_elems(count as u32)) }
                    .map_err(candle::Error::wrap)?;
                Ok(())
            }),
        )
    }

    /// Applies an elementwise binary operation; the right input broadcasts to
    /// the left shape exactly as in eager GDN/normalization/attention arithmetic.
    pub fn binary(&mut self, root: &str, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        let b = b.broadcast_as(a.shape().clone())?;
        if a.dtype() != b.dtype() {
            candle::bail!("prepared binary dtype mismatch")
        }
        let output = self.buffer_dtype(a.shape().clone(), a.dtype())?;
        let function = self
            .device()
            .as_cuda_device()?
            .get_or_load_func(
                &format!("{root}_{}", a.dtype().as_str()),
                &kernels::BINARY,
            )?
            .into_cuda_function();
        let meta = self.tensor_metadata([a.dims(), a.stride(), b.stride()].concat())?;
        let (count, rank) = (a.elem_count(), a.rank());
        let contiguous = a.is_contiguous() && b.is_contiguous();
        self.enqueue_into(
            output,
            &[a, &b],
            Box::new(move |p, output, device| {
                let stream = device.cuda_stream();
                let meta = lock_metadata(&meta)?;
                let (pointer, _guard) = meta.device_ptr(&stream);
                let pointer = if contiguous { 0 } else { pointer };
                // SAFETY: Both broadcast views and their metadata are retained.
                unsafe {
                    stream
                        .launch_builder(&function)
                        .arg(&count)
                        .arg(&rank)
                        .arg(&pointer)
                        .arg(&p[0])
                        .arg(&p[1])
                        .arg(&output)
                        .launch(LaunchConfig::for_num_elems(count as u32))
                }
                .map_err(candle::Error::wrap)?;
                Ok(())
            }),
        )
    }

    /// Uses the eager FP32 sum reduction tree over the final dimension. Keeping
    /// this distinct from native RMSNorm preserves strided query-norm arithmetic.
    pub fn sum_last(&mut self, input: &Tensor) -> Result<Tensor> {
        if input.dtype() != DType::F32 {
            candle::bail!("prepared sum requires F32")
        }
        let mut shape = input.dims().to_vec();
        let width = *shape.last().unwrap();
        *shape.last_mut().unwrap() = 1;
        let output = self.buffer_dtype(shape, DType::F32)?;
        let count = input.elem_count();
        let rows = count / width;
        let rank = input.rank();
        let meta = self.tensor_metadata([input.dims(), input.stride()].concat())?;
        let function = self
            .device()
            .as_cuda_device()?
            .get_or_load_func("fast_sum_f32", &kernels::REDUCE)?
            .into_cuda_function();
        self.enqueue_into(
            output,
            &[input],
            Box::new(move |p, output, device| {
                let stream = device.cuda_stream();
                let meta = lock_metadata(&meta)?;
                let (pointer, _guard) = meta.device_ptr(&stream);
                let config = LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (width.min(1024).next_power_of_two() as u32, 1, 1),
                    shared_mem_bytes: 0,
                };
                // SAFETY: The final reduction axis and its launch tree match eager.
                unsafe {
                    stream
                        .launch_builder(&function)
                        .arg(&count)
                        .arg(&width)
                        .arg(&rank)
                        .arg(&pointer)
                        .arg(&p[0])
                        .arg(&output)
                        .launch(config)
                }
                .map_err(candle::Error::wrap)?;
                Ok(())
            }),
        )
    }

    /// Runs the existing contiguous FP32 softmax kernel into a reserved tensor.
    pub fn softmax_last(&mut self, input: &Tensor) -> Result<Tensor> {
        if input.dtype() != DType::F32 || !input.is_contiguous() {
            candle::bail!("prepared softmax requires contiguous F32 rows")
        }
        let width = *input.dims().last().unwrap();
        let rows = input.elem_count() / width;
        let output = self.buffer_dtype(input.shape().clone(), DType::F32)?;
        let function = self
            .device()
            .as_cuda_device()?
            .get_or_load_func("softmax_f32", &kernels::REDUCE)?
            .into_cuda_function();
        self.enqueue_into(
            output,
            &[input],
            Box::new(move |p, output, device| {
                let width = width as i32;
                // SAFETY: Packed row geometry and launch dimensions match eager.
                unsafe {
                    device
                        .cuda_stream()
                        .launch_builder(&function)
                        .arg(&p[0])
                        .arg(&output)
                        .arg(&width)
                        .launch(LaunchConfig {
                            grid_dim: (rows as u32, 1, 1),
                            block_dim: (1, 32, 1),
                            shared_mem_bytes: 0,
                        })
                }
                .map_err(candle::Error::wrap)?;
                Ok(())
            }),
        )
    }

    /// Copies rectangular rows into a strided destination, used by concatenation
    /// and KV append. Only addresses/layout change; no numerical conversion occurs.
    pub fn copy_rows(
        &mut self,
        input: &Tensor,
        output: &Tensor,
        rows: usize,
        columns: usize,
        input_stride: usize,
        output_stride: usize,
    ) -> Result<Tensor> {
        let extent = |t: &Tensor| {
            t.dims()
                .iter()
                .zip(t.stride())
                .try_fold(1usize, |n, (&d, &s)| {
                    n.checked_add(d.checked_sub(1)?.checked_mul(s)?)
                })
        };
        let fits = |t: &Tensor, stride: usize| {
            rows.checked_sub(1)
                .and_then(|n| n.checked_mul(stride))
                .and_then(|n| n.checked_add(columns))
                .zip(extent(t))
                .is_some_and(|(requested, available)| requested <= available)
        };
        if input.dtype() != output.dtype()
            || rows == 0
            || columns == 0
            || rows.checked_mul(columns) != Some(input.elem_count())
            || input.elem_count() != output.elem_count()
            || !fits(input, input_stride)
            || !fits(output, output_stride)
            || rows
                .checked_mul(columns)
                .is_none_or(|n| u32::try_from(n).is_err())
            || [rows, columns, input_stride, output_stride]
                .iter()
                .any(|n| u32::try_from(*n).is_err())
        {
            candle::bail!("invalid prepared row-copy contract")
        }
        let function = self
            .device()
            .as_cuda_device()?
            .get_or_load_func(
                &format!("copy2d_{}", input.dtype().as_str()),
                &kernels::FILL,
            )?
            .into_cuda_function();
        self.enqueue_into(
            output.clone(),
            &[input],
            Box::new(move |p, out, device| {
                let (rows, columns, a, b) = (
                    rows as u32,
                    columns as u32,
                    input_stride as u32,
                    output_stride as u32,
                );
                // SAFETY: Builders provide checked row extents inside retained views.
                unsafe {
                    device
                        .cuda_stream()
                        .launch_builder(&function)
                        .arg(&p[0])
                        .arg(&out)
                        .arg(&rows)
                        .arg(&columns)
                        .arg(&a)
                        .arg(&b)
                        .launch(LaunchConfig::for_num_elems(rows * columns))
                }
                .map_err(candle::Error::wrap)?;
                Ok(())
            }),
        )
    }

    /// Concatenates feature-axis views into fixed packed storage. Materializing
    /// each source first preserves eager ordering for partial rotary/history views.
    pub fn concat_last(&mut self, parts: &[&Tensor]) -> Result<Tensor> {
        let first = parts.first().ok_or_else(|| {
            candle::Error::Msg("empty prepared concatenation".to_owned())
        })?;
        let mut shape = first.dims().to_vec();
        let total = parts
            .iter()
            .map(|p| p.dims().last().unwrap())
            .sum::<usize>();
        *shape.last_mut().unwrap() = total;
        let output = self.buffer_dtype(shape.clone(), first.dtype())?;
        let rows = output.elem_count() / total;
        let mut offset = 0;
        for part in parts {
            if part.dtype() != first.dtype()
                || part.dims()[..part.rank() - 1] != shape[..shape.len() - 1]
            {
                candle::bail!("prepared concatenation prefix mismatch")
            }
            let width = *part.dims().last().unwrap();
            let packed = self.materialize(part)?;
            let target = output.narrow(shape.len() - 1, offset, width)?;
            self.copy_rows(&packed, &target, rows, width, width, total)?;
            offset += width;
        }
        Ok(output)
    }
}
