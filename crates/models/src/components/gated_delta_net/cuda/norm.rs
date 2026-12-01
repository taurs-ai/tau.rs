//! GDN prefill readout rounding and FP32 math with BF16/F32 gain storage.

use super::cuda_driver_error;
use crate::components::PreparedProgram;
use crate::components::cuda::program::validate_disjoint_prefill_views;
use candle::Result as CandleResult;
use candle::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
use candle::{CpuStorage, CudaStorage, CustomOp3, DType, Layout, Shape, Tensor};
use core::ffi::c_void;
use half::bf16;

pub(in crate::components) fn supports_prefill_norm(
    input: &Tensor,
    gate: &Tensor,
    weight: &Tensor,
    epsilon: f64,
) -> bool {
    input.device().is_cuda()
        && input.device().same_device(gate.device())
        && input.device().same_device(weight.device())
        && input.dtype() == DType::F32
        && gate.dtype() == DType::BF16
        && matches!(weight.dtype(), DType::F32 | DType::BF16)
        && input.dims() == gate.dims()
        && input.dims().last() == Some(&128)
        && weight.dims() == [128]
        && [input, gate, weight].iter().all(|t| t.is_contiguous())
        && input.elem_count() > 0
        && i32::try_from(input.elem_count()).is_ok()
        && epsilon.is_finite()
        && epsilon > 0.
        && epsilon <= f32::MAX as f64
}

pub(in crate::components) fn prefill_norm_cuda(
    input: &Tensor,
    gate: &Tensor,
    weight: &Tensor,
    epsilon: f64,
) -> CandleResult<Tensor> {
    if !supports_prefill_norm(input, gate, weight, epsilon) {
        candle::bail!("unsupported GDN prefill gated norm")
    }
    input.apply_op3_no_bwd(
        gate,
        weight,
        &Norm {
            epsilon: epsilon as f32,
            bf16_weight: weight.dtype() == DType::BF16,
        },
    )
}

struct Norm {
    epsilon: f32,
    bf16_weight: bool,
}

impl CustomOp3 for Norm {
    fn name(&self) -> &'static str {
        "tau-gdn-prefill-gated-norm"
    }
    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> CandleResult<(CpuStorage, Shape)> {
        candle::bail!("GDN native norm requires CUDA")
    }
    fn cuda_fwd(
        &self,
        input: &CudaStorage,
        il: &Layout,
        gate: &CudaStorage,
        gl: &Layout,
        weight: &CudaStorage,
        wl: &Layout,
    ) -> CandleResult<(CudaStorage, Shape)> {
        let count = il.shape().elem_count();
        if il.dims() != gl.dims()
            || il.dims().last() != Some(&128)
            || wl.dims() != [128]
            || count == 0
            || i32::try_from(count).is_err()
            || input.device.id() != gate.device.id()
            || input.device.id() != weight.device.id()
        {
            candle::bail!("invalid GDN prefill norm layout/device")
        }
        let view = |layout: &Layout, len| {
            layout
                .contiguous_offsets()
                .filter(|&(_, end)| end <= len)
                .ok_or_else(|| {
                    candle::Error::Msg(
                        "GDN norm requires bounded contiguous views".to_owned(),
                    )
                })
        };
        let x = input.as_cuda_slice::<f32>()?;
        let g = gate.as_cuda_slice::<bf16>()?;
        let (start, end) = view(il, x.len())?;
        let x = x.slice(start..end);
        let (start, end) = view(gl, g.len())?;
        let g = g.slice(start..end);
        let w32 = if self.bf16_weight {
            None
        } else {
            let values = weight.as_cuda_slice::<f32>()?;
            let (start, end) = view(wl, values.len())?;
            Some(values.slice(start..end))
        };
        let w16 = if self.bf16_weight {
            let values = weight.as_cuda_slice::<bf16>()?;
            let (start, end) = view(wl, values.len())?;
            Some(values.slice(start..end))
        } else {
            None
        };
        let device = input.device.clone();
        // SAFETY: The kernel initializes every BF16 output element.
        let mut output = unsafe { device.alloc::<bf16>(count)? };
        let stream = device.cuda_stream();
        let (xp, xg) = x.device_ptr(&stream);
        let (gp, gg) = g.device_ptr(&stream);
        let (wp, wg) = if let Some(w) = &w32 {
            w.device_ptr(&stream)
        } else {
            w16.as_ref().expect("BF16 gain view").device_ptr(&stream)
        };
        let (op, og) = output.device_ptr_mut(&stream);
        // SAFETY: Checked shapes, typed views, bounds and devices; output is
        // disjoint and pointer guards remain live until stream enqueue finishes.
        unsafe {
            tau_cuda_kernels::launch_gdn_prefill_norm(
                xp as *const f32,
                gp as *const c_void,
                wp as *const c_void,
                op as *mut c_void,
                (count / 128) as i32,
                self.epsilon,
                i32::from(self.bf16_weight),
                stream.cu_stream() as *mut c_void,
            )
        }
        .map_err(cuda_driver_error)?;
        drop((xg, gg, wg, og));
        Ok((
            CudaStorage::wrap_cuda_slice(output, device),
            il.shape().clone(),
        ))
    }
}

#[cfg(test)]
mod storage_tests {
    use super::*;
    use candle::Device;

    /// Native FP8 models retain BF16 gains without a permanent FP32 duplicate.
    /// Reading those gains must match the identical rounded FP32 values exactly.
    #[test]
    fn bf16_gain_storage_matches_rounded_fp32_prefill_norm() {
        let device = Device::new_cuda(0).unwrap();
        let input = Tensor::from_vec(
            (0..512)
                .map(|i| (i as f32 - 237.) / 79.)
                .collect::<Vec<_>>(),
            (1, 4, 128),
            &device,
        )
        .unwrap();
        let gate = input
            .affine(0.5, 0.125)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let gain = Tensor::from_vec(
            (0..128).map(|i| 0.5 + i as f32 / 151.).collect::<Vec<_>>(),
            128,
            &device,
        )
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
        let expanded = gain.to_dtype(DType::F32).unwrap();
        assert!(supports_prefill_norm(&input, &gate, &gain, 1e-6));
        let expected = prefill_norm_cuda(&input, &gate, &expanded, 1e-6).unwrap();
        let actual = prefill_norm_cuda(&input, &gate, &gain, 1e-6).unwrap();
        assert_eq!(
            actual.flatten_all().unwrap().to_vec1::<bf16>().unwrap(),
            expected.flatten_all().unwrap().to_vec1::<bf16>().unwrap()
        );
    }
}

impl PreparedProgram {
    /// Keeps readout rounding and gated normalization identical to eager prefill.
    pub fn gdn_norm(
        &mut self,
        input: &Tensor,
        gate: &Tensor,
        weight: &Tensor,
        epsilon: f64,
    ) -> CandleResult<Tensor> {
        if !supports_prefill_norm(input, gate, weight, epsilon) {
            candle::bail!("unsupported prepared gated-norm storage")
        }
        let rows = input.elem_count() / 128;
        let bf16 = i32::from(weight.dtype() == DType::BF16);
        let output = self.buffer(input.shape().clone())?;
        self.enqueue_into(
            output,
            &[input, gate, weight],
            Box::new(move |p, out, d| {
                // SAFETY: Component checked F32 readout, BF16 gate and gain width.
                unsafe {
                    tau_cuda_kernels::launch_gdn_prefill_norm(
                        p[0] as *const f32,
                        p[1] as *const _,
                        p[2] as *const _,
                        out as *mut _,
                        rows as i32,
                        epsilon as f32,
                        bf16,
                        d.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(candle::Error::wrap)
            }),
        )
    }

    /// Records the warp-local BF16 prefill norm against the packed projection's Z view.
    /// The readout and packed output keep the contiguous norm's layout and rounding.
    pub fn gdn_norm_strided_z(
        &mut self,
        input: &Tensor,
        gate: &Tensor,
        weight: &Tensor,
        epsilon: f64,
    ) -> CandleResult<Tensor> {
        const HEAD_WIDTH: usize = 128;
        let (batch, tokens, heads, width) = input.dims4()?;
        let gate_width = heads.checked_mul(HEAD_WIDTH).ok_or_else(|| {
            candle::Error::Msg("prepared GDN Z width overflow".to_owned())
        })?;
        let rows = tokens
            .checked_mul(heads)
            .and_then(|rows| i32::try_from(rows).ok())
            .filter(|&rows| rows > 0 && rows <= i32::MAX / HEAD_WIDTH as i32)
            .ok_or_else(|| {
                candle::Error::Msg("invalid prepared GDN Z row count".to_owned())
            })?;
        let epsilon = epsilon as f32;
        if batch != 1
            || width != HEAD_WIDTH
            || input.dtype() != DType::F32
            || !input.is_contiguous()
            || gate.dims() != [1, tokens, gate_width]
            || gate.dtype() != DType::BF16
            || gate.stride()[2] != 1
            || gate.stride()[1] < gate_width
            || weight.dims() != [HEAD_WIDTH]
            || !matches!(weight.dtype(), DType::BF16 | DType::F32)
            || !weight.is_contiguous()
            || !epsilon.is_finite()
            || epsilon <= 0.0
        {
            candle::bail!(
                "prepared GDN strided Z norm requires packed FP32 readout [1,T,H,128], \
                 BF16 Z [1,T,H*128] with unit feature stride and disjoint token rows, \
                 packed BF16/F32 gain [128], and positive finite FP32 epsilon"
            )
        }
        let token_stride = i32::try_from(gate.stride()[1]).map_err(|_| {
            candle::Error::Msg("prepared GDN Z token stride exceeds i32".to_owned())
        })?;
        // The positive row count bounds the number of heads to i32.
        let heads = heads as i32;
        let bf16 = i32::from(weight.dtype() == DType::BF16);
        let output = self.buffer(input.shape().clone())?;
        let operands = [input, gate, weight];
        validate_disjoint_prefill_views(&output, &operands)?;
        self.enqueue_into(
            output,
            &operands,
            Box::new(move |p, out, d| {
                // SAFETY: Binding checks layouts, effective extents and disjoint output.
                // Enqueue retains the views and resolves their offsets on this stream.
                unsafe {
                    tau_cuda_kernels::launch_gdn_prefill_norm_strided_z_warp(
                        p[0] as *const f32,
                        p[1] as *const _,
                        p[2] as *const _,
                        out as *mut _,
                        rows,
                        epsilon,
                        bf16,
                        heads,
                        token_stride,
                        d.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(candle::Error::wrap)
            }),
        )
    }
}
