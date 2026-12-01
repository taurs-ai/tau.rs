//! Stateless FP32 recurrence over prepared Q/K/V, alpha and beta.
//!
//! One fresh packed output owns readout and final state as disjoint views. State
//! inputs are read-only; the model/decoder retain sequence and graph ownership.

use super::cuda_driver_error;
use candle::Result as CandleResult;
use candle::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
use candle::{CpuStorage, CudaStorage, CustomOp2, DType, Layout, Shape, Tensor};
use core::ffi::c_void;

pub(in crate::components) fn supports_prefill_recurrence(query: &Tensor) -> bool {
    query.device().is_cuda()
        && query.dtype() == DType::F32
        && query.dims4().is_ok_and(|(b, t, h, k)| {
            b == 1
                && t > 1
                && h > 0
                && k == 128
                && t.checked_mul(h)
                    .and_then(|n| n.checked_mul(386))
                    .is_some_and(|n| i32::try_from(n).is_ok())
        })
}

/// Preparation stays in Candle initially, preserving all existing cast points.
pub(in crate::components) fn prefill_recurrence_cuda(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    alpha: &Tensor,
    beta: &Tensor,
    initial: &Tensor,
    warps: crate::GdnPrefillWarps,
) -> CandleResult<(Tensor, Tensor)> {
    if !supports_prefill_recurrence(query)
        || key.dims() != query.dims()
        || value.dims() != query.dims()
    {
        candle::bail!("unsupported GDN prefill recurrence contract")
    }
    let packed = Tensor::cat(
        &[query, key, value, &alpha.unsqueeze(3)?, &beta.unsqueeze(3)?],
        3,
    )?;
    prefill_packed_cuda(&packed, initial, warps)
}

pub(super) fn prefill_packed_cuda(
    packed: &Tensor,
    initial: &Tensor,
    warps: crate::GdnPrefillWarps,
) -> CandleResult<(Tensor, Tensor)> {
    if warps == crate::GdnPrefillWarps::Auto {
        candle::bail!("GDN recurrence requires resolved warp count")
    }
    let (_, tokens, heads, _) = packed.dims4()?;
    let result = packed.apply_op2_no_bwd(initial, &PrefillRecurrence { warps })?;
    let outputs = tokens * heads * 128;
    Ok((
        result
            .narrow(0, 0, outputs)?
            .reshape((1, tokens, heads, 128))?,
        result
            .narrow(0, outputs, heads * 128 * 128)?
            .reshape((1, heads, 128, 128))?,
    ))
}

/// One stateless eager recurrence enqueue. The caller retains packed inputs and
/// immutable incoming state; this adapter retains only the exact cold-selected
/// warp layout. cuda_fwd allocates a disjoint packed readout/final-state result,
/// whose tensor views survive independently of this temporary operator.
struct PrefillRecurrence {
    warps: crate::GdnPrefillWarps,
}

impl CustomOp2 for PrefillRecurrence {
    fn name(&self) -> &'static str {
        "tau-gdn-prefill-recurrence"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> CandleResult<(CpuStorage, Shape)> {
        candle::bail!("GDN native prefill recurrence requires CUDA")
    }

    fn cuda_fwd(
        &self,
        input: &CudaStorage,
        il: &Layout,
        initial: &CudaStorage,
        sl: &Layout,
    ) -> CandleResult<(CudaStorage, Shape)> {
        let (b, tokens, heads, width) = il.shape().dims4()?;
        let count = tokens
            .checked_add(128)
            .and_then(|n| n.checked_mul(heads))
            .and_then(|n| n.checked_mul(128))
            .filter(|&n| i32::try_from(n).is_ok())
            .ok_or_else(|| candle::Error::Msg("GDN output size overflow".to_owned()))?;
        if b != 1
            || tokens <= 1
            || heads == 0
            || width != 386
            || sl.dims() != [1, heads, 128, 128]
            || input.device.id() != initial.device.id()
        {
            candle::bail!("invalid GDN recurrence layout/device")
        }
        let view = |layout: &Layout, length: usize| {
            layout
                .contiguous_offsets()
                .filter(|&(_, end)| end <= length)
                .ok_or_else(|| {
                    candle::Error::Msg(
                        "GDN recurrence requires bounded contiguous views".to_owned(),
                    )
                })
        };
        let input = input.as_cuda_slice::<f32>()?;
        let initial_slice = initial.as_cuda_slice::<f32>()?;
        let (start, end) = view(il, input.len())?;
        let input_slice = input.slice(start..end);
        let (start, end) = view(sl, initial_slice.len())?;
        let initial_slice = initial_slice.slice(start..end);
        let device = initial.device.clone();
        // SAFETY: Every readout and state element is initialized by the kernel.
        let mut output = unsafe { device.alloc::<f32>(count)? };
        let stream = device.cuda_stream();
        let (ip, ig) = input_slice.device_ptr(&stream);
        let (sp, sg) = initial_slice.device_ptr(&stream);
        let (op, og) = output.device_ptr_mut(&stream);
        // SAFETY: Shapes, bounds, dtypes and devices were checked above. Output is
        // fresh and disjoint, and all pointer guards live through stream enqueue.
        unsafe {
            tau_cuda_kernels::launch_gdn_prefill_recurrence_warps(
                ip as *const f32,
                sp as *const f32,
                op as *mut f32,
                tokens as i32,
                heads as i32,
                self.warps,
                stream.cu_stream() as *mut c_void,
            )
        }
        .map_err(cuda_driver_error)?;
        drop((ig, sg, og));
        Ok((
            CudaStorage::wrap_cuda_slice(output, device),
            Shape::from(count),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::{Device, Storage};

    /// Offset input/state views, fresh staged values and retained prepared slots
    /// must agree with the original eager kernel under every exact warp choice.
    /// Poisoned destinations prove replay performs work instead of retaining a
    /// previous output. The program and graph retain all allocations until teardown.
    #[test]
    fn recurrence_warp_profiles_preserve_views_dynamic_state_and_graphs() {
        use crate::GdnPrefillWarps;
        use crate::components::{CapturedGraph, PreparedProgram};
        use candle::Var;
        // SAFETY: This test serializes every allocation/update on one private stream.
        let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
        let tokens = 17;
        let heads = 3;
        let packed = (0..tokens * heads * 386)
            .map(|i| match i % 386 {
                384 => 0.93,
                385 => 0.47,
                _ => ((i * 17 % 127) as f32 - 63.) / 256.,
            })
            .collect::<Vec<_>>();
        let xbank = Tensor::cat(
            &[
                &Tensor::zeros(3, DType::F32, &device).unwrap(),
                &Tensor::from_vec(packed, tokens * heads * 386, &device).unwrap(),
            ],
            0,
        )
        .unwrap();
        let x = Var::from_tensor(&xbank).unwrap();
        let input = x
            .narrow(0, 3, tokens * heads * 386)
            .unwrap()
            .reshape((1, tokens, heads, 386))
            .unwrap();
        let values = (0..heads * 128 * 128 + 2)
            .map(|i| ((i * 13 % 97) as f32 - 48.) / 4096.)
            .collect::<Vec<_>>();
        let state = Var::from_tensor(
            &Tensor::from_vec(values, heads * 128 * 128 + 2, &device).unwrap(),
        )
        .unwrap();
        let initial = state
            .narrow(0, 2, heads * 128 * 128)
            .unwrap()
            .reshape((1, heads, 128, 128))
            .unwrap();
        let bits = |t: &Tensor| {
            t.flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        };
        let original = state.as_tensor().copy().unwrap();
        for warps in [
            GdnPrefillWarps::One,
            GdnPrefillWarps::Two,
            GdnPrefillWarps::Four,
            GdnPrefillWarps::Eight,
        ] {
            let mut program = PreparedProgram::new(&device).unwrap();
            let (readout, final_state) = program
                .gdn_recurrence(&input, &initial, warps, false)
                .unwrap();
            program.run().unwrap();
            device.synchronize().unwrap();
            // SAFETY: The warmed program retains inputs and both packed output views.
            let mut graph =
                unsafe { CapturedGraph::capture(&device, || program.run()) }.unwrap();
            assert_eq!(graph.allocation_nodes().unwrap(), 0);
            for multiplier in [1., -0.25, 0., 1.] {
                state
                    .set(&original.affine(multiplier, 0.).unwrap())
                    .unwrap();
                let expected =
                    prefill_packed_cuda(&input, &initial, GdnPrefillWarps::One)
                        .unwrap();
                let eager = prefill_packed_cuda(&input, &initial, warps).unwrap();
                assert_eq!(bits(&eager.0), bits(&expected.0));
                assert_eq!(bits(&eager.1), bits(&expected.1));
                PreparedProgram::zero_now(&readout).unwrap();
                PreparedProgram::zero_now(&final_state).unwrap();
                graph.replay().unwrap();
                assert_eq!(bits(&readout), bits(&expected.0));
                assert_eq!(bits(&final_state), bits(&expected.1));
            }
        }
    }

    #[test]
    fn recurrence_rejects_out_of_bounds_views_before_launch() {
        let operation = PrefillRecurrence {
            warps: crate::GdnPrefillWarps::One,
        };
        let device = Device::new_cuda(0).unwrap();
        let input = Tensor::zeros((1, 2, 4, 386), DType::F32, &device).unwrap();
        let initial = Tensor::zeros((1, 4, 128, 128), DType::F32, &device).unwrap();
        let (ig, il) = input.storage_and_layout();
        let (sg, sl) = initial.storage_and_layout();
        let (Storage::Cuda(i), Storage::Cuda(s)) = (&*ig, &*sg) else {
            unreachable!()
        };
        let bad = Layout::contiguous_with_offset((1, 2, 4, 386), 1);
        assert!(
            operation
                .cuda_fwd(i, &bad, s, sl)
                .unwrap_err()
                .to_string()
                .contains("bounded contiguous")
        );
        let bad = Layout::contiguous_with_offset((1, 4, 128, 128), 1);
        assert!(
            operation
                .cuda_fwd(i, il, s, &bad)
                .unwrap_err()
                .to_string()
                .contains("bounded contiguous")
        );
        let bad =
            Layout::new(Shape::from((1, usize::MAX, 4, 386)), vec![0, 0, 0, 0], 0);
        assert!(operation.cuda_fwd(i, &bad, s, sl).is_err());
    }
}
