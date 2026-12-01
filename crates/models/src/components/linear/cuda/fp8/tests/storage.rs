//! Exact output-storage gate installed before BF16 kernel stores are enabled.
//! The original FP32 kernel plus its ordinary cast remains the independent control.

use super::*;
use crate::{Fp8DecodeKernel, Fp8PrefillKernel};
use tau_cuda_kernels::Fp8Output;

/// Executes into a guarded BF16 allocation. The receipt must come from the real
/// native kernel; an FP32 temporary followed by a cast cannot satisfy its tag.
fn direct(
    input: &QuantizedActivations,
    weight: &Tensor,
    scales: &Tensor,
    accumulation: ScaleAccumulation,
    prefill: Fp8PrefillKernel,
    decode: Fp8DecodeKernel,
) -> (Tensor, Vec<u32>) {
    let (rows, inner) = input.values.dims2().unwrap();
    let columns = weight.dim(0).unwrap();
    let device = input.values.device().as_cuda_device().unwrap();
    let stream = device.cuda_stream();
    tau_cuda_kernels::prepare_fp8_prefill(prefill).unwrap();
    let (xs, xl) = input.values.storage_and_layout();
    let (ws, wl) = weight.storage_and_layout();
    let (as_, al) = input.scales.storage_and_layout();
    let (bs, bl) = scales.storage_and_layout();
    let (Storage::Cuda(xs), Storage::Cuda(ws), Storage::Cuda(as_), Storage::Cuda(bs)) =
        (&*xs, &*ws, &*as_, &*bs)
    else {
        unreachable!()
    };
    let x = xs
        .as_cuda_slice::<F8E4M3>()
        .unwrap()
        .slice(range(xl).unwrap());
    let w = ws
        .as_cuda_slice::<F8E4M3>()
        .unwrap()
        .slice(range(wl).unwrap());
    let a = as_
        .as_cuda_slice::<f32>()
        .unwrap()
        .slice(range(al).unwrap());
    let b = bs.as_cuda_slice::<f32>().unwrap().slice(range(bl).unwrap());
    let count = rows * columns;
    let guard = bf16::from_f32(321.);
    let mut output = device.clone_htod(&vec![guard; count + 2]).unwrap();
    let mut receipt = device.alloc_zeros::<u32>(6).unwrap();
    {
        let mut destination = output.slice_mut(1..count + 1);
        let (yp, yg) = destination.device_ptr_mut(&stream);
        let (rp, rg) = receipt.device_ptr_mut(&stream);
        let (xp, xg) = x.device_ptr(&stream);
        let (wp, wg) = w.device_ptr(&stream);
        let (ap, ag) = a.device_ptr(&stream);
        let (bp, bg) = b.device_ptr(&stream);
        // SAFETY: All checked fixture views, destination guards and receipt are
        // retained until enqueue completes; every logical BF16 output is writable.
        unsafe {
            ProjectionLaunch {
                rows: rows as i32,
                columns: columns as i32,
                inner: inner as i32,
                accumulation,
                prefill_kernel: prefill,
                decode_kernel: decode,
            }
            .enqueue(
                [xp, wp, ap, bp],
                Fp8Output::Bf16(yp as *mut u16),
                rp as *mut u32,
                stream.cu_stream().cast(),
            )
            .unwrap();
        }
        drop((bg, ag, wg, xg, rg, yg));
    }
    let output = tensor(
        CudaStorage::wrap_cuda_slice(output, device.clone()),
        Shape::from((count + 2,)),
    );
    let values = output.to_vec1::<bf16>().unwrap();
    assert_eq!(values[0].to_bits(), guard.to_bits());
    assert_eq!(values[count + 1].to_bits(), guard.to_bits());
    let receipt = tensor(
        CudaStorage::wrap_cuda_slice(receipt, device.clone()),
        Shape::from((6,)),
    )
    .to_vec1::<u32>()
    .unwrap();
    (
        output
            .narrow(0, 1, count)
            .unwrap()
            .reshape((rows, columns))
            .unwrap(),
        receipt,
    )
}

/// All native prefill/decode profiles must preserve the previous BF16 output
/// bits for both scale orders, small rows, output tails and nonzero input offsets.
#[test]
fn direct_bf16_fp8_gemm_matches_original_rounding_and_native_receipt() {
    let device = Device::new_cuda(0).unwrap();
    let case = fixture(1, "sglang_w8a8", &device);
    let source = case["input"].narrow(0, 0, 1).unwrap();
    let weight =
        Tensor::cat(&[&case["weight"].narrow(0, 0, 128).unwrap(); 4], 0).unwrap();
    let scales =
        Tensor::cat(&[&case["weight_scale"].narrow(0, 0, 1).unwrap(); 4], 0).unwrap();
    for rows in [
        1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256, 512, 1024,
    ] {
        let input = Tensor::cat(&vec![&source; rows + 1], 0).unwrap();
        let q = quantize(&input).unwrap();
        let q = QuantizedActivations {
            values: q.values.narrow(0, 1, rows).unwrap(),
            scales: q.scales.narrow(0, 1, rows).unwrap(),
        };
        let profiles = if rows == 1 {
            [
                Fp8DecodeKernel::Baseline,
                Fp8DecodeKernel::Staged128,
                Fp8DecodeKernel::Pipeline64,
                Fp8DecodeKernel::Pipeline128,
            ]
            .map(|p| (Fp8PrefillKernel::Baseline, p))
            .to_vec()
        } else {
            Fp8PrefillKernel::exact_profiles()
                .iter()
                .copied()
                .map(|p| (p, Fp8DecodeKernel::Baseline))
                .collect()
        };
        for columns in [1, 31, 65, 129, 257] {
            let w = weight.narrow(0, 128, columns).unwrap();
            let s = scales.narrow(0, 1, columns.div_ceil(128)).unwrap();
            for mode in [ScaleAccumulation::Separate, ScaleAccumulation::Combined] {
                for &(prefill, decode) in &profiles {
                    let reference = project_with_kernels(
                        &q,
                        &w,
                        &s,
                        false,
                        mode,
                        Fp8PrefillKernel::Baseline,
                        Fp8DecodeKernel::Baseline,
                    )
                    .unwrap()
                    .values
                    .to_dtype(DType::BF16)
                    .unwrap();
                    let (actual, receipt) = direct(&q, &w, &s, mode, prefill, decode);
                    let bits = |t: &Tensor| {
                        t.flatten_all()
                            .unwrap()
                            .to_vec1::<bf16>()
                            .unwrap()
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>()
                    };
                    assert_eq!(bits(&actual), bits(&reference));
                    let profile = if rows == 1 {
                        decode as u32
                    } else {
                        prefill.effective(rows).id() as u32
                    };
                    assert_eq!(
                        receipt,
                        [
                            0x4650384d,
                            rows as u32,
                            columns as u32,
                            q.values.dim(1).unwrap() as u32,
                            mode as u32,
                            profile | Fp8Output::BF16_RECEIPT
                        ]
                    );
                }
            }
        }
    }
}

/// Vector profiles reject unsupported alignment before touching device output.
/// Nonfinite activations still propagate to the ordinary invalid-logit gate;
/// staging and masked copies must never turn them into plausible finite values.
#[test]
fn vector_prefill_rejects_unaligned_views_and_keeps_nonfinite_invalid() {
    let device = Device::new_cuda(0).unwrap();
    let case = fixture(1, "sglang_w8a8", &device);
    let input = Tensor::cat(&[&case["input"]; 2], 0).unwrap();
    let quantized = quantize(&input).unwrap();
    let inner = input.dim(1).unwrap();
    let bad = QuantizedActivations {
        values: quantized
            .values
            .flatten_all()
            .unwrap()
            .narrow(0, 4, 16 * inner)
            .unwrap()
            .reshape((16, inner))
            .unwrap(),
        scales: quantized.scales.narrow(0, 0, 16).unwrap(),
    };
    let invalid = Tensor::full(f32::NAN, (16, inner), &device)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let invalid = quantize(&invalid).unwrap();
    for &profile in Fp8PrefillKernel::exact_profiles() {
        if !profile.uses_vector_loads() {
            continue;
        }
        assert!(
            project_with_kernel(
                &bad,
                &case["weight"],
                &case["weight_scale"],
                false,
                ScaleAccumulation::Separate,
                profile
            )
            .is_err()
        );
        let output = project_with_kernel(
            &invalid,
            &case["weight"],
            &case["weight_scale"],
            false,
            ScaleAccumulation::Separate,
            profile,
        )
        .unwrap()
        .values;
        assert!(
            output
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .iter()
                .all(|v| !v.is_finite())
        );
    }
}

/// Drive the measured automatic policy into the real launcher using distinct
/// fixture rows. Cropping output columns forces masked stores, while direct()
/// surrounds the real BF16 destination with guards and checks both ends.
#[test]
fn masked_tail_preserves_real_rows_and_guarded_output() {
    let device = Device::new_cuda(0).unwrap();
    let case = fixture(1, "sglang_w8a8", &device);
    let hardware = tau_cuda_kernels::Fp8PrefillHardware {
        capability: (12, 0),
        multiprocessors: 36,
        shared_bytes_per_block: 24 * 1024,
    };
    let weight = case["weight"].narrow(0, 0, 129).unwrap();
    let scales = case["weight_scale"].narrow(0, 0, 2).unwrap();
    for rows in 2..16 {
        let kernel = Fp8PrefillKernel::Auto.select(hardware, 18432, 2560, rows);
        let input = quantize(&case["input"].narrow(0, 1, rows).unwrap()).unwrap();
        for mode in [ScaleAccumulation::Combined, ScaleAccumulation::Separate] {
            let project = |prefill| {
                project_with_kernels(
                    &input,
                    &weight,
                    &scales,
                    true,
                    mode,
                    prefill,
                    Fp8DecodeKernel::Baseline,
                )
                .unwrap()
            };
            let reference = project(Fp8PrefillKernel::Baseline).values;
            let actual = project(kernel);
            let bits = |t: &Tensor| {
                t.flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(&reference), bits(&actual.values));
            let receipt = actual.receipt.unwrap().to_vec1::<u32>().unwrap();
            assert_eq!(receipt[1], rows as u32);
            assert_eq!(receipt[5], 14);
            let (stored, receipt) = direct(
                &input,
                &weight,
                &scales,
                mode,
                kernel,
                Fp8DecodeKernel::Baseline,
            );
            assert_eq!(receipt[5], 14 | Fp8Output::BF16_RECEIPT);
            assert_eq!(
                bits(&stored.to_dtype(DType::F32).unwrap()),
                bits(
                    &reference
                        .to_dtype(DType::BF16)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap()
                )
            );
        }
    }
}
