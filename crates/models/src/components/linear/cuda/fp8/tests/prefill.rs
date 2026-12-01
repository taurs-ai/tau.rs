//! Full-width trained prefill gates and separately requested primitive timing.
//!
//! The frozen SGLang/FP64 corpus is generated before kernel changes. Correctness
//! runs first, records exact FP32 fingerprints and checks every output. Optional
//! timing starts only after those gates; normal unit tests never launch a sweep.

use super::*;
use serde_json::json;

/// Validation and timing use explicit compiled choices, never a live environment
/// lookup in production projection execution. Step zero selects baseline only.
pub(super) fn selected_kernels() -> Vec<crate::Fp8PrefillKernel> {
    std::env::var("TAU_FP8_PREFILL_PROFILES")
        .unwrap_or_else(|_| "baseline".to_owned())
        .split(';')
        .map(|s| s.parse().unwrap())
        .collect()
}

/// Converts a bounded CUDA observation into canonical FP32 values for checking.
fn values(tensor: &Tensor) -> Vec<f32> {
    tensor
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}

/// Pins FP32 accumulator bytes as well as BF16 storage for later A/B comparison.
fn fingerprint(tensor: &Tensor) -> String {
    let mut hash = Sha256::new();
    for value in values(tensor) {
        hash.update(value.to_bits().to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

/// Tile-edge controls repeat a frozen mathematical row pattern while borrowing
/// nonzero-offset activation, weight and scale views. A kernel must mask M/N
/// tails without dropping view offsets or touching another block's scales.
#[test]
fn prefill_row_boundaries_and_nonzero_views_preserve_exact_outputs() {
    let device = Device::new_cuda(0).unwrap();
    let case = fixture(1, "sglang_w8a8", &device);
    let input = &case["input"];
    let weight = &case["weight"];
    let scales = &case["weight_scale"];
    let reference = values(&linear_fp8(input, weight, scales).unwrap());
    let weight_bank = Tensor::cat(&[weight, weight], 0).unwrap();
    let scale_bank = Tensor::cat(&[scales, scales], 0).unwrap();
    for rows in [
        1usize, 12, 15, 16, 17, 31, 32, 33, 127, 128, 129, 140, 255, 256,
    ] {
        let pieces = vec![input; rows.div_ceil(17) + 1];
        let bank = Tensor::cat(&pieces, 0).unwrap();
        let input = bank.narrow(0, 17, rows).unwrap();
        for columns in [129usize, 256] {
            let weight = weight_bank.narrow(0, 256, columns).unwrap();
            let scales = scale_bank.narrow(0, 2, columns.div_ceil(128)).unwrap();
            for kernel in selected_kernels() {
                let actual = values(
                    &linear_fp8_with_kernel(
                        &input,
                        &weight,
                        &scales,
                        ScaleAccumulation::Separate,
                        kernel,
                    )
                    .unwrap(),
                );
                for row in 0..rows {
                    assert_eq!(
                        &actual[row * columns..(row + 1) * columns],
                        &reference[(row % 17) * 256..(row % 17) * 256 + columns]
                    );
                }
            }
        }
    }
}

/// Exercises pipeline startup and drain at fewer/equal/more K groups than the
/// staging depth. The frozen operands are repeated along K; the independent
/// legacy path supplies the exact scale/accumulation-order control for each
/// expanded geometry. This catches async-stage reuse that a K128 tail misses.
#[test]
fn prefill_pipeline_depth_boundaries_preserve_exact_outputs() {
    let device = Device::new_cuda(0).unwrap();
    let case = fixture(1, "sglang_w8a8", &device);
    for groups in [2, 3, 4, 5, 8] {
        let input = Tensor::cat(&vec![&case["input"]; groups], 1).unwrap();
        let weight = Tensor::cat(&vec![&case["weight"]; groups], 1).unwrap();
        let scales = Tensor::cat(&vec![&case["weight_scale"]; groups], 1).unwrap();
        let expected = values(&linear_fp8(&input, &weight, &scales).unwrap());
        for kernel in selected_kernels() {
            let actual = linear_fp8_with_kernel(
                &input,
                &weight,
                &scales,
                ScaleAccumulation::Separate,
                kernel,
            )
            .unwrap();
            assert_eq!(values(&actual), expected, "{kernel}, K groups={groups}");
        }
    }
}

/// Baseline controls cover actual production N/K, trained activation magnitudes,
/// short tails and full chunks before a candidate or timing result is accepted.
#[test]
#[ignore = "requires explicit frozen prefill fixture and report paths, CUDA GPU 0"]
fn trained_prefill_projection_gate_and_optional_timing() {
    let device = Device::new_cuda(0).unwrap();
    let root = PathBuf::from(std::env::var("TAU_FP8_PREFILL_FIXTURE").unwrap());
    let cases = trained_cases(&root, &device);
    let mut observations = Vec::new();
    for (index, case) in cases.iter().enumerate() {
        let input = &case["input"];
        let quantized = quantize(input).unwrap();
        let bytes = |t: &Tensor| {
            t.flatten_all()
                .unwrap()
                .to_vec1::<float8::F8E4M3>()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bytes(&quantized.values), bytes(&case["quantized_input"]));
        assert_eq!(values(&quantized.scales), values(&case["input_scale"]));
        let output =
            project(&quantized, &case["weight"], &case["weight_scale"], true).unwrap();
        assert_eq!(
            output.receipt.unwrap().to_vec1::<u32>().unwrap()[0],
            0x4650_384d
        );
        let observed = values(&output.values);
        let expected = values(&case["exact"]);
        let bounds = values(&case["bound"]);
        let golden = values(&case["output"]);
        let rounded = values(&output.values.to_dtype(DType::BF16).unwrap());
        for i in 0..observed.len() {
            assert!(
                (observed[i] - expected[i]).abs() <= bounds[i],
                "independent FP64 case {index}, element {i}"
            );
            assert!(
                (rounded[i] - golden[i]).abs() <= 2. * bounds[i],
                "SGLang case {index}, element {i}"
            );
        }
        for mode in [ScaleAccumulation::Separate, ScaleAccumulation::Combined] {
            let baseline = project_with_mode(
                &quantized,
                &case["weight"],
                &case["weight_scale"],
                false,
                mode,
            )
            .unwrap()
            .values;
            let expected = fingerprint(&baseline);
            for kernel in selected_kernels() {
                let selected = PrefillPlan::new(&case["weight"], kernel)
                    .unwrap()
                    .effective(input.dim(0).unwrap());
                let effective = match selected {
                    Ok(profile) => profile,
                    Err(error) => {
                        assert!(error.to_string().contains("has no profile"));
                        continue;
                    }
                };
                let actual = project_with_kernel(
                    &quantized,
                    &case["weight"],
                    &case["weight_scale"],
                    true,
                    mode,
                    effective,
                )
                .unwrap();
                let receipt = actual.receipt.unwrap().to_vec1::<u32>().unwrap();
                assert_eq!(receipt[5], effective.id() as u32);
                assert_eq!(
                    fingerprint(&actual.values),
                    expected,
                    "case {index}, {mode:?}, {kernel}: FP32 output changed"
                );
            }
        }
        let automatic =
            PrefillPlan::new(&case["weight"], crate::Fp8PrefillKernel::Auto)
                .unwrap()
                .effective(input.dim(0).unwrap());
        let storage_profile = match &automatic {
            Ok(kernel) => *kernel,
            Err(error) => {
                assert!(error.to_string().contains("has no profile"));
                crate::Fp8PrefillKernel::Baseline
            }
        };
        let stored = project_to_dtype(
            &quantized,
            &case["weight"],
            &case["weight_scale"],
            true,
            ScaleAccumulation::Separate,
            storage_profile,
            crate::Fp8DecodeKernel::Baseline,
            DType::BF16,
        )
        .unwrap();
        assert_eq!(
            stored.receipt.as_ref().unwrap().to_vec1::<u32>().unwrap()[5],
            storage_profile.id() as u32 | tau_cuda_kernels::Fp8Output::BF16_RECEIPT
        );
        if let Some(expected) = case.get("prepared_output") {
            assert_eq!(fingerprint(&stored.values), fingerprint(expected));
        }
        observations.push(json!({"case": index, "shape": output.values.dims(),
            "fp32_sha256": fingerprint(&output.values),
            "automatic_profile":automatic.ok().map(|p| p.to_string()),
            "storage_profile_id":storage_profile.id(),
            "input":input.dims(),"weight":case["weight"].dims(),
            "sglang_bf16_mismatches": rounded.iter().zip(&golden)
                .filter(|(a,b)| a != b).count()}));
    }
    let report = json!({"passed": true, "observations": observations});
    let path = PathBuf::from(std::env::var("TAU_FP8_PREFILL_REPORT").unwrap());
    assert!(!path.exists(), "refusing to replace a retained gate report");
    std::fs::write(path, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
}
