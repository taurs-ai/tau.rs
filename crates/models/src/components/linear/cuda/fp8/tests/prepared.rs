//! Contracts installed before prepared FP8 execution: exact existing arithmetic,
//! changing quantization, offset views, independent slots and retained lifetime.

use super::*;
use crate::components::gated_delta_net::cuda::PrefillGdnQuantization;
use crate::components::{CapturedGraph, Linear, PreparedProgram, graph_tensor_address};
use crate::{Fp8DecodeKernel, Fp8PrefillKernel};
use candle::{Module, Var};

/// Reads exact storage bits after GPU completion, including signed zero.
fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// Preparation must preserve the eager arithmetic and recompute scales for each
/// input. A second projection and nonzero-offset operands catch slot aliasing;
/// graph inspection proves the same operation list needs no device allocations.
#[test]
fn prepared_fp8_linear_preserves_dynamic_inputs_views_and_owned_slots() {
    // SAFETY: All tensors, updates and capture use one private serialized stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let case = fixture(1, "sglang_w8a8", &device);
    let source = case["input"].narrow(0, 0, 1).unwrap();
    let input =
        Var::zeros((2, 1, source.dim(1).unwrap()), DType::BF16, &device).unwrap();
    input
        .set(&Tensor::stack(&[&source, &source], 0).unwrap())
        .unwrap();
    let slot = input.narrow(0, 1, 1).unwrap();
    let bank = Tensor::cat(&[&case["weight"], &case["weight"]], 0).unwrap();
    let scales = Tensor::cat(&[&case["weight_scale"]; 2], 0).unwrap();
    let n = case["weight"].dim(0).unwrap();
    let weight = bank.narrow(0, n, n).unwrap();
    let scales = scales.narrow(0, n.div_ceil(128), n.div_ceil(128)).unwrap();
    let before_weight = weight.flatten_all().unwrap().to_vec1::<F8E4M3>().unwrap();
    let before_scales = bits(&scales);
    for mode in [ScaleAccumulation::Separate, ScaleAccumulation::Combined] {
        for profile in [
            Fp8DecodeKernel::Baseline,
            Fp8DecodeKernel::Staged128,
            Fp8DecodeKernel::Pipeline64,
            Fp8DecodeKernel::Pipeline128,
        ] {
            let mut linear =
                Linear::from_parts(weight.clone(), Some(scales.clone()), None)
                    .unwrap()
                    .with_fp8_decode_kernel(profile)
                    .unwrap();
            linear.set_accumulation(mode);
            let mut program = PreparedProgram::new(&device).unwrap();
            let output = linear.prepare(&mut program, &slot).unwrap();
            let independent = linear.prepare(&mut program, &slot).unwrap();
            let address = graph_tensor_address(&output);
            assert_ne!(address, graph_tensor_address(&independent));
            program.run().unwrap();
            device.synchronize().unwrap();
            // SAFETY: The graph borrows a warmed program that retains all slots.
            let mut graph =
                unsafe { CapturedGraph::capture(&device, || program.run()) }.unwrap();
            assert_eq!(graph.allocation_nodes().unwrap(), 0);
            for x in [
                source.clone(),
                source.affine(-7.25, 0.125).unwrap(),
                source.zeros_like().unwrap(),
                source.clone(),
            ] {
                input.set(&Tensor::stack(&[&x, &x], 0).unwrap()).unwrap();
                let expected = linear
                    .forward_fp32(&slot)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                program.run().unwrap();
                assert_eq!(bits(&output), bits(&expected));
                graph.replay().unwrap();
                assert_eq!(bits(&output), bits(&expected));
                assert_eq!(bits(&independent), bits(&expected));
                assert_eq!(address, graph_tensor_address(&output));
            }
            let invalid = Tensor::full(f32::NAN, source.shape(), &device)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            input
                .set(&Tensor::stack(&[&invalid, &invalid], 0).unwrap())
                .unwrap();
            program.run().unwrap();
            assert!(
                output
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
                    .iter()
                    .all(|v| !v.is_finite())
            );
            input
                .set(&Tensor::stack(&[&source, &source], 0).unwrap())
                .unwrap();
            graph.replay().unwrap();
            assert_eq!(bits(&output), bits(&linear.forward(&slot).unwrap()));
            drop(graph);
            let expected = bits(&output);
            drop(program);
            drop(linear);
            assert_eq!(bits(&output), expected, "output survives program teardown");
        }
    }
    assert_eq!(
        weight.flatten_all().unwrap().to_vec1::<F8E4M3>().unwrap(),
        before_weight
    );
    assert_eq!(bits(&scales), before_scales);
}

/// Prepared single-token execution rejects incompatible shapes/devices before
/// registering operations. Existing independent FP64/SGLang gates still own
/// projection mathematics; this test prevents a silent ordinary-GEMM fallback.
#[test]
fn prepared_fp8_linear_rejects_invalid_input_before_recording_work() {
    // SAFETY: This test owns the private stream and every allocation on it.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let case = fixture(1, "sglang_w8a8", &device);
    let linear = Linear::from_parts(
        case["weight"].clone(),
        Some(case["weight_scale"].clone()),
        None,
    )
    .unwrap();
    let k = linear.weight().dim(1).unwrap();
    let mut program = PreparedProgram::new(&device).unwrap();
    for input in [
        Tensor::zeros((1, 1, k), DType::F32, &device).unwrap(),
        Tensor::zeros((1, 2, k), DType::BF16, &device).unwrap(),
        Tensor::zeros((1, 1, k - 1), DType::BF16, &device).unwrap(),
        Tensor::zeros((1, 1, k), DType::BF16, &Device::Cpu).unwrap(),
    ] {
        assert!(linear.prepare(&mut program, &input).is_err());
    }
    program.run().unwrap();
    // SAFETY: The empty program and its device outlive capture and inspection.
    assert!(unsafe { CapturedGraph::capture(&device, || program.run()) }.is_err());
}

/// Output-column tails keep the same mask and scale lookup as the eager kernel.
/// An explicit baseline control makes this independent of automatic GPU tuning.
#[test]
fn prepared_fp8_linear_masks_output_tails() {
    // SAFETY: All allocations and operations use this private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let case = fixture(1, "sglang_w8a8", &device);
    let input = case["input"].narrow(0, 0, 1).unwrap();
    for n in [1, 7, 31, 65, 127, 129] {
        let linear = Linear::from_parts(
            case["weight"].narrow(0, 0, n).unwrap(),
            Some(case["weight_scale"].narrow(0, 0, n.div_ceil(128)).unwrap()),
            None,
        )
        .unwrap()
        .with_fp8_prefill_kernel(Fp8PrefillKernel::Baseline)
        .unwrap();
        let mut program = PreparedProgram::new(&device).unwrap();
        let output = linear.prepare(&mut program, &input).unwrap();
        program.run().unwrap();
        assert_eq!(bits(&output), bits(&linear.forward(&input).unwrap()));
    }
}

/// Serialized prefill regions share their typed bank, including quantization
/// bytes/scales. Independent input slots and alternating captured executions must
/// still recompute every scale; sealing/rebinding smaller views cannot allocate
/// another bank or invalidate retained graph addresses.
#[test]
fn prepared_fp8_prefill_shares_scratch_without_reusing_quantized_values() {
    use crate::components::{ProgramBuffers, ProgramResources};
    use std::rc::Rc;

    // SAFETY: All regions, input updates and graph replays share one private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let case = fixture(1, "sglang_w8a8", &device);
    let linear = Linear::from_parts(
        case["weight"].clone(),
        Some(case["weight_scale"].clone()),
        None,
    )
    .unwrap()
    .with_fp8_prefill_kernel(Fp8PrefillKernel::Baseline)
    .unwrap();
    let source = &case["input"].unsqueeze(0).unwrap();
    let a = Var::from_tensor(source).unwrap();
    let b = Var::from_tensor(&source.affine(-7.25, 0.125).unwrap()).unwrap();
    let resources = ProgramResources::new(&device).unwrap();
    let banks = ProgramBuffers::regions(&device, 2);
    let mut programs = Vec::new();
    let mut outputs = Vec::new();
    for (bank, input) in banks.iter().zip([&a, &b]) {
        let mut program =
            PreparedProgram::with_buffers(Rc::clone(&resources), Rc::clone(bank));
        let output = linear.prepare_prefill(&mut program, input).unwrap();
        programs.push(program);
        outputs.push(output);
    }
    let expected_bytes = source.elem_count()
        + source.elem_count() / 128 * 4
        + outputs[0].elem_count() * 2;
    assert_eq!(banks[0].borrow().tensor_bytes(), expected_bytes);
    assert_eq!(banks[1].borrow().tensor_bytes(), expected_bytes);
    let identities = banks[0].borrow().identities();
    assert_eq!(
        graph_tensor_address(&outputs[0]),
        graph_tensor_address(&outputs[1])
    );
    let mut graphs = Vec::new();
    for program in &programs {
        program.run().unwrap();
        device.synchronize().unwrap();
        // SAFETY: The programs retain the shared bank through each graph's use.
        let graph =
            unsafe { CapturedGraph::capture(&device, || program.run()) }.unwrap();
        assert_eq!(graph.allocation_nodes().unwrap(), 0);
        graphs.push(graph);
    }
    for value in [source.clone(), source.zeros_like().unwrap(), source.clone()] {
        a.set(&value).unwrap();
        for index in [0, 1, 0] {
            graphs[index].replay().unwrap();
            let input = if index == 0 { &a } else { &b };
            assert_eq!(bits(&outputs[index]), bits(&linear.forward(input).unwrap()));
        }
    }
    for bank in &banks {
        bank.borrow_mut().rewind(false);
        let mut smaller =
            PreparedProgram::with_buffers(Rc::clone(&resources), Rc::clone(bank));
        linear
            .prepare_prefill(&mut smaller, &source.narrow(1, 0, 2).unwrap())
            .unwrap();
        assert_eq!(bank.borrow().identities(), identities);
    }
    // A sealed bank cannot grow behind an already captured graph.
    banks[0].borrow_mut().rewind(false);
    let mut oversized = PreparedProgram::with_buffers(resources, Rc::clone(&banks[0]));
    assert!(
        linear
            .prepare_prefill(
                &mut oversized,
                &Tensor::cat(&[source, source], 1).unwrap()
            )
            .is_err()
    );
    drop(graphs);
    drop(programs);
    drop(oversized);
    let retained = bits(&outputs[0]);
    drop(banks);
    assert_eq!(bits(&outputs[0]), retained);
}

/// The fused producer must reproduce the original BF16 activation, FP8 bytes
/// and FP32 scales before its projection is compared. Dynamic zero/large inputs
/// and replay then catch a skipped rounding boundary or stale quantization.
#[test]
fn prepared_fp8_silu_prefill_preserves_rounding_scales_and_fresh_graph_inputs() {
    use candle::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};

    // SAFETY: Every allocation, producer and captured operation uses this stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let case = fixture(1, "sglang_w8a8", &device);
    let source = &case["input"].unsqueeze(0).unwrap();
    let packed =
        Tensor::cat(&[source, &source.affine(-3.25, 0.125).unwrap()], 2).unwrap();
    let input = Var::from_tensor(&packed).unwrap();
    let linear = Linear::from_parts(
        case["weight"].clone(),
        Some(case["weight_scale"].clone()),
        None,
    )
    .unwrap()
    .with_fp8_prefill_kernel(Fp8PrefillKernel::Baseline)
    .unwrap();
    let mut separate = PreparedProgram::new(&device).unwrap();
    let activated = separate.silu(&input).unwrap();
    let expected = linear.prepare_prefill(&mut separate, &activated).unwrap();
    let mut fused = PreparedProgram::new(&device).unwrap();
    let actual = linear.prepare_prefill_silu(&mut fused, &input).unwrap();
    separate.run().unwrap();
    fused.run().unwrap();
    device.synchronize().unwrap();
    // SAFETY: The warmed program and every retained slot outlive graph replay.
    let mut graph = unsafe { CapturedGraph::capture(&device, || fused.run()) }.unwrap();
    assert_eq!(graph.allocation_nodes().unwrap(), 0);
    let address = graph_tensor_address(&actual);
    for next in [
        packed.clone(),
        packed.zeros_like().unwrap(),
        packed.affine(7.25, -0.25).unwrap(),
        packed.clone(),
    ] {
        input.set(&next).unwrap();
        separate.run().unwrap();
        graph.replay().unwrap();
        assert_eq!(bits(&actual), bits(&expected));
        assert_eq!(address, graph_tensor_address(&actual));

        let rows = source.dim(1).unwrap();
        let inner = source.dim(2).unwrap();
        let control = quantize(&activated.reshape((rows, inner)).unwrap()).unwrap();
        let cuda = device.as_cuda_device().unwrap();
        let stream = cuda.cuda_stream();
        let mut encoded = cuda.alloc_zeros::<F8E4M3>(rows * inner).unwrap();
        let mut scales = cuda.alloc_zeros::<f32>(rows * inner / 128).unwrap();
        {
            let (storage, layout) = input.storage_and_layout();
            let Storage::Cuda(storage) = &*storage else {
                unreachable!()
            };
            let x = storage
                .as_cuda_slice::<bf16>()
                .unwrap()
                .slice(range(layout).unwrap());
            let (xp, xg) = x.device_ptr(&stream);
            let (qp, qg) = encoded.device_ptr_mut(&stream);
            let (sp, sg) = scales.device_ptr_mut(&stream);
            // SAFETY: Packed BF16 source and disjoint typed destinations have
            // checked sizes; their guards survive ordered native enqueue.
            unsafe {
                tau_cuda_kernels::launch_fp8_quantize_silu(
                    xp as *const _,
                    qp as *mut _,
                    sp as *mut f32,
                    rows as i32,
                    inner as i32,
                    stream.cu_stream().cast(),
                )
                .unwrap();
            }
            drop((sg, qg, xg));
        }
        let observed = cuda.clone_dtoh(&encoded).unwrap();
        let wanted = control
            .values
            .flatten_all()
            .unwrap()
            .to_vec1::<F8E4M3>()
            .unwrap();
        assert_eq!(
            observed.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            wanted.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            cuda.clone_dtoh(&scales)
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            bits(&control.scales)
        );
    }
    for invalid in [
        Tensor::zeros((1, 1, 256), DType::BF16, &device).unwrap(),
        Tensor::zeros((1, 17, 128), DType::BF16, &device).unwrap(),
        Tensor::zeros((1, 17, 256), DType::F32, &device).unwrap(),
    ] {
        let mut empty = PreparedProgram::new(&device).unwrap();
        assert!(linear.prepare_prefill_silu(&mut empty, &invalid).is_err());
        empty.run().unwrap();
    }
}

/// Alternates fused C256 and ordinary tail replay on one sealed bank. Both
/// paths must honor packed Z offsets and produce the same BF16 projection as
/// the separate norm and quantizer with fresh inputs and either gain dtype,
/// including when the full projection selects automatic output TMA.
#[test]
fn prepared_fp8_gdn_quantization_preserves_full_and_tail_replays() {
    use crate::components::{ProgramBuffers, ProgramResources};
    use std::rc::Rc;

    // SAFETY: This test owns all tensors and graph work on its private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let weight =
        Tensor::from_vec(vec![F8E4M3::ONE; 2560 * 4096], (2560, 4096), &device)
            .unwrap();
    let scales = Tensor::ones((20, 32), DType::F32, &device).unwrap();
    let linear = Linear::from_parts(weight, Some(scales), None)
        .unwrap()
        .with_fp8_prefill_kernel(Fp8PrefillKernel::Tiled32x64)
        .unwrap();
    let selected = linear
        .clone()
        .with_fp8_prefill_kernel(Fp8PrefillKernel::Auto)
        .unwrap();
    let packed = Var::zeros((1, 256, 12288), DType::BF16, &device).unwrap();
    let gate = packed.narrow(2, 8192, 4096).unwrap();
    let readout = Tensor::from_vec(
        (0..256 * 4096)
            .map(|i| ((i % 317) as f32 - 158.0) / 113.0)
            .collect::<Vec<_>>(),
        (1, 256, 32, 128),
        &device,
    )
    .unwrap();
    let packed_values = Tensor::from_vec(
        (0..256 * 12288)
            .map(|i| bf16::from_f32(((i % 241) as f32 - 120.0) / 43.0))
            .collect::<Vec<_>>(),
        packed.shape(),
        &device,
    )
    .unwrap();
    let tail_gate = gate.narrow(1, 0, 17).unwrap();
    let tail_readout = readout.narrow(1, 0, 17).unwrap();
    let gains = Tensor::from_vec(
        (0..130)
            .map(|i| 0.75 + i as f32 / 127.0)
            .collect::<Vec<_>>(),
        130,
        &device,
    )
    .unwrap();
    let epsilon = 1e-6;
    for gain in [gains.to_dtype(DType::BF16).unwrap(), gains] {
        let gain = gain.narrow(0, 1, 128).unwrap();
        assert!(
            PrefillGdnQuantization::new(&linear, &tail_gate, &gain, epsilon).is_none()
        );
        let record_separate = |program: &mut PreparedProgram,
                               gate: &Tensor,
                               readout: &Tensor| {
            let gate = program
                .materialize(gate)?
                .reshape(readout.shape().clone())?;
            let normalized = program.gdn_norm(readout, &gate, &gain, epsilon)?;
            linear
                .prepare_prefill(program, &normalized.reshape((1, gate.dim(1)?, 4096))?)
        };
        let mut reference = PreparedProgram::new(&device).unwrap();
        let want_full = record_separate(&mut reference, &gate, &readout).unwrap();
        let want_tail =
            record_separate(&mut reference, &tail_gate, &tail_readout).unwrap();
        let resources = ProgramResources::new(&device).unwrap();
        let bank = ProgramBuffers::new(&device);
        let mut full =
            PreparedProgram::with_buffers(Rc::clone(&resources), Rc::clone(&bank));
        let _ = full.buffer(gate.shape().clone()).unwrap();
        let actual_full = PrefillGdnQuantization::new(&selected, &gate, &gain, epsilon)
            .unwrap()
            .prepare(&mut full, &selected, &readout)
            .unwrap();
        let identities = bank.borrow().identities();
        bank.borrow_mut().rewind(false);
        let mut tail = PreparedProgram::with_buffers(resources, Rc::clone(&bank));
        let actual_tail =
            record_separate(&mut tail, &tail_gate, &tail_readout).unwrap();
        assert_eq!(bank.borrow().identities(), identities);
        assert_eq!(
            graph_tensor_address(&actual_full),
            graph_tensor_address(&actual_tail)
        );
        full.run().unwrap();
        tail.run().unwrap();
        device.synchronize().unwrap();
        // SAFETY: Both programs retain all slots and replay serializes bank reuse.
        let mut full_graph =
            unsafe { CapturedGraph::capture(&device, || full.run()) }.unwrap();
        // SAFETY: The tail graph borrows the same retained inputs and bank.
        let mut tail_graph =
            unsafe { CapturedGraph::capture(&device, || tail.run()) }.unwrap();
        assert_eq!(full_graph.allocation_nodes().unwrap(), 0);
        assert_eq!(tail_graph.allocation_nodes().unwrap(), 0);
        for values in [
            &packed_values,
            &packed_values.zeros_like().unwrap(),
            &packed_values,
        ] {
            packed.set(values).unwrap();
            reference.run().unwrap();
            full_graph.replay().unwrap();
            assert_eq!(bits(&actual_full), bits(&want_full));
            tail_graph.replay().unwrap();
            assert_eq!(bits(&actual_tail), bits(&want_tail));
        }
    }
}

/// Automatic fusion is restricted to the measured local dense/shared down
/// geometry. Exact profile controls and other hardware keep separate producers.
#[test]
fn silu_quantization_policy_preserves_unqualified_and_explicit_controls() {
    let base = PrefillPlan {
        requested: Fp8PrefillKernel::Auto,
        hardware: tau_cuda_kernels::Fp8PrefillHardware {
            capability: (12, 0),
            multiprocessors: 36,
            shared_bytes_per_block: 96 * 1024,
        },
        columns: 2560,
        inner: 9216,
        aligned: true,
    };
    assert!(base.prefers_silu_quantization());
    let mut other = base;
    other.columns = 2048;
    other.inner = 512;
    assert!(other.prefers_silu_quantization());
    for change in [0, 1, 2, 3] {
        let mut plan = base;
        match change {
            0 => plan.requested = Fp8PrefillKernel::Baseline,
            1 => plan.hardware.capability = (9, 0),
            2 => plan.hardware.multiprocessors = 64,
            _ => plan.inner = 4096,
        }
        assert!(!plan.prefers_silu_quantization());
    }
}
