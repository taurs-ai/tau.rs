//! Prepared SwiGLU vector policies with dynamic inputs and graph replay.

use super::silu_and_mul_cuda;
use crate::components::{CapturedGraph, PreparedProgram};
use candle::{DType, Tensor};
use tau_cuda_kernels::SiluAndMulBf16Prefill;

/// The eager and prepared dense prefill selectors share the same arithmetic.
/// Changing the packed input after capture catches a stale vector readout.
#[test]
fn vectorized_bf16_swiglu_matches_scalar_and_poisoned_replay() {
    // SAFETY: This test retains all input and output buffers on one private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    for (rows, width, offset) in [
        (1, 9216, 0),
        (2, 9216, 0),
        (3, 17408, 0),
        (7, 17416, 0),
        (7, 17417, 0),
        (9, 9216, 1),
        (9, 9216, 8),
        (255, 80, 0),
        (256, 80, 0),
        (257, 80, 0),
    ] {
        let count = rows * width * 2;
        let storage = candle::Var::zeros(count + offset, DType::BF16, &device).unwrap();
        let input = storage
            .narrow(0, offset, count)
            .unwrap()
            .reshape((1, rows, 2 * width))
            .unwrap();
        let data = |phase: usize| {
            Tensor::from_vec(
                (0..count + offset)
                    .map(|i| (((i * 47 + phase * 31) % 383) as f32 - 191.) / 11.)
                    .collect::<Vec<_>>(),
                count + offset,
                &device,
            )
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap()
        };
        let bits = |tensor: &Tensor| {
            tensor
                .flatten_all()
                .unwrap()
                .to_vec1::<half::bf16>()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        for preference in [
            SiluAndMulBf16Prefill::Vector8,
            SiluAndMulBf16Prefill::Vector16,
        ] {
            storage.set(&data(7)).unwrap();
            let mut program = PreparedProgram::new(&device).unwrap();
            let output = program
                .silu_with_prefill_vector(&input, Some(preference))
                .unwrap();
            program.run().unwrap();
            let scalar = silu_and_mul_cuda(&input, None).unwrap();
            assert_eq!(
                bits(&output),
                bits(&scalar),
                "prepared {rows}x{width} at {offset}"
            );
            // SAFETY: The program owns the stable packed input and output slots.
            let mut graph =
                unsafe { CapturedGraph::capture(&device, || program.run()) }.unwrap();
            assert_eq!(graph.allocation_nodes().unwrap(), 0);
            for phase in [7, 31, 7] {
                storage.set(&data(phase)).unwrap();
                let scalar = silu_and_mul_cuda(&input, None).unwrap();
                let eager = silu_and_mul_cuda(&input, Some(preference)).unwrap();
                assert_eq!(
                    bits(&eager),
                    bits(&scalar),
                    "eager {rows}x{width} at {offset}"
                );
                PreparedProgram::zero_now(&output).unwrap();
                graph.replay().unwrap();
                graph.synchronize().unwrap();
                assert_eq!(
                    bits(&output),
                    bits(&scalar),
                    "replay {rows}x{width} at {offset}"
                );
            }
        }
    }
}
