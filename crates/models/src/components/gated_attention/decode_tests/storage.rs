//! FP8 model attention preserves BF16 score and probability storage. One-hot
//! Q and one nonzero V token per coordinate isolate these boundaries from
//! vendor reduction order; unused KV is poisoned and replay changes positions.

use super::*;
use crate::components::{CapturedGraph, PreparedProgram, write_metadata};
use candle::Var;
#[path = "storage/controls.rs"]
mod controls;
#[path = "storage/replay.rs"]
mod replay;

/// Widens stored values for bitwise comparison, preserving signed zero. Poison
/// outside live views is also compared by bits instead of NaN float equality.
fn bits(t: &Tensor) -> Vec<u32> {
    values(t).iter().map(|v| v.to_bits()).collect()
}

/// Isolates a trained attention context from upstream quantization/state. The
/// explicit operand capture comes from unchanged eager FP8 execution; this test
/// never regenerates a golden or uses a candidate's output as its reference.
#[test]
#[ignore = "requires explicit trained attention operands and CUDA GPU 0"]
fn prepared_fp8_attention_replays_trained_boundary() {
    // SAFETY: All tensors and operations belong to this private stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    let tensors = candle::safetensors::load(
        std::env::var("TAU_FP8_ATTENTION_OPERANDS").unwrap(),
        &device,
    )
    .unwrap();
    let layer =
        std::env::var("TAU_FP8_ATTENTION_LAYER").unwrap_or_else(|_| "3".to_owned());
    let get = |name: &str| &tensors[&format!("layer-{layer}-attention-{name}")];
    let q = get("query");
    let k = get("key");
    let v = get("value");
    let (heads, kv_heads, dim, capacity) = (
        q.dim(1).unwrap(),
        k.dim(1).unwrap(),
        q.dim(3).unwrap(),
        k.dim(2).unwrap(),
    );
    let metadata = Tensor::zeros(2, DType::U32, &device).unwrap();
    write_metadata(&metadata, [0, capacity as u32 - 1]).unwrap();
    let mut program = PreparedProgram::new(&device).unwrap();
    let output = program
        .attention_fused_with_bf16_stores(
            q, k, v, &metadata, heads, kv_heads, dim, capacity, false,
        )
        .unwrap();
    program.run().unwrap();
    let actual = values(&output);
    let expected = values(get("context"));
    let error = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| f64::from(a - b).powi(2))
        .sum::<f64>();
    let norm = expected.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>();
    let relative = (error / norm).sqrt();
    for (i, (a, b)) in actual
        .iter()
        .zip(&expected)
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .take(16)
    {
        eprintln!("context[{i}] prepared={a} eager={b}");
    }
    eprintln!(
        "trained attention relative RMS {relative}; differing coordinates {}",
        actual.iter().zip(&expected).filter(|(a, b)| a != b).count()
    );
    assert!(relative <= 1e-3);
    assert!(
        actual.iter().zip(&expected).all(|(a, b)| a == b),
        "trained attention storage boundary differs"
    );
}

/// Gates the native-FP8 prepared context against ordinary BF16 matmul/softmax,
/// over all supported head widths, grouped heads, cache layouts and capacity
/// limits. Every probability boundary must agree exactly in this isolated case.
#[test]
fn prepared_fp8_attention_preserves_eager_bf16_storage_boundaries() {
    // SAFETY: All tensors, updates and graphs use one private serialized stream.
    let device = unsafe { crate::components::new_capture_device(0) }.unwrap();
    // Racecheck retains per-thread shared-memory histories. Its bounded run
    // keeps every width/layout, with one head and bounded capacity/live prefixes.
    // Ordinary, memcheck and synccheck runs retain full capacity coverage.
    let bounded = std::env::var_os("TAU_TEST_ATTENTION_SANITIZER_SMALL").is_some();
    for (kv_heads, groups, dim, capacity) in
        [(1, 1, 64, 1), (2, 4, 128, 257), (1, 6, 256, 8192)]
    {
        for transposed in [false, true] {
            check_stores(
                &device,
                if bounded { 1 } else { kv_heads },
                if bounded { 1 } else { groups },
                dim,
                if bounded { capacity.min(258) } else { capacity },
                transposed,
            );
        }
    }
}

/// Retains one operation list and verifies each live prefix before reusing its
/// slots. Updates happen outside capture and keep every allocation address fixed.
fn check_stores(
    device: &Device,
    kv_heads: usize,
    groups: usize,
    dim: usize,
    capacity: usize,
    transposed: bool,
) {
    let heads = kv_heads * groups;
    let mut query = vec![0f32; heads * dim];
    for head in 0..heads {
        query[head * dim + head % dim] = 8.;
    }
    let q = Tensor::from_vec(query, (1, heads, 1, dim), device)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let key = Tensor::from_vec(
        random_values(kv_heads * capacity * dim, 7),
        (1, kv_heads, capacity, dim),
        device,
    )
    .unwrap()
    .to_dtype(DType::BF16)
    .unwrap();
    let mut value = vec![0f32; kv_heads * capacity * dim];
    for head in 0..kv_heads {
        for d in 0..dim {
            value[(head * capacity + d % capacity) * dim + d] = (d % 17) as f32 / 8.;
        }
    }
    let value = Tensor::from_vec(value, key.shape(), device)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let key_shape = if transposed {
        vec![1, kv_heads, dim, capacity]
    } else {
        key.dims().to_vec()
    };
    let cached_key = Var::zeros(key_shape, DType::BF16, device).unwrap();
    let cached_value = Var::zeros(value.shape(), DType::BF16, device).unwrap();
    let metadata = Tensor::zeros(2, DType::U32, device).unwrap();
    let mut program = PreparedProgram::new(device).unwrap();
    let output = program
        .attention_fused_with_bf16_stores(
            &q,
            &cached_key,
            &cached_value,
            &metadata,
            heads,
            kv_heads,
            dim,
            capacity,
            transposed,
        )
        .unwrap();
    program.run().unwrap();
    device.synchronize().unwrap();
    // SAFETY: The warmed program retains all slots and outlives this graph.
    let mut graph =
        unsafe { CapturedGraph::capture(device, || program.run()) }.unwrap();
    assert_eq!(graph.allocation_nodes().unwrap(), 0);
    for length in [
        1,
        capacity.min(4),
        capacity.min(65),
        capacity.min(257),
        if std::env::var_os("TAU_TEST_ATTENTION_SANITIZER_SMALL").is_some() {
            capacity.min(258)
        } else {
            capacity
        },
        1,
    ] {
        let k = key.narrow(2, 0, length).unwrap().contiguous().unwrap();
        let v = value.narrow(2, 0, length).unwrap().contiguous().unwrap();
        for cache in [&cached_key, &cached_value] {
            cache
                .set(
                    &Tensor::full(f32::NAN, cache.shape(), device)
                        .unwrap()
                        .to_dtype(DType::BF16)
                        .unwrap(),
                )
                .unwrap();
        }
        if transposed {
            cached_key
                .slice_set(&k.transpose(2, 3).unwrap().contiguous().unwrap(), 3, 0)
                .unwrap();
        } else {
            cached_key.slice_set(&k, 2, 0).unwrap();
        }
        cached_value.slice_set(&v, 2, 0).unwrap();
        write_metadata(&metadata, [0, length as u32 - 1]).unwrap();
        graph.replay().unwrap();
        let k = candle_transformers::utils::repeat_kv(k, groups)
            .unwrap()
            .transpose(2, 3)
            .unwrap()
            .contiguous()
            .unwrap();
        let v = candle_transformers::utils::repeat_kv(v, groups)
            .unwrap()
            .contiguous()
            .unwrap();
        let scores = (q.matmul(&k).unwrap() * (1. / (dim as f64).sqrt())).unwrap();
        let probabilities =
            candle_nn::ops::softmax_last_dim(&scores.to_dtype(DType::F32).unwrap())
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
        let expected = probabilities.matmul(&v).unwrap();
        assert_eq!(
            values(&output),
            values(&expected),
            "prefix {length}, head dim {dim}, transposed {transposed}"
        );
    }
}

/// Confirms native tiling was recorded in the real graph before interpreting
/// correctness or timing results. Zero tiles retain the mechanical ownership.
fn expected_launches(
    heads: usize,
    dim: usize,
    capacity: usize,
    mode: tau_cuda_kernels::DecodeAttentionExecution,
    profile: tau_cuda_kernels::DecodeAttentionProfile,
) -> Vec<([u32; 3], [u32; 3])> {
    use tau_cuda_kernels::DecodeAttentionExecution as Mode;
    if mode == Mode::ObservedFused {
        return vec![([heads as u32, 1, 1], [256, 1, 1])];
    }
    let context = if profile.context_tile() == 0 {
        capacity
    } else {
        profile.context_tile() as usize
    };
    let features = if profile.feature_tile() == 0 {
        dim
    } else {
        profile.feature_tile() as usize
    };
    let threads = if mode == Mode::PartialThreePass {
        profile.feature_tile() as u32 * 8
    } else if profile.feature_tile() == 0 {
        256
    } else {
        profile.feature_tile() as u32
    };
    let mut result = vec![
        (
            [heads as u32, capacity.div_ceil(context) as u32, 1],
            [256, 1, 1],
        ),
        ([heads as u32, 1, 1], [32, 1, 1]),
        (
            [heads as u32, dim.div_ceil(features) as u32, 1],
            [threads, 1, 1],
        ),
    ];
    result.sort();
    result
}
