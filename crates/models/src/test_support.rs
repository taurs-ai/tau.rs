//! Timing/readback scaffolding for isolated model-state and graph tests.

use candle::{DType, IndexOp, Tensor};
use tau_metrics::timing::DecodeTimer;

thread_local! {
    static GDN_CONFIGURATION_OBSERVATIONS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Counts entry into the optional configuration observer in test builds only.
/// Full model gates use this to detect accidental observer calls with tracing off.
pub(crate) fn record_gdn_configuration_observation() {
    GDN_CONFIGURATION_OBSERVATIONS.with(|count| count.set(count.get() + 1));
}

/// Exercises the real model's tracing propagation before numerical execution.
/// Disabling tracing must not enter GDN's observer; enabling it must exercise the
/// observer so a permanently disabled or unused diagnostic cannot pass this gate.
pub(crate) fn check_gdn_tracing_gate(mut set: impl FnMut(bool)) {
    let before = GDN_CONFIGURATION_OBSERVATIONS.get();
    set(false);
    assert_eq!(GDN_CONFIGURATION_OBSERVATIONS.get(), before);
    set(true);
    let enabled = GDN_CONFIGURATION_OBSERVATIONS.get();
    assert!(enabled > before);
    set(false);
    assert_eq!(GDN_CONFIGURATION_OBSERVATIONS.get(), enabled);
}

/// Selects exact construction profiles for shared model/state regression gates.
/// BF16/FP8 recurrence and FP8 projection tests use the ordinary model-load
/// options; only test construction reads these controls, before eager execution
/// or graph capture. Omitted controls preserve production automatic selection.
pub(crate) fn profile_load_options() -> crate::ModelLoadOptions {
    let mut options =
        crate::ModelLoadOptions::default().with_native_decode_attention(true);
    if let Ok(value) = std::env::var("TAU_TEST_GDN_PREFILL_WARPS") {
        options = options.with_gdn_prefill_warps(value.parse().unwrap());
    }
    if let Ok(value) = std::env::var("TAU_TEST_FP8_DECODE_KERNEL") {
        options = options.with_fp8_decode_kernel(value.parse().unwrap());
    }
    options
}

/// Reads model logits with explicit measurement boundaries, without importing
/// engine sampling policy. Engine tests exercise the actual generation helper.
pub(crate) fn timed_logits(output: &Tensor, timer: &mut DecodeTimer) -> Vec<f32> {
    timer.begin_conversion().unwrap();
    let converted = output.i((0, 0)).unwrap().to_dtype(DType::F32).unwrap();
    timer.begin_readback().unwrap();
    let values = converted.to_vec1::<f32>().unwrap();
    drop(converted);
    timer.end_readback(values.len());
    values
}

pub(crate) mod tensor_capture;
