use super::*;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

const QWEN3_TEST_MODEL: &str = "/mnt/shared/models/Qwen3-0.6B";

/// Resolves the local Qwen3 artifact used by ignored loader tests.
fn qwen3_test_model_path() -> PathBuf {
    std::env::var("TAU_QWEN3_TEST_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(QWEN3_TEST_MODEL))
}

/// Resolves the generated Qwen3.5 MoE artifact used by loader tests.
fn qwen3_5_moe_test_model_path() -> PathBuf {
    std::env::var("TAU_QWEN3_5_MOE_TEST_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").expect("HOME is not set"))
                .join("work/models/Qwen3.5-MoE-Tiny-Dev")
        })
}

/// Resolves the generated dense Qwen3.5 artifact used by loader tests.
fn qwen3_5_dense_test_model_path() -> PathBuf {
    std::env::var("TAU_QWEN3_5_DENSE_TEST_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").expect("HOME is not set"))
                .join("work/models/Qwen3.8-Dense-Tiny-Dev")
        })
}

/// Verifies full dense-Qwen3 dispatch and model construction against the
/// shared BF16 artifact without running generation.
#[test]
#[ignore = "loads a local 1.5 GB model from /mnt/shared"]
fn loads_shared_qwen3_model() {
    let path = qwen3_test_model_path();
    assert!(
        path.is_dir(),
        "Qwen3 validation model is absent: {}",
        path.display()
    );

    let loaded =
        load_model(&path, &Device::Cpu, ModelDType::F32).unwrap_or_else(|error| {
            panic!(
                "failed to load Qwen3 model from {}: {error}",
                path.display()
            )
        });
    let LoadedModel::Qwen3(loaded) = loaded else {
        panic!("Qwen3 config dispatched to the wrong loaded-model variant")
    };

    assert_eq!(loaded.context_window, 40_960);
    assert_eq!(loaded.dtype, ModelDType::F32);
    assert_eq!(loaded.tokenizer.token_to_id("<|im_start|>"), Some(151_644));
    assert_eq!(loaded.tokenizer.token_to_id("<|im_end|>"), Some(151_645));
    assert!(loaded.generation_config.is_eos_token(151_643));
    assert!(loaded.generation_config.is_eos_token(151_645));
    drop(loaded.model);
}

/// Verifies exact Qwen3.5 MoE dispatch, shared components, and model creation.
#[test]
#[ignore = "loads the local generated Qwen3.5 MoE development model"]
fn loads_generated_qwen3_5_moe_model() {
    let path = qwen3_5_moe_test_model_path();
    assert!(
        path.is_dir(),
        "Qwen3.5 MoE validation model is absent: {}",
        path.display()
    );

    let loaded =
        load_model(&path, &Device::Cpu, ModelDType::F32).unwrap_or_else(|error| {
            panic!(
                "failed to load Qwen3.5 MoE model from {}: {error}",
                path.display()
            )
        });
    let LoadedModel::Qwen3_5Moe(loaded) = loaded else {
        panic!("Qwen3.5 MoE config dispatched to the wrong model variant")
    };

    assert_eq!(loaded.context_window, 4096);
    assert_eq!(loaded.dtype, ModelDType::F32);
    assert_eq!(loaded.tokenizer.token_to_id("<|im_start|>"), Some(248_045));
    assert_eq!(loaded.tokenizer.token_to_id("<|im_end|>"), Some(248_046));
    assert!(loaded.generation_config.is_eos_token(248_044));
    drop(loaded.model);
}

/// Confirms the nested fixture declares BF16 before CPU backend rejection.
#[test]
#[ignore = "reads the local generated Qwen3.5 MoE development model config"]
fn recognizes_generated_qwen3_5_moe_bf16_support() {
    let path = qwen3_5_moe_test_model_path();
    assert!(
        path.is_dir(),
        "Qwen3.5 MoE validation model is absent: {}",
        path.display()
    );

    let error = match load_model(&path, &Device::Cpu, ModelDType::BF16) {
        Ok(_) => panic!("Qwen3.5 MoE unexpectedly executed BF16 on CPU"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        ModelLoadError::UnsupportedDTypeOnDevice {
            requested: ModelDType::BF16,
            ..
        }
    ));
}

/// Loads the complete dense text model through exact shared-loader dispatch.
#[test]
#[ignore = "loads the local generated Qwen3.8 dense development model"]
fn loads_generated_qwen3_5_dense_model() {
    let path = qwen3_5_dense_test_model_path();
    assert!(
        path.is_dir(),
        "Qwen3.5 dense validation model is absent: {}",
        path.display()
    );

    let loaded =
        load_model(&path, &Device::Cpu, ModelDType::F32).unwrap_or_else(|error| {
            panic!(
                "failed to load dense Qwen3.5 model from {}: {error}",
                path.display()
            )
        });
    let LoadedModel::Qwen3_5(loaded) = loaded else {
        panic!("dense Qwen3.5 config dispatched to the wrong model variant")
    };

    assert_eq!(loaded.context_window, 4096);
    assert_eq!(loaded.dtype, ModelDType::F32);
    assert_eq!(loaded.tokenizer.token_to_id("<|im_start|>"), Some(248_045));
    assert_eq!(loaded.tokenizer.token_to_id("<|im_end|>"), Some(248_046));
    assert!(loaded.generation_config.is_eos_token(248_044));
    drop(loaded.model);
}

/// Verifies that near-matching Qwen3 dispatch keys are rejected.
#[test]
fn rejects_non_dense_qwen3_dispatch_keys() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "tau-models-qwen3-dispatch-{}-{unique}",
        std::process::id()
    ));
    fs::create_dir(&root).unwrap();

    for (architecture, model_type) in [
        ("Qwen3ForCausalLM", "llama"),
        ("Qwen3MoeForCausalLM", "qwen3_moe"),
    ] {
        fs::write(
            root.join("config.json"),
            format!(
                r#"{{
                        "architectures": ["{architecture}"],
                        "model_type": "{model_type}"
                    }}"#
            ),
        )
        .unwrap();

        let error = match load_model(&root, &Device::Cpu, ModelDType::F32) {
            Ok(_) => panic!(
                "unsupported Qwen3 dispatch key loaded: \
                     {architecture}/{model_type}"
            ),
            Err(error) => error,
        };
        assert!(
            error
                .to_string()
                .contains("unsupported model architecture/type")
        );
        assert!(error.to_string().contains(architecture));
        assert!(error.to_string().contains(model_type));
    }

    fs::remove_dir_all(&root).unwrap();
}
/// Explicit candidate requests must fail before filesystem access when execution
/// precision/device cannot use them; a BF16 fallback would invalidate comparisons.
#[test]
fn rejects_tiled_fp8_for_cpu_or_unquantized_precision() {
    let options = ModelLoadOptions::default()
        .with_fp8_prefill_kernel(crate::Fp8PrefillKernel::Tiled32x128);
    for dtype in [ModelDType::F32, ModelDType::BF16, ModelDType::FP8] {
        let result = load_model_with_options(
            Path::new("/missing-model"),
            &Device::Cpu,
            dtype,
            options,
        );
        assert!(matches!(result, Err(ModelLoadError::InvalidConfig(message))
            if message.contains("tiled FP8 prefill")));
    }
}
/// Explicit FP8 decode requests must not degrade into another dtype's kernel.
#[test]
fn rejects_fp8_decode_override_before_cpu_checkpoint_access() {
    for dtype in [ModelDType::F32, ModelDType::BF16, ModelDType::FP8] {
        let options = ModelLoadOptions::new()
            .with_fp8_decode_kernel(crate::Fp8DecodeKernel::Pipeline64);
        assert!(
            matches!(load_model_with_options(Path::new("/missing"), &Device::Cpu,
            dtype, options), Err(ModelLoadError::InvalidConfig(message))
            if message.contains("FP8 decode override"))
        );
    }
}

/// A public recurrence request must fail before checkpoint I/O when the runtime
/// cannot execute it. Omission remains distinct from an explicit Auto request.
#[test]
fn rejects_gdn_prefill_warps_before_unsupported_checkpoint_access() {
    use crate::GdnPrefillWarps;
    for dtype in [ModelDType::F32, ModelDType::BF16, ModelDType::FP8] {
        for warps in [
            GdnPrefillWarps::Auto,
            GdnPrefillWarps::One,
            GdnPrefillWarps::Two,
            GdnPrefillWarps::Four,
            GdnPrefillWarps::Eight,
        ] {
            let options = ModelLoadOptions::default().with_gdn_prefill_warps(warps);
            assert!(matches!(load_model_with_options(Path::new("/missing"),
                &Device::Cpu, dtype, options),
                Err(ModelLoadError::InvalidConfig(message))
                    if message.contains("GDN prefill warp override")));
        }
    }
    assert!(matches!(
        load_model_with_options(
            Path::new("/missing"),
            &Device::Cpu,
            ModelDType::F32,
            ModelLoadOptions::default()
        ),
        Err(ModelLoadError::InvalidModelDir(_))
    ));
}

/// Supported warp requests reach ordinary checkpoint validation for both weight
/// dtypes; unsupported dtype/backend requests fail before opening model files.
#[test]
fn gdn_warps_share_bf16_fp8_cuda_preflight() {
    let device = Device::new_cuda(0).unwrap();
    for dtype in [ModelDType::BF16, ModelDType::FP8] {
        for count in ["auto", "1", "2", "4", "8"] {
            let options = ModelLoadOptions::default()
                .with_gdn_prefill_warps(count.parse().unwrap());
            assert!(matches!(
                load_model_with_options(Path::new("/missing"), &device, dtype, options),
                Err(ModelLoadError::InvalidModelDir(_))
            ));
            assert!(matches!(load_model_with_options(Path::new("/missing"),
                &device, dtype, options.with_optimize_kernel(false)),
                Err(ModelLoadError::InvalidConfig(message))
                    if message.contains("GDN prefill warp override")));
        }
    }
}

/// FP8 grouping overrides cannot silently become ordinary CPU/BF16 execution.
#[test]
fn rejects_grouped_fp8_override_before_cpu_checkpoint_access() {
    for dtype in [ModelDType::F32, ModelDType::BF16, ModelDType::FP8] {
        let options =
            ModelLoadOptions::new().with_fp8_moe_config(crate::Fp8MoeConfig {
                prefill: crate::Fp8MoeKernel::Grouped64,
                decode: crate::Fp8MoeKernel::Grouped64,
            });
        assert!(
            matches!(load_model_with_options(Path::new("/missing"),&Device::Cpu,
            dtype,options),Err(ModelLoadError::InvalidConfig(message))
            if message.contains("grouped FP8 MoE override"))
        );
    }
}

/// Explicit attention tuning cannot be silently ignored on CPU or another dtype.
#[test]
fn rejects_fp8_attention_tiles_before_cpu_checkpoint_access() {
    let request = crate::Fp8DecodeAttentionConfig::new(Some(128), None).unwrap();
    for dtype in [ModelDType::F32, ModelDType::BF16, ModelDType::FP8] {
        let options = ModelLoadOptions::new().with_fp8_decode_attention(request);
        assert!(matches!(load_model_with_options(Path::new("/missing"),
            &Device::Cpu,dtype,options),Err(ModelLoadError::InvalidConfig(message))
                if message.contains("FP8 attention tile override")));
    }
    for size in [
        crate::AttentionBlockSize::Tokens64,
        crate::AttentionBlockSize::Tokens256,
    ] {
        let options = ModelLoadOptions::new().with_attention_block_size(size);
        assert!(matches!(load_model_with_options(Path::new("/missing"),
            &Device::Cpu, ModelDType::FP8, options),
            Err(ModelLoadError::InvalidConfig(message))
                if message.contains("FP8 attention tile override")));
    }
}
