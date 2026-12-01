//! Factory contracts for the shared causal engine.

use super::*;

#[test]
fn graph_policy_rejects_capture_on_cpu_before_model_loading() {
    let error = |mode| {
        load_model_engine_with_runtime_options(
            "/absent/model",
            Device::Cpu,
            ModelDType::F32,
            EngineOptions::new().with_cuda_graph(mode),
        )
        .err()
        .unwrap()
        .to_string()
    };
    assert!(
        error(crate::CudaGraphMode::None).contains("model path is not a directory")
    );
    for mode in [crate::CudaGraphMode::Layer, crate::CudaGraphMode::Full] {
        assert!(error(mode).contains("requires CUDA"));
    }
}

/// Rejects unsupported graph families without changing the caller device policy.
#[test]
fn graph_policy_rejects_unsupported_families() {
    let device = Device::new_cuda(0).expect("graph factory test requires CUDA GPU 0");
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "tau-engine-unsupported-graph-model-{}-{unique}",
        std::process::id()
    ));
    fs::create_dir(&root).unwrap();
    for (architecture, model_type) in [
        ("Qwen3ForCausalLM", "qwen3"),
        ("Qwen3_5MoeForCausalLM", "qwen3_5_moe_text"),
        ("Qwen3_5ForConditionalGeneration", "qwen3_5_moe"),
    ] {
        fs::write(
            root.join("config.json"),
            serde_json::json!({
                "architectures": [architecture],
                "model_type": model_type,
                "torch_dtype": "bfloat16",
            })
            .to_string(),
        )
        .unwrap();
        for dtype in [ModelDType::F32, ModelDType::BF16] {
            for optimize_kernel in [false, true] {
                let error = |mode| {
                    load_model_engine_with_runtime_options(
                        &root,
                        device.clone(),
                        dtype,
                        EngineOptions::new()
                            .with_cuda_graph(mode)
                            .with_optimize_kernel(optimize_kernel),
                    )
                    .err()
                    .expect("incomplete fixture must fail ordinary loader validation")
                    .to_string()
                };
                assert!(!error(crate::CudaGraphMode::None).contains("--cuda-graph"));
                for mode in [crate::CudaGraphMode::Layer, crate::CudaGraphMode::Full] {
                    assert!(error(mode).contains("is unavailable"));
                }
            }
        }
    }
    assert!(device.as_cuda_device().unwrap().is_event_tracking());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn bf16_gdn_startup_validates_chunk_policy_before_weights_or_graphs() {
    let device = Device::new_cuda(0).expect("graph factory test requires CUDA GPU 0");
    let root = std::env::temp_dir()
        .join(format!("tau-engine-gdn-limit-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    fs::write(root.join("config.json"), r#"{"architectures":["Qwen3_5MoeForConditionalGeneration"],"model_type":"qwen3_5_moe","torch_dtype":"bfloat16","text_config":{"layer_types":["linear_attention"]}}"#).unwrap();
    for mode in [
        crate::CudaGraphMode::None,
        crate::CudaGraphMode::Layer,
        crate::CudaGraphMode::Full,
    ] {
        for size in [None, Some(257), Some(2048)] {
            let mut options = EngineOptions::new()
                .with_cuda_graph(mode)
                .with_native_gdn_prefill(true);
            if let Some(size) = size {
                options = options.with_prefill_chunk_size(size);
            }
            let error = load_model_engine_with_runtime_options(
                &root,
                device.clone(),
                ModelDType::BF16,
                options,
            )
            .err()
            .unwrap();
            assert!(
                error.to_string().contains(
                    "Tau's native chunked gdn accepts prefill chunk size up to 256"
                ),
                "{error}"
            );
        }
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn zero_prefill_chunk_size_is_rejected_before_loading() {
    let error = load_model_engine_with_runtime_options(
        "/absent",
        Device::Cpu,
        ModelDType::F32,
        EngineOptions::new().with_prefill_chunk_size(0),
    )
    .err()
    .unwrap();
    assert!(
        error
            .to_string()
            .contains("prefill chunk size must be positive")
    );
}

#[test]
fn explicit_bf16_attention_geometry_including_default_requires_prepared_decode() {
    for tile in [
        crate::AttentionBlockSize::Tokens64,
        crate::AttentionBlockSize::Tokens128,
    ] {
        let error = load_model_engine_with_runtime_options(
            "/absent",
            Device::Cpu,
            ModelDType::F32,
            EngineOptions::new().with_attention_block_size(tile),
        )
        .err()
        .unwrap();
        assert!(
            error
                .to_string()
                .contains("explicit attention block size requires")
        );
    }
}

/// Shared FP8 token tiles, including explicit 64, must fail preflight rather than
/// accessing a checkpoint on an unsupported device. BF16 keeps its existing gate.
#[test]
fn shared_fp8_attention_geometry_is_rejected_before_cpu_loading() {
    for size in [
        crate::AttentionBlockSize::Tokens64,
        crate::AttentionBlockSize::Tokens256,
    ] {
        let error = load_model_engine_with_runtime_options(
            "/absent",
            Device::Cpu,
            ModelDType::FP8,
            EngineOptions::new().with_attention_block_size(size),
        )
        .err()
        .unwrap();
        assert!(error.to_string().contains("FP8 attention tile override"));
    }
}

/// Qwen2 checkpoints are rejected before reading model weights or tokenizers.
#[test]
fn rejects_retired_qwen2_model_family() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "tau-engine-unsupported-model-{}-{unique}",
        std::process::id()
    ));
    fs::create_dir(&root).unwrap();
    fs::write(
        root.join("config.json"),
        r#"{
            "architectures": ["Qwen2ForCausalLM"],
            "model_type": "qwen2"
        }"#,
    )
    .unwrap();

    let result = load_model_engine(&root, Device::Cpu);
    fs::remove_dir_all(&root).unwrap();

    match result {
        Ok(_) => panic!("unsupported model family unexpectedly loaded"),
        Err(error) => {
            assert!(error.to_string().contains(
                "unsupported model architecture/type: Qwen2ForCausalLM/qwen2"
            ))
        }
    }
}

/// Rejects BF16 when the checkpoint metadata declares only F32 support.
#[test]
fn rejects_bf16_for_a_model_that_does_not_declare_it() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "tau-engine-unsupported-dtype-{}-{unique}",
        std::process::id()
    ));
    fs::create_dir(&root).unwrap();
    fs::write(
        root.join("config.json"),
        r#"{
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "torch_dtype": "float32"
        }"#,
    )
    .unwrap();

    let result = load_model_engine_with_dtype(&root, Device::Cpu, ModelDType::BF16);
    fs::remove_dir_all(&root).unwrap();

    match result {
        Ok(_) => panic!("unsupported dtype unexpectedly loaded"),
        Err(ModelLoadError::UnsupportedDType {
            requested: ModelDType::BF16,
            supported,
            ..
        }) => assert_eq!(supported, vec![ModelDType::F32]),
        Err(error) => panic!("unexpected model load error: {error}"),
    }
}
