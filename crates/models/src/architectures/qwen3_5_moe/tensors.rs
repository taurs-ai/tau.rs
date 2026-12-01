//! Safetensors-header validation for Qwen3.5 MoE text execution.
//!
//! The validator checks every tensor consumed by the causal/individual-expert and
//! conditional-generation/packed-expert constructors before Candle allocates model
//! weights. Vision, MTP, and other auxiliary subtrees remain accepted and lazy.

use super::config::{
    LoadedQwen3_5MoeConfig, Qwen3_5MoeCheckpointKind, Qwen3_5MoeConfig,
};
use crate::architectures::qwen3_5_common::hybrid_text_tensor_specs;
use crate::loader::checkpoint::tensor_contract::{
    TensorSpec, validate_tensor_contract,
};
use crate::{ModelLoadError, ModelShard};

/// Derives and validates the text parameters for any supported storage precision.
/// Runtime construction uses this contract for each precision; quantization
/// adds eligible projection/companion rules to the same header validation flow.
pub(crate) fn validate_weight_contract(
    config: &LoadedQwen3_5MoeConfig,
    shards: &[ModelShard],
    quantization: Option<&crate::fp8::Fp8Config>,
) -> Result<(), ModelLoadError> {
    let required = required_tensors(config);
    validate_tensor_contract(
        "Qwen3.5 MoE",
        config.weight_dtype,
        shards,
        &required,
        quantization,
    )
}

/// Derives the complete text contract for the selected wrapper and expert layout.
fn required_tensors(config: &LoadedQwen3_5MoeConfig) -> Vec<TensorSpec> {
    let model = &config.model;
    let hybrid = &model.hybrid;
    let model_prefix = match config.checkpoint_kind {
        Qwen3_5MoeCheckpointKind::CausalLm => "model",
        Qwen3_5MoeCheckpointKind::ConditionalGeneration => "model.language_model",
    };
    hybrid_text_tensor_specs(hybrid, model_prefix, |required, prefix| {
        add_sparse_moe_requirements(required, model, config.checkpoint_kind, prefix);
    })
}

/// Adds the router, routed experts, shared expert, and shared gate requirements.
fn add_sparse_moe_requirements(
    required: &mut Vec<TensorSpec>,
    config: &Qwen3_5MoeConfig,
    checkpoint_kind: Qwen3_5MoeCheckpointKind,
    layer_prefix: &str,
) {
    let hybrid = &config.hybrid;
    let prefix = format!("{layer_prefix}.mlp");
    required.push(TensorSpec::new(
        format!("{prefix}.gate.weight"),
        vec![config.num_experts, hybrid.hidden_size],
    ));
    for (name, shape) in [
        (
            "shared_expert.gate_proj.weight",
            vec![config.shared_expert_intermediate_size, hybrid.hidden_size],
        ),
        (
            "shared_expert.up_proj.weight",
            vec![config.shared_expert_intermediate_size, hybrid.hidden_size],
        ),
        (
            "shared_expert.down_proj.weight",
            vec![hybrid.hidden_size, config.shared_expert_intermediate_size],
        ),
        ("shared_expert_gate.weight", vec![1, hybrid.hidden_size]),
    ] {
        let spec = TensorSpec::new(format!("{prefix}.{name}"), shape);
        required.push(if name.starts_with("shared_expert.") {
            spec.with_fp8_storage()
        } else {
            spec
        });
    }

    let experts_prefix = format!("{prefix}.experts");
    match checkpoint_kind {
        Qwen3_5MoeCheckpointKind::CausalLm => {
            for expert_index in 0..config.num_experts {
                let expert_prefix = format!("{experts_prefix}.{expert_index}");
                for (name, shape) in [
                    (
                        "gate_proj.weight",
                        vec![config.moe_intermediate_size, hybrid.hidden_size],
                    ),
                    (
                        "up_proj.weight",
                        vec![config.moe_intermediate_size, hybrid.hidden_size],
                    ),
                    (
                        "down_proj.weight",
                        vec![hybrid.hidden_size, config.moe_intermediate_size],
                    ),
                ] {
                    required.push(
                        TensorSpec::new(format!("{expert_prefix}.{name}"), shape)
                            .with_fp8_storage(),
                    );
                }
            }
        }
        Qwen3_5MoeCheckpointKind::ConditionalGeneration => {
            required.push(
                TensorSpec::new(
                    format!("{experts_prefix}.gate_up_proj"),
                    vec![
                        config.num_experts,
                        2 * config.moe_intermediate_size,
                        hybrid.hidden_size,
                    ],
                )
                .with_fp8_storage(),
            );
            required.push(
                TensorSpec::new(
                    format!("{experts_prefix}.down_proj"),
                    vec![
                        config.num_experts,
                        hybrid.hidden_size,
                        config.moe_intermediate_size,
                    ],
                )
                .with_fp8_storage(),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::architectures::qwen3_5_moe::config::{
        ARCHITECTURE, CONDITIONAL_ARCHITECTURE, CONDITIONAL_MODEL_TYPE, MODEL_TYPE,
        load_qwen3_5_moe_config,
    };
    use crate::safetensors::load_safetensors_shards;
    use serde_json::{Value, json};
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    /// Builds valid shared text metadata for MoE tensor-contract tests.
    fn valid_text_config() -> Value {
        json!({
            "architectures": [ARCHITECTURE],
            "model_type": MODEL_TYPE,
            "dtype": "bfloat16",
            "vocab_size": 64,
            "hidden_size": 16,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "attention_bias": false,
            "attention_dropout": 0.0,
            "hidden_act": "silu",
            "max_position_embeddings": 128,
            "rms_norm_eps": 0.000001,
            "use_cache": true,
            "tie_word_embeddings": false,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.5
            },
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "moe_intermediate_size": 4,
            "shared_expert_intermediate_size": 4,
            "num_experts_per_tok": 2,
            "num_experts": 8,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention"
            ]
        })
    }

    /// Writes wrapper metadata for the selected MoE checkpoint layout.
    fn temporary_config(kind: Qwen3_5MoeCheckpointKind) -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "tau-models-qwen3-5-moe-tensors-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir(&root).unwrap();
        let contents = match kind {
            Qwen3_5MoeCheckpointKind::CausalLm => valid_text_config(),
            Qwen3_5MoeCheckpointKind::ConditionalGeneration => json!({
                "architectures": [CONDITIONAL_ARCHITECTURE],
                "model_type": CONDITIONAL_MODEL_TYPE,
                "tie_word_embeddings": false,
                "text_config": valid_text_config(),
                "vision_config": { "model_type": "qwen3_5_moe_vision" }
            }),
        };
        fs::write(root.join("config.json"), contents.to_string()).unwrap();
        root
    }

    /// Loads one generated MoE configuration and removes its temporary directory.
    fn loaded_config(kind: Qwen3_5MoeCheckpointKind) -> LoadedQwen3_5MoeConfig {
        let root = temporary_config(kind);
        let (architecture, model_type) = match kind {
            Qwen3_5MoeCheckpointKind::CausalLm => (ARCHITECTURE, MODEL_TYPE),
            Qwen3_5MoeCheckpointKind::ConditionalGeneration => {
                (CONDITIONAL_ARCHITECTURE, CONDITIONAL_MODEL_TYPE)
            }
        };
        let config = load_qwen3_5_moe_config(&root, architecture, model_type).unwrap();
        fs::remove_dir_all(root).unwrap();
        config
    }

    /// Verifies tensor requirements for causal checkpoints with individual experts.
    #[test]
    fn derives_causal_individual_expert_contract() {
        let config = loaded_config(Qwen3_5MoeCheckpointKind::CausalLm);
        let required = required_tensors(&config);
        assert!(required.iter().any(|requirement| {
            requirement.name() == "model.layers.0.mlp.experts.7.gate_proj.weight"
                && requirement.shape() == [4, 16]
        }));
        assert!(
            !required.iter().any(|requirement| requirement
                .name()
                .ends_with("experts.gate_up_proj"))
        );
    }

    /// Verifies tensor requirements for conditional checkpoints with packed experts.
    #[test]
    fn derives_conditional_packed_expert_contract() {
        let config = loaded_config(Qwen3_5MoeCheckpointKind::ConditionalGeneration);
        let required = required_tensors(&config);
        assert!(required.iter().any(|requirement| {
            requirement.name()
                == "model.language_model.layers.0.mlp.experts.gate_up_proj"
                && requirement.shape() == [8, 8, 16]
        }));
        assert!(
            !required.iter().any(|requirement| requirement
                .name()
                .contains("mlp.experts.0.gate_proj"))
        );
    }

    /// Frozen source identities and sparse scalar observations from the saved
    /// production checkpoint, captured independently with PyTorch on CPU.
    #[derive(serde::Deserialize)]
    struct StorageReference {
        config_sha256: String,
        index_sha256: String,
        shard_count: usize,
        tensor_count: usize,
        tensor_bytes: usize,
        cases: Vec<StorageSamples>,
    }

    /// A bounded sample of one serialized tensor, used to verify mmap ranges,
    /// dtype decoding and expert-bank offsets without loading the whole model.
    #[derive(serde::Deserialize)]
    struct StorageSamples {
        name: String,
        shard: String,
        shape: Vec<usize>,
        indices: Vec<usize>,
        bf16_bits: Vec<u16>,
        f32_bits: Vec<u32>,
    }

    /// Checks the saved BF16 source through the same borrowed-payload reader
    /// used by FP8 preflight. This verifies the complete text header contract and
    /// samples every shard; it does not construct layers or run inference.
    #[test]
    #[ignore = "reads the local full Qwen3.6 BF16 checkpoint on CPU"]
    fn reads_saved_qwen3_6_bf16_checkpoint() {
        use crate::safetensors::validate_safetensors_index;
        use crate::{ModelDType, WeightDType, load_model_config};
        use sha2::{Digest, Sha256};
        use std::collections::HashSet;

        let root = std::env::var("TAU_QWEN3_6_STORAGE_TEST_MODEL")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                PathBuf::from(std::env::var("HOME").expect("HOME is not set"))
                    .join("work/models/Qwen3.6-35B-A3B")
            });
        let reference: StorageReference = serde_json::from_str(include_str!(
            "tests/fixtures/qwen3_6_bf16_storage.json"
        ))
        .unwrap();
        for (file, expected) in [
            ("config.json", &reference.config_sha256),
            ("model.safetensors.index.json", &reference.index_sha256),
        ] {
            let actual =
                format!("{:x}", Sha256::digest(fs::read(root.join(file)).unwrap()));
            assert_eq!(&actual, expected, "source identity changed: {file}");
        }
        let metadata = load_model_config(&root).unwrap();
        assert!(metadata.quantization.is_none());
        let config = load_qwen3_5_moe_config(
            &root,
            &metadata.architecture,
            &metadata.model_type,
        )
        .unwrap();
        assert_eq!(config.model.hybrid.num_hidden_layers, 40);
        assert_eq!(config.weight_dtype, ModelDType::BF16);
        let shards = load_safetensors_shards(&root).unwrap();
        validate_safetensors_index(&root, &shards).unwrap();
        validate_weight_contract(&config, &shards, None).unwrap();
        assert_eq!(shards.len(), reference.shard_count);
        let tensors = shards
            .iter()
            .flat_map(|shard| shard.tensors())
            .collect::<Vec<_>>();
        assert_eq!(tensors.len(), reference.tensor_count);
        assert!(
            tensors
                .iter()
                .all(|t| t.weight_dtype() == Some(WeightDType::BF16))
        );
        assert_eq!(
            tensors.iter().map(|t| t.byte_len()).sum::<usize>(),
            reference.tensor_bytes
        );

        let mut sampled_shards = HashSet::new();
        let mut scalar_count = 0;
        for sample in &reference.cases {
            let shard = shards
                .iter()
                .find(|shard| {
                    shard.path().file_name().unwrap() == sample.shard.as_str()
                })
                .unwrap();
            sampled_shards.insert(&sample.shard);
            let tensor = shard.tensor(&sample.name).unwrap();
            assert_eq!(tensor.info().shape(), sample.shape);
            assert_eq!(sample.indices.len(), sample.bf16_bits.len());
            assert_eq!(sample.indices.len(), sample.f32_bits.len());
            for ((&index, &bits), &expected) in sample
                .indices
                .iter()
                .zip(&sample.bf16_bits)
                .zip(&sample.f32_bits)
            {
                let bytes = &tensor.data()[index * 2..][..2];
                let actual = u16::from_le_bytes([bytes[0], bytes[1]]);
                assert_eq!(actual, bits, "raw BF16: {}[{index}]", sample.name);
                assert_eq!(
                    half::bf16::from_bits(actual).to_f32().to_bits(),
                    expected,
                    "decoded F32: {}[{index}]",
                    sample.name
                );
                scalar_count += 1;
            }
        }
        assert_eq!(sampled_shards.len(), reference.shard_count);
        println!(
            "Saved BF16 checkpoint: {} shards, {} tensors, {} payload bytes; \
                  {scalar_count} scalar samples match PyTorch across {} tensors.",
            shards.len(),
            tensors.len(),
            reference.tensor_bytes,
            reference.cases.len()
        );
    }

    /// Resolves the generated MoE artifact used by the ignored contract test.
    fn local_test_model_path() -> PathBuf {
        std::env::var("TAU_QWEN3_5_MOE_TEST_MODEL")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                PathBuf::from(std::env::var("HOME").expect("HOME is not set"))
                    .join("work/models/Qwen3.5-MoE-Tiny-Dev")
            })
    }

    /// Verifies the generated artifact satisfies the complete MoE tensor contract.
    #[test]
    #[ignore = "validates the local generated Qwen3.5 MoE development model"]
    fn validates_generated_qwen3_5_moe_tensor_contract() {
        let root = local_test_model_path();
        assert!(root.is_dir(), "test model is absent: {}", root.display());
        let config = load_qwen3_5_moe_config(
            &root,
            CONDITIONAL_ARCHITECTURE,
            CONDITIONAL_MODEL_TYPE,
        )
        .unwrap();
        let shards = load_safetensors_shards(&root).unwrap();

        validate_weight_contract(&config, &shards, None).unwrap();
    }
}
