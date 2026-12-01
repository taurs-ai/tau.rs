//! Text generation configuration and decoding helpers.

use super::metadata::{optional_json_usize, parse_json_file};
use crate::ModelLoadError;
use serde_json::Value;
use std::path::Path;

pub const DEFAULT_MAX_NEW_TOKENS: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationConfig {
    pub eos_token_ids: Vec<u32>,
    pub max_new_tokens: usize,
}

impl GenerationConfig {
    /// Returns whether a token id should stop generation.
    ///
    /// The input token id is compared with the resolved generation settings.
    /// The method returns `true` for stop tokens and has no error cases.
    pub fn is_eos_token(&self, token: u32) -> bool {
        self.eos_token_ids.contains(&token)
    }
}

/// Loads the checkpoint's required generation settings for EOS and output limits.
pub(crate) fn load_generation_config(
    root: &Path,
) -> Result<GenerationConfig, ModelLoadError> {
    let path = root.join("generation_config.json");
    let value = parse_json_file(&path)?;
    let source = "generation_config.json";
    let eos_token_ids = required_json_u32_list(&value, "eos_token_id", source)?;
    if eos_token_ids.is_empty() {
        return Err(ModelLoadError::InvalidConfig(format!(
            "{source} must include at least one EOS token"
        )));
    }

    let max_new_tokens = optional_json_usize(&value, "max_new_tokens")?
        .unwrap_or(DEFAULT_MAX_NEW_TOKENS);
    if max_new_tokens == 0 {
        return Err(ModelLoadError::InvalidConfig(format!(
            "{source} max_new_tokens must be greater than zero"
        )));
    }

    Ok(GenerationConfig {
        eos_token_ids,
        max_new_tokens,
    })
}

/// Extracts required `u32` token ids from a JSON field.
///
/// The input value must be an object with either a non-negative integer or an
/// array of non-negative integers under `field`. The function returns token ids
/// or `ModelLoadError::InvalidConfig` for absent or unsupported values.
fn required_json_u32_list(
    value: &Value,
    field: &str,
    source: &str,
) -> Result<Vec<u32>, ModelLoadError> {
    let value = value.get(field).ok_or_else(|| {
        ModelLoadError::InvalidConfig(format!("{source} must include {field:?}"))
    })?;

    if let Some(values) = value.as_array() {
        return values
            .iter()
            .map(|value| json_value_to_u32(value, field))
            .collect();
    }

    json_value_to_u32(value, field).map(|value| vec![value])
}

/// Converts one JSON value into a token id.
///
/// The inputs are a JSON value and the field name being parsed for diagnostics.
/// The function returns a `u32` token id or `ModelLoadError::InvalidConfig` when
/// the value is not a non-negative integer representable as `u32`.
fn json_value_to_u32(value: &Value, field: &str) -> Result<u32, ModelLoadError> {
    value
        .as_u64()
        .and_then(|number| u32::try_from(number).ok())
        .ok_or_else(|| {
            ModelLoadError::InvalidConfig(format!(
                "config field {field:?} must be a non-negative u32 integer"
            ))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    /// Keeps each test's model metadata isolated and removes it on drop.
    struct ModelDir(PathBuf);

    impl ModelDir {
        fn new(config: Option<&str>, generation: Option<&str>) -> Self {
            let unique = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let root = std::env::temp_dir().join(format!(
                "tau-generation-config-{}-{unique}",
                std::process::id()
            ));
            fs::create_dir(&root).unwrap();
            let directory = Self(root);
            for (filename, contents) in [
                ("config.json", config),
                ("generation_config.json", generation),
            ] {
                if let Some(contents) = contents {
                    fs::write(directory.0.join(filename), contents).unwrap();
                }
            }
            directory
        }

        fn load(&self) -> Result<GenerationConfig, ModelLoadError> {
            load_generation_config(&self.0)
        }
    }

    impl Drop for ModelDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn generation_file_takes_precedence_over_model_settings() {
        let root = ModelDir::new(
            Some(r#"{"text_config":{"eos_token_id":7,"max_new_tokens":99}}"#),
            Some(r#"{"eos_token_id":[248046,248044],"max_new_tokens":32}"#),
        );
        let config = root.load().unwrap();
        assert_eq!(config.eos_token_ids, [248_046, 248_044]);
        assert_eq!(config.max_new_tokens, 32);
        assert!(config.is_eos_token(248_046));
        assert!(!config.is_eos_token(7));
    }

    #[test]
    fn generation_file_does_not_inherit_model_token_limit() {
        let root = ModelDir::new(
            Some(r#"{"eos_token_id":7,"max_new_tokens":99}"#),
            Some(r#"{"eos_token_id":248044}"#),
        );
        let config = root.load().unwrap();
        assert_eq!(config.eos_token_ids, [248_044]);
        assert_eq!(config.max_new_tokens, DEFAULT_MAX_NEW_TOKENS);
    }

    #[test]
    fn generation_file_does_not_require_reading_model_config() {
        for model in [None, Some("invalid json")] {
            let root = ModelDir::new(model, Some(r#"{"eos_token_id":248044}"#));
            assert!(root.load().unwrap().is_eos_token(248_044));
        }
    }

    #[test]
    fn requires_generation_config_even_when_model_declares_eos() {
        let root = ModelDir::new(Some(r#"{"eos_token_id":7}"#), None);
        assert!(matches!(root.load(), Err(ModelLoadError::MissingFile(path))
            if path == root.0.join("generation_config.json")));
    }

    #[test]
    fn malformed_generation_file_does_not_fall_back() {
        let root = ModelDir::new(Some(r#"{"eos_token_id":248044}"#), Some("{"));
        assert!(matches!(root.load(), Err(ModelLoadError::Json(path, _))
            if path == root.0.join("generation_config.json")));
    }

    #[test]
    fn invalid_generation_settings_do_not_fall_back() {
        for generation in [
            json!({}),
            json!({"eos_token_id":[]}),
            json!({"eos_token_id":null}),
            json!({"eos_token_id":-1}),
            json!({"eos_token_id":4294967296_u64}),
            json!({"eos_token_id":[248044,"invalid"]}),
            json!({"eos_token_id":248044,"max_new_tokens":0}),
        ] {
            let root = ModelDir::new(
                Some(r#"{"eos_token_id":248044,"max_new_tokens":32}"#),
                Some(&generation.to_string()),
            );
            assert!(
                matches!(root.load(), Err(ModelLoadError::InvalidConfig(_))),
                "unexpected fallback for {generation}"
            );
        }
    }

    #[test]
    fn generation_config_directory_is_not_treated_as_absent() {
        let root = ModelDir::new(Some(r#"{"eos_token_id":248044}"#), None);
        fs::create_dir(root.0.join("generation_config.json")).unwrap();
        assert!(root.load().is_err());
    }
}
