//! Runtime dtype selection for model-backed server inference.

use tau_engine::ModelDType;

/// Dtype behavior requested through the `--dtype` command-line option.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DTypePreference {
    /// Use the backend default: F32 on CPU and BF16 on accelerators.
    Auto,
    /// Force 32-bit floating-point model execution.
    F32,
    /// Force brain floating-point model execution.
    BF16,
    /// Serve native blockwise FP8 weights with BF16 activations on CUDA.
    FP8,
}

impl DTypePreference {
    /// Parses the stable command-line spelling of a dtype preference.
    pub(crate) fn parse(value: &str) -> Option<Self> {
        match value {
            "auto" => Some(Self::Auto),
            "f32" => Some(Self::F32),
            "bf16" => Some(Self::BF16),
            "fp8" => Some(Self::FP8),
            _ => None,
        }
    }

    /// Resolves the preference against the selected inference backend.
    ///
    /// Auto chooses F32 on CPU and BF16 on accelerator backends. Explicit BF16
    /// and FP8 reject CPU before model loading; the model layer checks CUDA's
    /// architecture and the checkpoint's quantization contract for FP8.
    pub(crate) fn resolve(self, is_cpu: bool) -> Result<ModelDType, String> {
        match self {
            Self::Auto => Ok(if is_cpu {
                ModelDType::F32
            } else {
                ModelDType::BF16
            }),
            Self::F32 => Ok(ModelDType::F32),
            Self::BF16 if is_cpu => Err(Self::cpu_bf16_error()),
            Self::BF16 => Ok(ModelDType::BF16),
            Self::FP8 if is_cpu => Err(Self::cpu_fp8_error()),
            Self::FP8 => Ok(ModelDType::FP8),
        }
    }

    /// Returns the startup error for an explicit CPU/BF16 combination.
    pub(crate) fn cpu_bf16_error() -> String {
        "--dtype bf16 is not supported with --device cpu; use --dtype auto or \
         --dtype f32"
            .to_owned()
    }

    /// Explains why a native FP8 checkpoint cannot use CPU inference.
    pub(crate) fn cpu_fp8_error() -> String {
        "--dtype fp8 is not supported with --device cpu; use --device gpu \
         with an SM90 or later NVIDIA GPU"
            .to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args::parse_args;
    use crate::load_engine;

    /// Confirms an omitted dtype option selects automatic resolution.
    #[test]
    fn parses_default_dtype_as_auto() {
        let args = parse_args(std::iter::empty(), "tau-server").unwrap();
        assert_eq!(args.dtype, DTypePreference::Auto);
    }

    /// Confirms automatic dtype resolution chooses safe CPU and GPU defaults.
    #[test]
    fn resolves_auto_dtype_for_the_selected_backend() {
        assert_eq!(
            DTypePreference::Auto.resolve(true).unwrap(),
            ModelDType::F32
        );
        assert_eq!(
            DTypePreference::Auto.resolve(false).unwrap(),
            ModelDType::BF16
        );
        assert_eq!(DTypePreference::F32.resolve(true).unwrap(), ModelDType::F32);
        assert_eq!(
            DTypePreference::FP8.resolve(false).unwrap(),
            ModelDType::FP8
        );
        assert!(
            DTypePreference::FP8
                .resolve(true)
                .unwrap_err()
                .contains("--device cpu")
        );
    }

    /// Accepts every dtype spelling in separated and equals-style CLI forms.
    #[test]
    fn parses_explicit_dtype_modes_with_both_cli_forms() {
        for (value, expected) in [
            ("auto", DTypePreference::Auto),
            ("f32", DTypePreference::F32),
            ("bf16", DTypePreference::BF16),
            ("fp8", DTypePreference::FP8),
        ] {
            let separated = parse_args(
                ["--dtype".to_owned(), value.to_owned()].into_iter(),
                "tau-server",
            )
            .unwrap();
            assert_eq!(separated.dtype, expected);

            let equals =
                parse_args([format!("--dtype={value}")].into_iter(), "tau-server")
                    .unwrap();
            assert_eq!(equals.dtype, expected);
        }
    }

    /// Rejects dtype names that the runtime cannot resolve.
    #[test]
    fn rejects_unknown_dtype_mode() {
        let error = parse_args(
            ["--dtype".to_owned(), "f16".to_owned()].into_iter(),
            "tau-server",
        )
        .unwrap_err();
        assert!(error.contains("invalid --dtype value"));
    }

    /// Fails startup before loading a model for the unsupported CPU/BF16 pairing.
    #[test]
    fn startup_rejects_explicit_bf16_with_cpu() {
        let args = parse_args(
            ["--device", "cpu", "--dtype", "bf16", "--once"]
                .into_iter()
                .map(String::from),
            "tau-server",
        )
        .unwrap();

        let result = load_engine(&args);

        match result {
            Ok(_) => panic!("server unexpectedly accepted BF16 on CPU"),
            Err(error) => {
                assert!(error.contains("--dtype bf16 is not supported"));
                assert!(error.contains("--dtype auto or --dtype f32"));
            }
        }
    }
}
