//! Sparse-MoE composition and execution dispatch.
//!
//! Routing owns expert selection, the expert bank owns routed computation, and
//! the shared branch remains outside top-k normalization. This facade chooses
//! the supported backend and combines the two outputs.

mod config;
mod cuda;
mod experts;
mod prepared;
mod routing;
mod shared_expert;

pub(crate) use config::{
    RouterScoreFunction, SharedExpertConfig, SharedExpertGateConfig, SparseMoeConfig,
    SparseMoeWeightLayout,
};

use candle::{DType, Module, Result as CandleResult, Tensor};
use candle_nn::{Activation, VarBuilder};
pub(crate) use cuda::FlashInferMoeRunner;
use cuda::{Fp8MoeRunner, FusedMoeRunner, MoePrefillRunner};
use experts::ExpertBank;
use routing::Router;
use shared_expert::SharedExpert;
use std::sync::Once;

static MOE_BACKEND_LOGGED: Once = Once::new();
static PREFILL_BACKEND_LOGGED: Once = Once::new();

/// Select an execution policy without confusing one-token prompt tails with
/// decode. Native prefill is tested explicitly before ordinary prefill selects it.
#[derive(Clone, Copy)]
enum Execution {
    #[cfg(test)]
    ReferencePrefill,
    GroupedPrefill,
    Decode,
}

/// MoE feed-forward block within one decoder layer, used during both
/// prefill and decode.
/// Routes each token to top-k experts and optionally adds a shared expert,
/// which may have its own learned gate.
/// Each decoder layer has its own router and separate expert weights.
#[derive(Debug, Clone)]
pub(crate) struct SparseMoeBlock {
    router: Router,
    experts: ExpertBank,
    shared_expert: Option<SharedExpert>,
    fused_moe_runner: Option<FusedMoeRunner>,
    prefill_runner: Option<MoePrefillRunner>,
    flashinfer_runner: Option<FlashInferMoeRunner>,
    flashinfer_prefill: bool,
    // Box keeps this FP8 runner to one optional pointer in BF16 blocks;
    // its weight handles and workspace locks live in their own allocation.
    fp8_runner: Option<Box<Fp8MoeRunner>>,
    require_native_prefill: bool,
    // require using Tau's native MoE decode cuda kernels.
    require_native_decode: bool,
}

impl SparseMoeBlock {
    fn flashinfer_prefill_runner(&self) -> Option<&FlashInferMoeRunner> {
        self.flashinfer_runner
            .as_ref()
            .filter(|_| self.flashinfer_prefill)
    }

    /// Apply an explicit startup tile selection before any prefill workspace is
    /// allocated. Unsupported models fail here instead of ignoring an override.
    pub(crate) fn with_prefill_config(
        mut self,
        config: Option<crate::MoePrefillConfig>,
    ) -> CandleResult<Self> {
        if let Some(config) = config {
            let Some(runner) = self.prefill_runner.as_mut() else {
                candle::bail!(
                    "explicit MoE prefill configuration requires the native \
                     CUDA/BF16 backend"
                )
            };
            runner.configure(config);
            self.require_native_prefill = true;
        }
        Ok(self)
    }

    /// Apply a startup decode choice to the existing routed runner. Unsupported
    /// blocks fail before graph construction instead of ignoring an override.
    /// With no override, eligible devices use their measured preset; other
    /// backends retain ordinary fallback behavior and baseline selection.
    pub(crate) fn with_decode_options(
        mut self,
        options: Option<crate::MoeDecodeOptions>,
    ) -> CandleResult<Self> {
        match (self.fused_moe_runner.as_mut(), options) {
            (Some(runner), Some(options)) => {
                runner.configure_decode(options)?;
                self.require_native_decode = true;
            }
            (Some(runner), None) => runner.configure_decode_defaults()?,
            (None, Some(_)) => {
                candle::bail!(
                    "explicit MoE decode configuration requires the native \
                     CUDA/BF16 backend"
                )
            }
            (None, None) => {}
        }
        Ok(self)
    }

    /// Compose one layer's current token rows using an explicit phase. Prefill
    /// uses device grouping when selected; decode keeps its one-token runner.
    fn forward_phase(&self, xs: &Tensor, mode: Execution) -> CandleResult<Tensor> {
        let (batch_size, sequence_length, hidden_size) = xs.dims3()?;
        let flattened = xs.reshape(((), hidden_size))?;
        #[cfg(test)]
        crate::test_support::tensor_capture::tensor("input", &flattened);
        let logits = self.router.logits(&flattened)?;
        #[cfg(test)]
        crate::test_support::tensor_capture::tensor("router-projection", &logits);
        #[cfg(test)]
        let logits = crate::test_support::tensor_capture::router_logits(logits);
        #[cfg(test)]
        crate::test_support::tensor_capture::tensor("router", &logits);
        let routed = match mode {
            Execution::Decode => self.forward_routed(&flattened, &logits)?,
            Execution::GroupedPrefill
                if let Some(runner) = self.flashinfer_prefill_runner() =>
            {
                runner.forward_prefill(&flattened, &logits)?
            }
            Execution::GroupedPrefill
                if self.prefill_runner.as_ref().is_some_and(|runner| {
                    runner.supports_input(&flattened, &logits)
                }) =>
            {
                PREFILL_BACKEND_LOGGED.call_once(|| {
                    let config = self.prefill_runner.as_ref().unwrap().config();
                    eprintln!(
                        "tau-models sparse MoE prefill backend: grouped BF16/FP32 \
                         (device dispatch); gate_up={}; down={}",
                        config.gate_up(),
                        config.down(),
                    );
                });
                self.prefill_runner
                    .as_ref()
                    .unwrap()
                    .forward(&flattened, &logits)?
            }
            Execution::GroupedPrefill
                if self.fp8_runner.as_ref().is_some_and(|runner| {
                    runner.supports(&flattened, &logits, false)
                }) =>
            {
                self.fp8_runner
                    .as_ref()
                    .unwrap()
                    .forward(&flattened, &logits, false)?
            }
            _ => {
                if matches!(mode, Execution::GroupedPrefill)
                    && self
                        .fp8_runner
                        .as_ref()
                        .is_some_and(|r| r.requires_native(false))
                {
                    candle::bail!("input cannot execute requested grouped FP8 prefill")
                }
                if self.require_native_prefill
                    && matches!(mode, Execution::GroupedPrefill)
                {
                    candle::bail!(
                        "input cannot execute the requested native MoE \
                         prefill configuration"
                    )
                }
                let plan = self.router.reference_plan(&logits)?;
                self.experts.forward_reference(&flattened, &plan)?
            }
        };
        #[cfg(test)]
        crate::test_support::tensor_capture::tensor("routed", &routed);
        let output = match &self.shared_expert {
            Some(shared) => shared.combine(&flattened, &routed)?,
            None => routed,
        };
        #[cfg(test)]
        crate::test_support::tensor_capture::tensor("output", &output);
        output.reshape((batch_size, sequence_length, hidden_size))
    }

    pub(crate) fn new(
        cfg: &SparseMoeConfig,
        options: crate::ModelLoadOptions,
        vb: VarBuilder,
    ) -> CandleResult<Self> {
        if let Err(message) = cfg.validate() {
            candle::bail!("{message}")
        }
        let optimize_kernel = options.optimize_kernel();
        let optimized_bf16 = optimize_kernel
            && vb.device().is_cuda()
            && vb.dtype() == DType::BF16
            && !options.fp8_weights();
        let flashinfer_prefill = optimized_bf16 && !options.native_moe_prefill();
        let flashinfer_decode = optimized_bf16 && !options.native_moe_decode();
        if flashinfer_decode && options.moe_decode_options().is_some() {
            candle::bail!("MoE decode tuning options require --native-moe-decode");
        }
        if flashinfer_prefill && options.moe_prefill_config().is_some() {
            candle::bail!("--moe-prefill-config requires --native-moe-prefill");
        }
        if flashinfer_decode && cfg.shared_expert.is_none() {
            candle::bail!(
                "FlashInfer BF16 MoE decode requires a shared expert; select --native-moe-decode for the native reference"
            );
        }
        let gated_softmax = cfg.expert_activation == Activation::Silu
            && cfg.router_score_function == RouterScoreFunction::Softmax
            && cfg.normalize_selected_weights;
        if optimized_bf16 && !gated_softmax {
            candle::bail!(
                "optimized CUDA BF16 MoE requires SiLU and renormalized softmax routing"
            );
        }
        let fp8_config = options.fp8_moe_config();
        let require_native_fp8 = options.fp8_weights()
            && optimize_kernel
            && [fp8_config.prefill, fp8_config.decode]
                .iter()
                .any(|p| *p != crate::Fp8MoeKernel::Reference);
        let router = Router::new(cfg, optimize_kernel, vb.pp("gate"))?;
        let experts = ExpertBank::load(cfg, options, vb.pp("experts"))?;
        // Block policy decides whether native execution is appropriate. The
        // CUDA runner separately validates hardware, dtype and tensor layout.
        let fused_moe_runner = if optimize_kernel
            && gated_softmax
            && (!flashinfer_prefill || !flashinfer_decode)
        {
            match experts.packed_weights() {
                Some((gate_up, down)) => FusedMoeRunner::new(
                    gate_up.clone(),
                    down.clone(),
                    cfg.experts_per_token,
                )?,
                None => None,
            }
        } else {
            None
        };
        if optimized_bf16
            && (!flashinfer_prefill || !flashinfer_decode)
            && fused_moe_runner.is_none()
        {
            candle::bail!(
                "optimized CUDA BF16 MoE requires native routing and expert kernels; select --optimize-kernel false for host routing"
            );
        }
        // FP8 execution has separate storage and scheduling. The tuned BF16
        // constructor and its phase branches above retain their original flow.
        let fp8_runner = if options.fp8_weights()
            && optimize_kernel
            && gated_softmax
            && cfg.experts_per_token == 8
        {
            experts
                .packed_fp8_weights()
                .map(|weights| Fp8MoeRunner::new(weights, options.fp8_moe_config()))
                .transpose()?
                .flatten()
                .map(Box::new)
        } else {
            None
        };
        if require_native_fp8 && fp8_runner.is_none() {
            candle::bail!("requested grouped FP8 MoE profile is unsupported")
        }
        MOE_BACKEND_LOGGED.call_once(|| {
            let backend = if flashinfer_decode {
                "flashinfer-bf16-moe-decode-concurrent"
            } else if fused_moe_runner.is_some() {
                "fused-bf16-fp32-mma-decode"
            } else if experts.packed_weights().is_some_and(|(gate, down)| {
                gate.dtype() == DType::F8E4M3 || down.dtype() == DType::F8E4M3
            }) {
                if fp8_runner.is_some() {
                    "device-grouped native FP8 experts"
                } else {
                    "native FP8 projections with portable expert grouping"
                }
            } else {
                "portable expert grouping"
            };
            eprintln!("tau-models sparse MoE backend: {backend}");
        });
        let shared_expert = match &cfg.shared_expert {
            Some(shared) => {
                Some(SharedExpert::new(shared, cfg.hidden_size, options, vb)?)
            }
            None => None,
        };
        let flashinfer_runner = if flashinfer_prefill || flashinfer_decode {
            let (gate_up, down) = experts.packed_weights().ok_or_else(|| {
                candle::Error::Msg(
                    "FlashInfer BF16 MoE requires packed expert weights".to_owned(),
                )
            })?;
            Some(FlashInferMoeRunner::new(
                gate_up,
                down,
                cfg.experts_per_token,
                options.moe_prefill_graph(),
                flashinfer_decode,
            )?)
        } else {
            None
        };
        let prefill_runner = if flashinfer_prefill {
            None
        } else {
            fused_moe_runner
                .as_ref()
                .map(FusedMoeRunner::prefill_runner)
                .transpose()?
        };
        if options.moe_prefill_config().is_none()
            && prefill_runner.as_ref().is_some_and(|runner| {
                runner.config().gate_up().values() != [16, 64, 64, 4, 1]
            })
        {
            candle::bail!(
                "automatic BF16 MoE requires fused FC1; select an explicit --moe-prefill-config for separate FC1 and activation"
            );
        }
        Ok(Self {
            router,
            experts,
            shared_expert,
            fused_moe_runner: if flashinfer_decode {
                None
            } else {
                fused_moe_runner
            },
            prefill_runner,
            flashinfer_runner,
            flashinfer_prefill,
            fp8_runner,
            require_native_prefill: optimized_bf16,
            require_native_decode: optimized_bf16 && !flashinfer_decode,
        })
    }

    fn forward_routed(&self, input: &Tensor, logits: &Tensor) -> CandleResult<Tensor> {
        if let Some(runner) = &self.fused_moe_runner
            && runner.supports_input(input, logits)
        {
            #[cfg(test)]
            if crate::test_support::tensor_capture::active() {
                let output = runner.forward(input, logits)?;
                let (ids, weights) = runner.selected_routing()?;
                crate::test_support::tensor_capture::host(
                    "ids",
                    vec![1, ids.len()],
                    ids.iter().map(|id| *id as f32).collect(),
                );
                crate::test_support::tensor_capture::host(
                    "weights",
                    vec![1, weights.len()],
                    weights,
                );
                return Ok(output);
            }
            return runner.forward(input, logits);
        }
        if let Some(runner) = &self.fp8_runner
            && runner.supports(input, logits, true)
        {
            return runner.forward(input, logits, true);
        }
        if self.require_native_decode {
            candle::bail!(
                "input cannot execute the requested native MoE decode configuration"
            )
        }
        if self
            .fp8_runner
            .as_ref()
            .is_some_and(|r| r.requires_native(true))
        {
            candle::bail!("input cannot execute requested grouped FP8 decode")
        }
        // Host routing and grouping are confined to the portable fallback.
        // Eligible GPU decode never constructs a host plan or reads back logits.
        let plan = self.router.reference_plan(logits)?;
        self.experts.forward_reference(input, &plan)
    }
}

impl Module for SparseMoeBlock {
    /// Ordinary module execution is prefill; decode is an explicit capability.
    fn forward(&self, xs: &Tensor) -> CandleResult<Tensor> {
        self.forward_phase(xs, Execution::GroupedPrefill)
    }
}

#[cfg(test)]
mod tests;
