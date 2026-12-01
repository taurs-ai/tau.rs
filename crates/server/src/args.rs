//! Command-line settings, value parsing and help for the server binary.

use crate::{device::DevicePreference, dtype::DTypePreference};
use std::path::PathBuf;
use tau_chat::ChatTemplateSelection;
use tau_engine::GdnPrefillWarps;
use tau_engine::{
    AttentionBlockSize, CudaGraphMode, EngineOptions, Fp8DecodeAttentionConfig,
    Fp8DecodeKernel, Fp8MoeConfig, Fp8MoeKernel, Fp8PrefillKernel, MoeDecodeOptions,
    MoeDecodeSelection, MoePrefillConfig, MoePrefillTile,
};
use tau_server::DEFAULT_LISTEN_ADDR;

/// Owns parsed startup settings for model execution, the HTTP endpoint and
/// diagnostics. The entry point validates the model and device, then passes
/// `engine_options` to the engine builder. The builder resolves token limits
/// and kernel choices before the server accepts requests.
#[derive(Debug)]
pub(super) struct ServerArgs {
    pub(super) model_path: Option<PathBuf>,
    pub(super) chat_template_file: Option<PathBuf>,
    pub(super) chat_template_name: Option<String>,
    pub(super) device: DevicePreference,
    pub(super) dtype: DTypePreference,
    pub(super) optimize_kernel: bool,
    pub(super) fused_bf16_prefill_attention: bool,
    pub(super) paged_dense_prefill_attention: bool,
    pub(super) native_decode_attention: bool,
    pub(super) shared_prefill_tile: bool,
    pub(super) cuda_graph: CudaGraphMode,
    /// Maximum prompt tokens processed in one outer prefill chunk. The engine
    /// processes longer admitted prompts in successive chunks.
    pub(super) prefill_chunk_size: Option<usize>,
    /// `--context-length` caps the KV tokens for one request. When omitted, it
    /// defaults to 16,384, bounded by the checkpoint's context window.
    /// The rendered prompt and generated tokens fed back into decode count
    /// toward this limit. The final sampled token needs no KV slot.
    /// The engine rejects requests that would exceed this limit before prefill.
    pub(super) context_length: Option<usize>,
    /// `--max-total-tokens` caps the shared KV budget and defaults to 16,384.
    /// Startup requires the per-request context to fit this budget. For CUDA
    /// hybrid models it also checks that available device memory can support
    /// the requested pool. The serial server reserves each request's KV on
    /// demand up to its context limit. Requests that would exceed the KV
    /// budget fail before prefill.
    pub(super) max_total_tokens: Option<usize>,
    pub(super) native_gdn_prefill: bool,
    /// Selects the hidden native BF16 expert prefill control for experiments.
    pub(super) native_moe_prefill: bool,
    /// Selects the hidden native BF16 routed decode reference.
    pub(super) native_moe_decode: bool,
    pub(super) attention_block_size: Option<AttentionBlockSize>,
    pub(super) fp8_decode_attention: Fp8DecodeAttentionConfig,
    pub(super) fp8_prefill_kernel: Option<Fp8PrefillKernel>,
    pub(super) fp8_decode_kernel: Option<Fp8DecodeKernel>,
    pub(super) gdn_prefill_warps: Option<GdnPrefillWarps>,
    pub(super) fp8_moe_config: Option<Fp8MoeConfig>,
    pub(super) moe_prefill_config: Option<MoePrefillConfig>,
    pub(super) moe_decode_options: Option<MoeDecodeOptions>,
    pub(super) tracing: bool,
    pub(super) metrics: bool,
    pub(super) vram_metrics: bool,
    pub(super) listen_addr: String,
    pub(super) once: bool,
}

impl ServerArgs {
    /// Resolves startup preferences separately from model execution settings.
    /// The source owner chooses the active catalog and validates the requested
    /// name. Both preferences remain visible in its selection logs.
    pub(super) fn chat_template_selection(&self) -> ChatTemplateSelection {
        let mut selection = ChatTemplateSelection::new();
        if let Some(path) = &self.chat_template_file {
            selection = selection.with_file(path);
        }
        if let Some(name) = &self.chat_template_name {
            selection = selection.with_name(name);
        }
        selection
    }

    /// Forwards CLI settings to the engine builder. Omitted token limits stay
    /// optional until the builder can validate them against the loaded model.
    pub(super) fn engine_options(&self) -> EngineOptions {
        let mut options = EngineOptions::new()
            .with_auto_kv_cache_budget(true)
            .with_token_limits(self.context_length, self.max_total_tokens)
            .with_optimize_kernel(self.optimize_kernel)
            .with_fused_bf16_prefill_attention(self.fused_bf16_prefill_attention)
            .with_paged_dense_prefill_attention(self.paged_dense_prefill_attention)
            .with_native_decode_attention(self.native_decode_attention)
            .with_shared_prefill_tile(self.shared_prefill_tile)
            .with_cuda_graph(self.cuda_graph)
            .with_native_gdn_prefill(self.native_gdn_prefill)
            .with_native_moe_prefill(self.native_moe_prefill)
            .with_native_moe_decode(self.native_moe_decode)
            .with_fp8_decode_attention(self.fp8_decode_attention)
            .with_moe_prefill_config(self.moe_prefill_config)
            .with_moe_decode_options(self.moe_decode_options)
            .with_tracing(self.tracing)
            .with_metrics(self.metrics)
            .with_vram_metrics(self.vram_metrics);
        if let Some(size) = self.prefill_chunk_size {
            options = options.with_prefill_chunk_size(size);
        }
        if let Some(size) = self.attention_block_size {
            options = options.with_attention_block_size(size);
        }
        if let Some(kernel) = self.fp8_decode_kernel {
            options = options.with_fp8_decode_kernel(kernel);
        }
        if let Some(warps) = self.gdn_prefill_warps {
            options = options.with_gdn_prefill_warps(warps);
        }
        if let Some(config) = self.fp8_moe_config {
            options = options.with_fp8_moe_config(config);
        }
        match self.fp8_prefill_kernel {
            Some(kernel) => options.with_fp8_prefill_kernel(kernel),
            None => options,
        }
    }
}

/// Converts raw CLI arguments into structured `tau-server` settings.
///
/// The iterator supplies arguments after the binary name, and `binary` is used in usage
/// text. The function returns parsed options or a usage string when flags are missing
/// values, duplicated in an unsupported way, or otherwise invalid.
pub(super) fn parse_args(
    args: impl Iterator<Item = String>,
    binary: &str,
) -> Result<ServerArgs, String> {
    let mut model_path = None;
    let mut chat_template_file = None;
    let mut chat_template_name = None;
    let mut device = DevicePreference::Auto;
    let mut dtype = DTypePreference::Auto;
    let mut optimize_kernel = true;
    let mut fused_bf16_prefill_attention = true;
    let mut paged_dense_prefill_attention = true;
    let mut native_decode_attention = false;
    let mut shared_prefill_tile = false;
    let mut cuda_graph = CudaGraphMode::None;
    let mut prefill_chunk_size = None;
    let mut context_length = None;
    let mut max_total_tokens = None;
    let mut native_gdn_prefill = false;
    let mut native_moe_prefill = false;
    let mut native_moe_decode = false;
    let mut attention_block_size = None;
    let mut fp8_prefill_kernel = None;
    let mut fp8_decode_kernel = None;
    let mut gdn_prefill_warps = None;
    let mut fp8_attention_qk = "auto".to_owned();
    let mut fp8_attention_pv = "auto".to_owned();
    let mut fp8_moe_prefill = None;
    let mut fp8_moe_decode = None;
    let mut moe_decode_up = None;
    let mut moe_decode_down = None;
    let mut moe_prefill_tile = None;
    let mut moe_prefill_down_tile = None;
    let mut tracing = false;
    let mut metrics = false;
    let mut vram_metrics = false;
    let mut listen_addr = DEFAULT_LISTEN_ADDR.to_owned();
    let mut once = false;
    let mut args = args.peekable();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" | "-m" => {
                model_path = Some(
                    args.next()
                        .map(PathBuf::from)
                        .ok_or_else(|| usage(binary))?,
                );
            }
            "--chat-template-name" | "--hf-chat-template-name" => {
                chat_template_name = Some(
                    args.next()
                        .filter(|v| !v.is_empty())
                        .ok_or_else(|| usage(binary))?,
                );
            }
            "--chat-template-file" => {
                chat_template_file = Some(PathBuf::from(
                    args.next()
                        .filter(|v| !v.is_empty())
                        .ok_or_else(|| usage(binary))?,
                ));
            }
            "--device" => {
                let value = args.next().ok_or_else(|| usage(binary))?;
                device = DevicePreference::parse(&value).ok_or_else(|| {
                    format!(
                        "invalid --device value {value:?}; expected auto, gpu, or \
                         cpu\n\n{}",
                        usage(binary)
                    )
                })?;
            }
            "--dtype" => {
                // Handles explicit checkpoint/runtime precision preferences.
                let value = args.next().ok_or_else(|| usage(binary))?;
                dtype = parse_dtype(&value, binary)?;
            }
            "--listen" | "--addr" => {
                listen_addr = args.next().ok_or_else(|| usage(binary))?;
            }
            // Handle one HTTP request and exit; useful for testing.
            "--once" => {
                once = true;
            }
            "--tracing" => {
                tracing = true;
            }
            "--metrics" => {
                metrics = true;
            }
            "--vram-metrics" => {
                vram_metrics = true;
            }
            // Prefer matching optimized CUDA kernels when enabled.
            "--optimize-kernel" => {
                let value = args.next().ok_or_else(|| usage(binary))?;
                optimize_kernel = parse_bool("--optimize-kernel", &value, binary)?;
            }
            // Hidden startup control for comparing BF16 attention paths.
            "--fused-prefill-attention" => {
                let value = args.next().ok_or_else(|| usage(binary))?;
                fused_bf16_prefill_attention = parse_bool(&arg, &value, binary)?;
            }
            "--paged-dense-prefill-attention" => {
                let value = args.next().ok_or_else(|| usage(binary))?;
                paged_dense_prefill_attention = parse_bool(&arg, &value, binary)?;
            }
            // Hidden opt-in for four-head staging within fused BF16 prefill.
            "--shared-prefill-tile" => {
                let value = args.next().ok_or_else(|| usage(binary))?;
                shared_prefill_tile = parse_bool(&arg, &value, binary)?;
            }
            // Select CUDA graph capture/replay for supported prefill and decode work.
            "--cuda-graph" => {
                let value = args.next().ok_or_else(|| usage(binary))?;
                cuda_graph = value.parse::<CudaGraphMode>()?;
            }
            "--fp8-decode-attention-qk-tile" | "--fp8-decode-attention-pv-tile" => {
                // Hidden startup tuning: QK counts tokens, PV counts features.
                // Keep automatic axes independent; validate before device setup.
                let value = args.next().ok_or_else(|| usage(binary))?;
                if arg == "--fp8-decode-attention-qk-tile" {
                    fp8_attention_qk = value;
                } else {
                    fp8_attention_pv = value;
                }
            }
            "--gdn-prefill-warps" => {
                gdn_prefill_warps =
                    Some(args.next().ok_or_else(|| usage(binary))?.parse()?);
            }
            "--fp8-prefill-kernel" => {
                // Developer override for reproducible kernel comparisons. Keep
                // parsing it without exposing tile choices in normal help.
                fp8_prefill_kernel =
                    Some(args.next().ok_or_else(|| usage(binary))?.parse()?);
            }
            "--fp8-decode-kernel" => {
                // Hidden tuning control; normal serving resolves Auto once.
                fp8_decode_kernel =
                    Some(args.next().ok_or_else(|| usage(binary))?.parse()?);
            }
            "--fp8-moe-prefill-kernel" | "--fp8-moe-decode-kernel" => {
                // Hidden phase controls for qualification; ordinary serving
                // selects measured profiles without exposing tile details.
                let value = args
                    .next()
                    .ok_or_else(|| usage(binary))?
                    .parse::<Fp8MoeKernel>()?;
                if arg == "--fp8-moe-prefill-kernel" {
                    fp8_moe_prefill = Some(value);
                } else {
                    fp8_moe_decode = Some(value);
                }
            }
            "--moe-decode-config" | "--moe-decode-down-config" => {
                let value = args
                    .next()
                    .ok_or_else(|| usage(binary))?
                    .parse::<MoeDecodeSelection>()?;
                if arg == "--moe-decode-config" {
                    moe_decode_up = Some(value);
                } else {
                    moe_decode_down = Some(value);
                }
            }
            "--moe-prefill-config" | "--moe-prefill-down-config" => {
                let value = args
                    .next()
                    .ok_or_else(|| usage(binary))?
                    .parse::<MoePrefillTile>()?;
                if arg == "--moe-prefill-config" {
                    moe_prefill_tile = Some(value);
                } else {
                    moe_prefill_down_tile = Some(value);
                }
            }
            "--attention-block-size" => {
                attention_block_size = Some(
                    args.next()
                        .ok_or_else(|| usage(binary))?
                        .parse::<AttentionBlockSize>()?,
                );
            }
            // Hidden reference path for triage and numerical testing.
            "--native-decode-attention" => native_decode_attention = true,
            "--native-gdn-prefill" => native_gdn_prefill = true,
            "--native-moe-prefill" => native_moe_prefill = true,
            "--native-moe-decode" => native_moe_decode = true,
            "--prefill-chunk-size" | "--context-length" | "--max-total-tokens" => {
                let value = args.next().ok_or_else(|| usage(binary))?;
                let size = Some(parse_token_count(&arg, &value, binary)?);
                match arg.as_str() {
                    "--context-length" => context_length = size,
                    "--max-total-tokens" => max_total_tokens = size,
                    _ => prefill_chunk_size = size,
                }
            }
            "-h" | "--help" => {
                println!("{}", usage(binary));
                std::process::exit(0);
            }
            _ if arg.starts_with("--chat-template-name=")
                || arg.starts_with("--hf-chat-template-name=") =>
            {
                let (_, value) = arg.split_once('=').expect("checked name prefix");
                if value.is_empty() {
                    return Err(usage(binary));
                }
                chat_template_name = Some(value.to_owned());
            }
            _ if arg.starts_with("--chat-template-file=") => {
                let value = arg
                    .strip_prefix("--chat-template-file=")
                    .expect("checked file prefix");
                if value.is_empty() {
                    return Err(usage(binary));
                }
                chat_template_file = Some(PathBuf::from(value));
            }
            _ if arg.starts_with("--dtype=") => {
                // Equals-style precision uses the same validated preference.
                let value = arg
                    .strip_prefix("--dtype=")
                    .expect("dtype prefix was checked");
                dtype = parse_dtype(value, binary)?;
            }
            _ if arg.starts_with("--optimize-kernel=") => {
                let value = arg
                    .strip_prefix("--optimize-kernel=")
                    .expect("hyphenated optimize-kernel prefix was checked");
                optimize_kernel = parse_bool("--optimize-kernel", value, binary)?;
            }
            _ if arg.starts_with("--fused-prefill-attention=") => {
                let (flag, value) = arg.split_once('=').unwrap();
                fused_bf16_prefill_attention = parse_bool(flag, value, binary)?;
            }
            _ if arg.starts_with("--paged-dense-prefill-attention=") => {
                let (flag, value) = arg.split_once('=').unwrap();
                paged_dense_prefill_attention = parse_bool(flag, value, binary)?;
            }
            _ if arg.starts_with("--shared-prefill-tile=") => {
                let (flag, value) = arg.split_once('=').unwrap();
                shared_prefill_tile = parse_bool(flag, value, binary)?;
            }
            _ if arg.starts_with("--cuda-graph=") => {
                let value = arg.strip_prefix("--cuda-graph=").unwrap();
                cuda_graph = value.parse::<CudaGraphMode>()?;
            }
            _ if arg.starts_with("--fp8-decode-attention-qk-tile=")
                || arg.starts_with("--fp8-decode-attention-pv-tile=") =>
            {
                let (flag, value) = arg.split_once('=').unwrap();
                if flag == "--fp8-decode-attention-qk-tile" {
                    fp8_attention_qk = value.to_owned();
                } else {
                    fp8_attention_pv = value.to_owned();
                }
            }
            _ if arg.starts_with("--gdn-prefill-warps=") => {
                gdn_prefill_warps =
                    Some(arg.strip_prefix("--gdn-prefill-warps=").unwrap().parse()?);
            }
            _ if arg.starts_with("--fp8-prefill-kernel=") => {
                fp8_prefill_kernel =
                    Some(arg.strip_prefix("--fp8-prefill-kernel=").unwrap().parse()?);
            }
            _ if arg.starts_with("--fp8-decode-kernel=") => {
                fp8_decode_kernel =
                    Some(arg.strip_prefix("--fp8-decode-kernel=").unwrap().parse()?);
            }
            _ if arg.starts_with("--fp8-moe-prefill-kernel=")
                || arg.starts_with("--fp8-moe-decode-kernel=") =>
            {
                let (flag, value) = arg.split_once('=').unwrap();
                let value = value.parse::<Fp8MoeKernel>()?;
                if flag == "--fp8-moe-prefill-kernel" {
                    fp8_moe_prefill = Some(value);
                } else {
                    fp8_moe_decode = Some(value);
                }
            }
            _ if arg.starts_with("--prefill-chunk-size=")
                || arg.starts_with("--context-length=")
                || arg.starts_with("--max-total-tokens=") =>
            {
                let (flag, value) = arg.split_once('=').unwrap();
                let size = Some(parse_token_count(flag, value, binary)?);
                match flag {
                    "--context-length" => context_length = size,
                    "--max-total-tokens" => max_total_tokens = size,
                    _ => prefill_chunk_size = size,
                }
            }
            _ if arg.starts_with("--moe-decode-config=")
                || arg.starts_with("--moe-decode-down-config=") =>
            {
                let (flag, value) = arg.split_once('=').unwrap();
                let value = value.parse::<MoeDecodeSelection>()?;
                if flag == "--moe-decode-config" {
                    moe_decode_up = Some(value);
                } else {
                    moe_decode_down = Some(value);
                }
            }
            _ if arg.starts_with("--moe-prefill-config=")
                || arg.starts_with("--moe-prefill-down-config=") =>
            {
                let (flag, value) = arg.split_once('=').unwrap();
                let value = value.parse::<MoePrefillTile>()?;
                if flag == "--moe-prefill-config" {
                    moe_prefill_tile = Some(value);
                } else {
                    moe_prefill_down_tile = Some(value);
                }
            }
            _ if arg.starts_with("--attention-block-size=") => {
                attention_block_size = Some(
                    arg.strip_prefix("--attention-block-size=")
                        .unwrap()
                        .parse::<AttentionBlockSize>()?,
                );
            }
            _ => return Err(usage(binary)),
        }
    }

    let moe_prefill_config = match (moe_prefill_tile, moe_prefill_down_tile) {
        (None, None) => None,
        (Some(up), down) => Some(MoePrefillConfig::new(up, down.unwrap_or(up))?),
        (None, Some(_)) => {
            return Err(
                "--moe-prefill-down-config requires --moe-prefill-config".to_owned()
            );
        }
    };
    let moe_decode_options = if moe_decode_up.is_some() || moe_decode_down.is_some() {
        if !native_moe_decode {
            return Err(
                "MoE decode tuning options require --native-moe-decode".to_owned()
            );
        }
        Some(MoeDecodeOptions {
            gate_up: moe_decode_up.unwrap_or_default(),
            down: moe_decode_down.unwrap_or_default(),
        })
    } else {
        None
    };
    Ok(ServerArgs {
        model_path,
        chat_template_file,
        chat_template_name,
        device,
        dtype,
        optimize_kernel,
        fused_bf16_prefill_attention,
        paged_dense_prefill_attention,
        native_decode_attention,
        shared_prefill_tile,
        cuda_graph,
        prefill_chunk_size,
        context_length,
        max_total_tokens,
        native_gdn_prefill,
        native_moe_prefill,
        native_moe_decode,
        attention_block_size,
        fp8_decode_attention: Fp8DecodeAttentionConfig::parse(
            &fp8_attention_qk,
            &fp8_attention_pv,
        )?,
        fp8_prefill_kernel,
        fp8_decode_kernel,
        gdn_prefill_warps,
        fp8_moe_config: if fp8_moe_prefill.is_some() || fp8_moe_decode.is_some() {
            Some(Fp8MoeConfig {
                prefill: fp8_moe_prefill.unwrap_or_default(),
                decode: fp8_moe_decode.unwrap_or_default(),
            })
        } else {
            None
        },
        moe_prefill_config,
        moe_decode_options,
        tracing,
        metrics,
        vram_metrics,
        listen_addr,
        once,
    })
}

/// Parses a nonzero token count before model loading.
fn parse_token_count(flag: &str, value: &str, binary: &str) -> Result<usize, String> {
    value
        .parse::<usize>()
        .ok()
        .filter(|size| *size > 0)
        .ok_or_else(|| {
            format!(
                "invalid {flag} value {value:?}; \
                 expected a positive integer\n\n{}",
                usage(binary)
            )
        })
}

/// Parses one dtype option value and attaches usage text to invalid input.
fn parse_dtype(value: &str, binary: &str) -> Result<DTypePreference, String> {
    DTypePreference::parse(value).ok_or_else(|| {
        format!(
            "invalid --dtype value {value:?}; expected auto, f32, bf16, or fp8\n\n{}",
            usage(binary)
        )
    })
}

/// Parses an explicit boolean and identifies the flag in argument errors.
fn parse_bool(flag: &str, value: &str, binary: &str) -> Result<bool, String> {
    match value {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(format!(
            "invalid {flag} value {value:?}; expected true or false\n\n{}",
            usage(binary)
        )),
    }
}

/// Builds the public `tau-server` usage text for help and argument errors.
///
/// The binary name is interpolated into the output string. The function performs no
/// validation and cannot fail.
pub(super) fn usage(binary: &str) -> String {
    format!(
        r#"Usage: {binary} [OPTIONS]

  Serve a local safetensors model with an OpenAI-compatible HTTP API.
  Without --model, run tau-loopback to echo the latest user message.

Model options:
  -m, --model PATH                Local safetensors model directory.
  --chat-template-file PATH      Load a .jinja file as the sole default template.
                                  Requires --model; Qwen3.5 dense/MoE only.
  --chat-template-name NAME      Select a name from the active template catalog.
                                  Collections default to their first entry.
                                  Requires --model; Qwen3.5 dense/MoE only.
  --hf-chat-template-name NAME   Alias for --chat-template-name.
  --device auto|gpu|cpu           Execution device. [default: auto]
                                  auto: CUDA GPU 0, falling back to CPU.
                                  gpu: require CUDA GPU 0; cpu: use CPU.
  --dtype auto|f32|bf16|fp8       Model precision. [default: auto]
                                  auto: BF16 on GPU, F32 on CPU.
                                  BF16 requires compatible weights and CUDA.
                                  FP8 requires an FP8 checkpoint and CUDA SM90+.
                                  FP8 supports layer/full decode graphs;
                                  Graph modes require complete prefill chunks.

Execution options:
  --cuda-graph none|layer|full    CUDA graph policy. [default: none]
                                  none: disable capture and replay.
                                  layer: require the within-layer graph schedule.
                                  full: require the full prefill graph schedule
                                  and one complete forward graph for decode.
                                  Requires --model and full prefill chunks.
  --context-length N              Per-request cached tokens. [default: 16384, bounded by the model]
  --max-total-tokens N            KV cache budget in tokens. [default: 16384]

Logging options:
  --metrics                       Log live decode t/s to stderr. [default: off]
                                  Every ~5s during generation and at completion.
                                  Requires --model; independent of --tracing.
  --tracing                       Log numerical traces to stdout.
                                  Includes token IDs and logit checksums.
                                  Enables graph capture/replay counters and
                                  cold graph-capture timing/logs.
                                  Decode phases include CUDA-event timings
                                  and host setup/readback/selection spans.
                                  Adds diagnostic overhead; off for benchmarks.
                                  [default: off; requires --model]
  --vram-metrics                  Sample process VRAM; log peak to stderr.
                                  [default: off; requires --model]
                                  Independent of --metrics and --tracing.

Server options:
  --listen, --addr HOST:PORT      HTTP listen address.
                                  [default: {listen_addr}]
  --once                          Handle one HTTP request, then exit.
                                  [default: off]
  -h, --help                      Show this message and exit.

Examples:
  # GPU serving with live throughput
  {binary} --model ~/models/Qwen3.8-27B \
    --device gpu --dtype bf16 --cuda-graph full --metrics

  # Echo server for API checks
  {binary} --listen {listen_addr}"#,
        binary = binary,
        listen_addr = DEFAULT_LISTEN_ADDR,
    )
}

#[cfg(test)]
mod tests;
