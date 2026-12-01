//! Model-family engine dispatch, device setup and post-load KV configuration.
//! Checkpoint parsing/allocation remain in the existing model loader. Graph
//! eligibility is checked before loading tensors onto a private capture device.

use super::kv_budget::KvCacheBudget;
use super::{EngineOptions, model_id_from_path};
use crate::chat::{ChatInferenceEngine, ChatTemplateSelection};
use crate::model::{ModelDType, ModelLoadError, ModelLoadOptions};
use crate::qwen3_5_engine::Qwen3_5SafetensorsEngine;
use crate::qwen3_5_moe_engine::Qwen3_5MoeSafetensorsEngine;
use crate::qwen3_engine::Qwen3SafetensorsEngine;
use candle::Device;
use std::path::{Path, PathBuf};
use tau_models::CausalLanguageModel;
use tau_models::{LoadedCausalModel, LoadedModel, load_model_with_options};

/// One model instance still serves requests serially. This is a budget divisor,
/// not a concurrency implementation; a future scheduler must own separate state.
const CONCURRENT_REQUESTS: usize = 1;

/// Loads a supported model directory into its matching chat inference engine.
///
/// The model directory's `config.json` determines the model family. The shared
/// loader initializes the corresponding Candle model, and this factory wraps it in
/// the family-specific engine responsible for generation and chat formatting.
pub fn load_model_engine(
    path: impl AsRef<Path>,
    device: Device,
) -> Result<Box<dyn ChatInferenceEngine>, ModelLoadError> {
    load_model_engine_with_dtype(path, device, ModelDType::F32)
}

/// Loads a supported model using an explicitly selected runtime dtype.
///
/// The model directory declares which reduced-precision dtypes it supports. FP32
/// remains available through `load_model_engine`, while callers that select BF16
/// use this function and receive a startup error when the artifact does not declare
/// BF16 support.
pub fn load_model_engine_with_dtype(
    path: impl AsRef<Path>,
    device: Device,
    dtype: ModelDType,
) -> Result<Box<dyn ChatInferenceEngine>, ModelLoadError> {
    load_model_engine_with_runtime_options(
        path,
        device,
        dtype,
        EngineOptions::default(),
    )
}

/// Loads a model with explicit construction options and default serving options.
pub fn load_model_engine_with_options(
    path: impl AsRef<Path>,
    device: Device,
    dtype: ModelDType,
    options: ModelLoadOptions,
) -> Result<Box<dyn ChatInferenceEngine>, ModelLoadError> {
    load_model_engine_with_runtime_options(
        path,
        device,
        dtype,
        EngineOptions::from(options),
    )
}

/// Constructs a model and engine from one authoritative configuration.
/// Only derived construction settings enter the loader; runtime options stay in
/// the engine.
/// The same kernel-policy value drives model construction and later trace labels.
pub fn load_model_engine_with_runtime_options(
    path: impl AsRef<Path>,
    device: Device,
    dtype: ModelDType,
    engine_options: EngineOptions,
) -> Result<Box<dyn ChatInferenceEngine>, ModelLoadError> {
    load_model_engine_with_chat_template(path, device, dtype, engine_options, None)
}

/// Loads an engine with construction-only chat-template selection. Existing load
/// entry points retain automatic checkpoint selection; runtime options stay Copy.
/// Overrides are supported for the shared Qwen3.5 dense/MoE chat paths.
pub fn load_model_engine_with_chat_template(
    path: impl AsRef<Path>,
    device: Device,
    dtype: ModelDType,
    engine_options: EngineOptions,
    chat_template: Option<&Path>,
) -> Result<Box<dyn ChatInferenceEngine>, ModelLoadError> {
    let selection = chat_template
        .map(|path| ChatTemplateSelection::new().with_file(path))
        .unwrap_or_default();
    load_model_engine_with_chat_template_selection(
        path,
        device,
        dtype,
        engine_options,
        &selection,
    )
}

/// Loads an engine with startup template selection independent of runtime options.
/// Existing loading APIs delegate here with automatic or file-only selection.
pub fn load_model_engine_with_chat_template_selection(
    path: impl AsRef<Path>,
    device: Device,
    dtype: ModelDType,
    engine_options: EngineOptions,
    selection: &ChatTemplateSelection,
) -> Result<Box<dyn ChatInferenceEngine>, ModelLoadError> {
    // FP8 shares the public context-token setting with BF16, while its hidden
    // QK override takes precedence. Resolve before preflight so explicit 64
    // also opts into retained parallel attention on an unmeasured GPU.
    let engine_options = if dtype == ModelDType::FP8 {
        engine_options.with_fp8_decode_attention(
            engine_options
                .fp8_decode_attention()
                .with_attention_block_size(
                    engine_options.attention_block_size_override(),
                ),
        )
    } else {
        engine_options
    };
    let engine_options = if dtype == ModelDType::BF16
        && device.is_cuda()
        && tau_models::load_model_config(path.as_ref())?.has_gdn_prefill()
    {
        let limit =
            ModelLoadOptions::from(engine_options).bf16_cuda_gdn_prefill_limit()?;
        engine_options.with_prefill_chunk_size(limit)
    } else {
        engine_options
    };
    if engine_options.prefill_chunk_size() == 0 {
        return Err(ModelLoadError::InvalidConfig(
            "prefill chunk size must be positive".to_owned(),
        ));
    }
    if engine_options.vram_metrics() && !device.is_cuda() {
        return Err(ModelLoadError::InvalidConfig(
            "--vram-metrics requires CUDA".to_owned(),
        ));
    }
    if engine_options.fp8_decode_attention().is_explicit()
        && (dtype != ModelDType::FP8
            || !device.is_cuda()
            || !engine_options.optimize_kernel())
    {
        return Err(ModelLoadError::InvalidConfig(
            "FP8 attention tile override requires optimized CUDA/FP8".to_owned(),
        ));
    }
    if engine_options.attention_block_size_override().is_some()
        && (!device.is_cuda()
            || !engine_options.optimize_kernel()
            || !(dtype == ModelDType::FP8
                || (dtype == ModelDType::BF16
                    && engine_options.cuda_graph() == crate::CudaGraphMode::Full)))
    {
        return Err(ModelLoadError::InvalidConfig(
            "explicit attention block size requires optimized CUDA/FP8, \
             or CUDA/BF16 with optimized kernels and --cuda-graph full"
                .to_owned(),
        ));
    }
    if engine_options.moe_prefill_config().is_some() {
        if !device.is_cuda()
            || dtype != ModelDType::BF16
            || !engine_options.optimize_kernel()
        {
            return Err(ModelLoadError::InvalidConfig(
                "explicit MoE prefill configuration requires CUDA/BF16 and optimized kernels".to_owned()));
        }
        let metadata = tau_models::load_model_config(path.as_ref())?;
        if !matches!(
            metadata.model_type.as_str(),
            "qwen3_5_moe" | "qwen3_5_moe_text"
        ) {
            return Err(ModelLoadError::InvalidConfig(
                "explicit MoE prefill configuration requires a Qwen3.5/3.6 MoE model"
                    .to_owned(),
            ));
        }
    }
    let root = path.as_ref().to_path_buf();
    if engine_options.cuda_graph().is_enabled() {
        load_cuda_graph_model_engine(root, device, dtype, engine_options, selection)
    } else {
        load_eager_model_engine(root, device, dtype, engine_options, selection)
    }
}

/// Loads every supported family on the caller's ordinary execution device.
fn load_eager_model_engine(
    root: PathBuf,
    device: Device,
    dtype: ModelDType,
    engine_options: EngineOptions,
    selection: &ChatTemplateSelection,
) -> Result<Box<dyn ChatInferenceEngine>, ModelLoadError> {
    // Native FP8 prepares attention on a private device even without replay.
    // Keep the caller's possibly populated CUDA handle unchanged.
    let device = if dtype == ModelDType::FP8 && device.is_cuda() {
        let candle::DeviceLocation::Cuda { gpu_id: gpu } = device.location() else {
            return Err(ModelLoadError::InvalidConfig(
                "FP8 attention tile override requires CUDA".to_owned(),
            ));
        };
        // SAFETY: This new device and its tensors remain private to the engine.
        unsafe { tau_models::new_capture_device(gpu) }
            .map_err(|e| ModelLoadError::Candle(e.to_string()))?
    } else {
        device
    };
    let loaded = load_model_with_options(
        &root,
        &device,
        dtype,
        ModelLoadOptions::from(engine_options),
    )?;

    if selection.is_explicit()
        && !matches!(
            &loaded,
            LoadedModel::Qwen3_5(_) | LoadedModel::Qwen3_5Moe(_)
        )
    {
        return Err(ModelLoadError::InvalidConfig(
            "chat template selection is supported for Qwen3.5 dense/MoE engines"
                .to_owned(),
        ));
    }
    match loaded {
        LoadedModel::Qwen3(mut loaded) => {
            let engine_options =
                configure_kv_cache_budget(&mut loaded, &device, engine_options, None)?;
            Ok(Box::new(Qwen3SafetensorsEngine::from_loaded(
                root,
                device,
                loaded,
                engine_options,
            )))
        }
        LoadedModel::Qwen3_5(mut loaded) => {
            let engine_options =
                configure_kv_cache_budget(&mut loaded, &device, engine_options, None)?;
            Ok(Box::new(Qwen3_5SafetensorsEngine::from_loaded(
                root,
                device,
                loaded,
                engine_options,
                selection,
            )?))
        }
        LoadedModel::Qwen3_5Moe(mut loaded) => {
            let measured_headroom =
                moe_workspace_headroom(&device, dtype, engine_options)?;
            let engine_options = configure_kv_cache_budget(
                &mut loaded,
                &device,
                engine_options,
                measured_headroom,
            )?;
            Ok(Box::new(Qwen3_5MoeSafetensorsEngine::from_loaded(
                root,
                device,
                loaded,
                engine_options,
                selection,
            )?))
        }
    }
}

/// Resolves graph support before allocating a model or creating a capture device.
fn load_cuda_graph_model_engine(
    root: PathBuf,
    device: Device,
    dtype: ModelDType,
    engine_options: EngineOptions,
    selection: &ChatTemplateSelection,
) -> Result<Box<dyn ChatInferenceEngine>, ModelLoadError> {
    let candle::DeviceLocation::Cuda { gpu_id } = device.location() else {
        return Err(ModelLoadError::InvalidConfig(format!(
            "--cuda-graph {} requires CUDA; select --cuda-graph none for CPU",
            engine_options.cuda_graph(),
        )));
    };
    let metadata = tau_models::load_model_config(&root)?;
    let model_name = model_id_from_path(&root);
    let dense = metadata.architecture == "Qwen3_5ForConditionalGeneration"
        && metadata.model_type == "qwen3_5";
    let fp8 = dtype == ModelDType::FP8;
    let moe = metadata.architecture == "Qwen3_5MoeForConditionalGeneration"
        && metadata.model_type == "qwen3_5_moe";
    let bf16_moe_graph =
        moe && dtype == ModelDType::BF16 && !engine_options.native_gdn_prefill();
    if !(dense || (moe && fp8) || bf16_moe_graph) {
        return Err(ModelLoadError::InvalidConfig(format!(
            "--cuda-graph {} is unavailable for {model_name} ({}, {dtype}); select --cuda-graph none",
            engine_options.cuda_graph(),
            metadata.model_type,
        )));
    }
    if !engine_options.optimize_kernel()
        || !matches!(dtype, ModelDType::BF16 | ModelDType::FP8)
    {
        return Err(ModelLoadError::InvalidConfig(format!(
            "--cuda-graph {} requires optimized CUDA BF16 or FP8 kernels; select --cuda-graph none",
            engine_options.cuda_graph(),
        )));
    }
    eprintln!(
        "tau-engine CUDA graph policy {}: required",
        engine_options.cuda_graph()
    );
    if !fp8 {
        eprintln!(
            "tau-engine prepared attention block size: {} context tokens; \
         CUDA threads per block: 256",
            engine_options.attention_block_size()
        );
    }

    // The caller's device may already have tensors. Never disable its tracking.
    // Create a separate device handle before allocating any model tensors instead.
    // SAFETY: This fresh device and all its tensors stay private to the engine.
    // Graph ownership makes these engines !Send/!Sync; &mut self serializes
    // prefill, input writes, reset, replay and readback on its original thread.
    let device = unsafe { tau_models::new_capture_device(gpu_id) }
        .map_err(|error| ModelLoadError::Candle(error.to_string()))?;
    let loaded = load_model_with_options(
        &root,
        &device,
        dtype,
        ModelLoadOptions::from(engine_options),
    )?;
    match loaded {
        LoadedModel::Qwen3_5(mut loaded) => {
            loaded.model.set_cuda_graph(engine_options.cuda_graph());
            let engine_options =
                configure_kv_cache_budget(&mut loaded, &device, engine_options, None)?;
            Ok(Box::new(Qwen3_5SafetensorsEngine::from_loaded(
                root,
                device,
                loaded,
                engine_options,
                selection,
            )?))
        }
        LoadedModel::Qwen3_5Moe(mut loaded) => {
            loaded.model.set_cuda_graph(engine_options.cuda_graph());
            if bf16_moe_graph
                && !tau_models::CausalLanguageModel::supports_graph_prefill_tail(
                    &loaded.model,
                )
            {
                return Err(ModelLoadError::InvalidConfig(
                    "full BF16 MoE graphs require a compatible FlashInfer GDN bundle"
                        .to_owned(),
                ));
            }
            let measured_headroom =
                moe_workspace_headroom(&device, dtype, engine_options)?;
            let engine_options = configure_kv_cache_budget(
                &mut loaded,
                &device,
                engine_options,
                measured_headroom,
            )?;
            Ok(Box::new(Qwen3_5MoeSafetensorsEngine::from_loaded(
                root,
                device,
                loaded,
                engine_options,
                selection,
            )?))
        }
        _ => Err(ModelLoadError::InvalidConfig(format!(
            "CUDA graph loading is not supported for {model_name}"
        ))),
    }
}

/// Capacity is counted in token slots across all attention layers, not bytes in
/// one layer. Always use the loaded model's real head counts and runtime dtype.
fn configure_kv_cache_budget<M: tau_models::CausalLanguageModel>(
    loaded: &mut LoadedCausalModel<M>,
    device: &Device,
    mut options: EngineOptions,
    measured_headroom: Option<usize>,
) -> Result<EngineOptions, ModelLoadError> {
    if let Some(limits) = options.token_limits {
        let (context, pool) = limits.resolve(loaded.context_window)?;
        let chunk = options.prefill_chunk_size().min(context);
        options.attention_capacity = loaded
            .model
            .prepared_attention_capacity(chunk, context)
            .map_err(|e| ModelLoadError::Candle(e.to_string()))?;
        if let Some(plan) = options.attention_capacity
            && context > plan.max_context
        {
            return Err(ModelLoadError::InvalidConfig(format!(
                "--context-length {context} exceeds the selected attention path's {}-token limit",
                plan.max_context,
            )));
        }
        let prefill_rows = options
            .attention_capacity
            .map_or(chunk, |plan| plan.prefill_rows);
        let decode_workspace_bytes = options
            .attention_capacity
            .map_or(0, |plan| plan.decode_workspace_bytes);
        let (kv, workspace) = loaded
            .model
            .kv_memory_per_token(prefill_rows)
            .map_err(|e| ModelLoadError::Candle(e.to_string()))?;
        let headroom_bytes = if device.is_cuda() && kv != 0 {
            let (free, total) = cuda_memory(device)?;
            KvCacheBudget::validate_server_memory(
                free,
                total,
                kv,
                workspace,
                decode_workspace_bytes,
                context,
                pool,
                measured_headroom,
            )?
        } else {
            0
        };
        // The model owns one serial request's buffers and reserves them on demand.
        // The global pool is charged at startup even when individual requests are smaller.
        loaded
            .model
            .set_kv_cache_capacity(context)
            .map_err(|e| ModelLoadError::Candle(e.to_string()))?;
        loaded.context_window = context;
        options.kv_cache_budget = Some(KvCacheBudget {
            max_kv_cache_capacity: pool,
            concurrent_requests: CONCURRENT_REQUESTS,
            headroom_bytes,
        });
        eprintln!(
            "tau-engine serving token limits: context_length={context}, max_total_tokens={pool}, kv_bytes_per_token={kv}, prefill_workspace_bytes_per_context_token={workspace}"
        );
        if let Some(plan) = options.attention_capacity {
            eprintln!(
                "tau-engine prepared attention: context_limit={}, prefill_rows={}, decode_workspace_bytes={}",
                plan.max_context, plan.prefill_rows, plan.decode_workspace_bytes
            );
        }
        return Ok(options);
    }
    if !options.auto_kv_cache_budget() || !device.is_cuda() {
        return Ok(options);
    }
    let (kv_bytes, workspace_bytes) = loaded
        .model
        .kv_memory_per_token(options.prefill_chunk_size().min(loaded.context_window))
        .map_err(|e| ModelLoadError::Candle(e.to_string()))?;
    if kv_bytes == 0 {
        return Ok(options);
    }
    let (free, total) = cuda_memory(device)?;
    let mut budget = KvCacheBudget::from_memory(
        free,
        total,
        kv_bytes,
        workspace_bytes,
        CONCURRENT_REQUESTS,
        measured_headroom,
    )?;
    if let Some(plan) = loaded
        .model
        .prepared_attention_capacity(
            options.prefill_chunk_size().min(loaded.context_window),
            loaded.context_window,
        )
        .map_err(|e| ModelLoadError::Candle(e.to_string()))?
    {
        budget.max_kv_cache_capacity = budget
            .max_kv_cache_capacity
            .min(plan.max_context.saturating_mul(CONCURRENT_REQUESTS));
    }
    let capacity = budget.per_request_capacity(loaded.context_window);
    loaded
        .model
        .set_kv_cache_capacity(capacity)
        .map_err(|e| ModelLoadError::Candle(e.to_string()))?;
    eprintln!(
        "tau-engine KV cache budget: max_kv_cache_capacity={} tokens, \
         concurrent_requests={}, per_request_capacity={} tokens, \
         kv_bytes_per_token={}, workspace_bytes_per_token={}, headroom_bytes={}, \
         free_vram_bytes={}, total_vram_bytes={}",
        budget.max_kv_cache_capacity,
        budget.concurrent_requests,
        capacity,
        kv_bytes,
        workspace_bytes,
        budget.headroom_bytes,
        free,
        total,
    );
    options.kv_cache_budget = Some(budget);
    Ok(options)
}

/// Resolves the measured scratch reserve for the selected CUDA BF16 MoE
/// prefill runner. KV, context-scaled prefill and decode scratch are still
/// charged by the caller. The ordinary reserve applies to other profiles.
fn moe_workspace_headroom(
    device: &Device,
    dtype: ModelDType,
    options: EngineOptions,
) -> Result<Option<usize>, ModelLoadError> {
    if !device.is_cuda()
        || dtype != ModelDType::BF16
        || !options.optimize_kernel()
        || options.native_moe_prefill()
    {
        return Ok(None);
    }

    let cuda = device
        .as_cuda_device()
        .map_err(|error| ModelLoadError::Candle(error.to_string()))?;
    let name = cuda
        .cuda_stream()
        .context()
        .name()
        .map_err(|error| ModelLoadError::Candle(error.to_string()))?;
    Ok(super::kv_budget::measured_cutlass_headroom(&name))
}

/// Samples free CUDA memory after deserializing weights and completing their uploads.
fn cuda_memory(device: &Device) -> Result<(usize, usize), ModelLoadError> {
    let cuda = device
        .as_cuda_device()
        .map_err(|e| ModelLoadError::Candle(e.to_string()))?;
    let stream = cuda.cuda_stream();
    stream
        .synchronize()
        .map_err(|e| ModelLoadError::Candle(e.to_string()))?;
    stream
        .context()
        .mem_get_info()
        .map_err(|e| ModelLoadError::Candle(e.to_string()))
}
