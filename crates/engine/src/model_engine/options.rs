//! Public engine settings and their construction-only loader conversion.

use super::kv_budget::KvCacheBudget;
use crate::model::{AttentionBlockSize, CudaGraphMode, ModelLoadOptions};

/// Authoritative engine configuration used for construction and runtime options.
/// Kernel selection is fixed when the model is built; it is not a live toggle.
/// The factory derives `ModelLoadOptions` from this value, then retains the original
/// options in the engine. A trace's kernel flag describes policy, not per-op hits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineOptions {
    optimize_kernel: bool,
    fused_bf16_prefill_attention: bool,
    paged_dense_prefill_attention: bool,
    native_decode_attention: bool,
    shared_prefill_tile: bool,
    cuda_graph: CudaGraphMode,
    prefill_chunk_size: Option<usize>,
    native_gdn_prefill: bool,
    native_moe_prefill: bool,
    native_moe_decode: bool,
    attention_block_size: Option<AttentionBlockSize>,
    fp8_decode_attention: crate::Fp8DecodeAttentionConfig,
    fp8_prefill_kernel: Option<crate::Fp8PrefillKernel>,
    fp8_decode_kernel: Option<crate::Fp8DecodeKernel>,
    gdn_prefill_warps: Option<crate::GdnPrefillWarps>,
    fp8_moe_config: Option<crate::Fp8MoeConfig>,
    moe_prefill_config: Option<crate::MoePrefillConfig>,
    moe_decode_options: Option<crate::MoeDecodeOptions>,
    tracing: bool,
    metrics: bool,
    vram_metrics: bool,
    auto_kv_cache_budget: bool,
    pub(super) token_limits: Option<TokenLimits>,
    pub(super) attention_capacity: Option<tau_models::PreparedAttentionCapacity>,
    pub(super) kv_cache_budget: Option<KvCacheBudget>,
}

/// Holds the server's startup token limits. Omission lets the factory apply
/// the serving default and honor smaller checkpoint contexts. The factory
/// validates these values before enabling request admission or CUDA capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct TokenLimits {
    pub(super) context_length: Option<usize>,
    pub(super) max_total_tokens: Option<usize>,
}

impl Default for EngineOptions {
    /// Keeps default kernel selection aligned with standalone model loading.
    fn default() -> Self {
        Self {
            optimize_kernel: ModelLoadOptions::default().optimize_kernel(),
            fused_bf16_prefill_attention: ModelLoadOptions::default()
                .fused_bf16_prefill_attention(),
            paged_dense_prefill_attention: ModelLoadOptions::default()
                .paged_dense_prefill_attention(),
            native_decode_attention: ModelLoadOptions::default()
                .native_decode_attention(),
            shared_prefill_tile: ModelLoadOptions::default().shared_prefill_tile(),
            cuda_graph: CudaGraphMode::None,
            prefill_chunk_size: None,
            native_gdn_prefill: false,
            native_moe_prefill: false,
            native_moe_decode: false,
            attention_block_size: None,
            fp8_decode_attention: crate::Fp8DecodeAttentionConfig::default(),
            fp8_prefill_kernel: None,
            fp8_decode_kernel: None,
            gdn_prefill_warps: None,
            fp8_moe_config: None,
            moe_prefill_config: None,
            moe_decode_options: None,
            tracing: false,
            metrics: false,
            vram_metrics: false,
            auto_kv_cache_budget: false,
            token_limits: None,
            attention_capacity: None,
            kv_cache_budget: None,
        }
    }
}

impl EngineOptions {
    /// Carries immutable recurrence tuning into model construction, before graph
    /// preparation. Requests cannot change a live model's state layout or policy.
    pub fn with_gdn_prefill_warps(mut self, warps: crate::GdnPrefillWarps) -> Self {
        self.gdn_prefill_warps = Some(warps);
        self
    }

    /// Shares model-loading defaults while retaining explicit/omitted distinction.
    pub fn gdn_prefill_warps(self) -> crate::GdnPrefillWarps {
        ModelLoadOptions::from(self).gdn_prefill_warps()
    }

    pub fn gdn_prefill_warps_override(self) -> Option<crate::GdnPrefillWarps> {
        self.gdn_prefill_warps
    }

    /// Carries hidden QK/PV requests to cold model construction. Request handlers
    /// retain the resulting geometry; options never change during graph replay.
    pub fn with_fp8_decode_attention(
        mut self,
        config: crate::Fp8DecodeAttentionConfig,
    ) -> Self {
        self.fp8_decode_attention = config;
        self
    }

    /// Preserves independent automatic axes through loader conversion.
    pub fn fp8_decode_attention(self) -> crate::Fp8DecodeAttentionConfig {
        self.fp8_decode_attention
    }

    /// Retain independent hidden FP8 expert choices until model construction;
    /// no request can mutate workspaces or tuned BF16 execution policy.
    pub fn with_fp8_moe_config(mut self, config: crate::Fp8MoeConfig) -> Self {
        self.fp8_moe_config = Some(config);
        self
    }

    /// Share the loader's default policy instead of duplicating dtype behavior.
    pub fn fp8_moe_config(self) -> crate::Fp8MoeConfig {
        ModelLoadOptions::from(self).fp8_moe_config()
    }

    /// Keep ordinary models free of an implicit FP8-only tuning request.
    pub fn fp8_moe_config_override(self) -> Option<crate::Fp8MoeConfig> {
        self.fp8_moe_config
    }

    /// Retain a hidden decode tuning override until model construction resolves
    /// the selected GPU/geometry. Requests cannot change this immutable policy.
    pub fn with_fp8_decode_kernel(mut self, kernel: crate::Fp8DecodeKernel) -> Self {
        self.fp8_decode_kernel = Some(kernel);
        self
    }

    /// Share the loader's default policy without duplicating resolution rules.
    pub fn fp8_decode_kernel(self) -> crate::Fp8DecodeKernel {
        ModelLoadOptions::from(self).fp8_decode_kernel()
    }

    /// Preserve implicit selection independently from an explicit baseline.
    pub fn fp8_decode_kernel_override(self) -> Option<crate::Fp8DecodeKernel> {
        self.fp8_decode_kernel
    }
    /// Carries an explicit FP8 prefill implementation from startup to model
    /// construction. It never changes per HTTP request; short rows keep baseline.
    pub fn with_fp8_prefill_kernel(mut self, kernel: crate::Fp8PrefillKernel) -> Self {
        self.fp8_prefill_kernel = Some(kernel);
        self
    }

    /// Uses the loader's single resolution policy for the effective FP8 setting.
    /// The result describes construction policy, not a per-projection receipt.
    pub fn fp8_prefill_kernel(self) -> crate::Fp8PrefillKernel {
        ModelLoadOptions::from(self).fp8_prefill_kernel()
    }

    /// Retains omission versus an explicit control during loader conversion.
    pub fn fp8_prefill_kernel_override(self) -> Option<crate::Fp8PrefillKernel> {
        self.fp8_prefill_kernel
    }
    /// Retains exact-profile construction callers. Auto budgets use the options
    /// builder below; both feed one construction-time source of configuration.
    pub fn with_moe_decode_config(
        mut self,
        config: Option<crate::MoeDecodeConfig>,
    ) -> Self {
        self.moe_decode_options = config.map(crate::MoeDecodeOptions::from);
        self
    }
    /// Legacy exact accessor. Automatic selections need device resolution;
    /// callers inspecting startup options use `moe_decode_options`.
    pub fn moe_decode_config(self) -> Option<crate::MoeDecodeConfig> {
        self.moe_decode_options
            .and_then(crate::MoeDecodeOptions::exact_config)
    }
    /// Carries startup selections to model construction, where device resolution
    /// happens once before token execution and graph capture.
    pub fn with_moe_decode_options(
        mut self,
        options: Option<crate::MoeDecodeOptions>,
    ) -> Self {
        self.moe_decode_options = options;
        self
    }
    pub fn moe_decode_options(self) -> Option<crate::MoeDecodeOptions> {
        self.moe_decode_options
    }

    /// Select compiled MoE prefill tiles before model allocation; runtime requests
    /// cannot change this setting or the retained dispatch/scratch layout.
    pub fn with_moe_prefill_config(
        mut self,
        config: Option<crate::MoePrefillConfig>,
    ) -> Self {
        self.moe_prefill_config = config;
        self
    }
    pub fn moe_prefill_config(self) -> Option<crate::MoePrefillConfig> {
        self.moe_prefill_config
    }

    /// Let the factory size Qwen3.5 CUDA KV caches from post-load free VRAM.
    /// tau-server enables this automatically; standalone model callers opt in.
    pub fn with_auto_kv_cache_budget(mut self, enabled: bool) -> Self {
        self.auto_kv_cache_budget = enabled;
        self
    }

    pub fn auto_kv_cache_budget(self) -> bool {
        self.auto_kv_cache_budget
    }

    /// Default prompt context and shared KV token budget for server callers.
    pub const DEFAULT_SERVING_TOKEN_LIMIT: usize = 16_384;

    /// Configures the per-request context and shared KV pool before serving.
    /// A missing setting uses the serving default. Callers that omit this
    /// method retain the standalone engine's existing context policy.
    pub fn with_token_limits(
        mut self,
        context_length: Option<usize>,
        max_total_tokens: Option<usize>,
    ) -> Self {
        self.token_limits = Some(TokenLimits {
            context_length,
            max_total_tokens,
        });
        self
    }

    /// Fixed prefill chunk size. The requested graph policy must cover every span.
    pub const DEFAULT_PREFILL_CHUNK_SIZE: usize = 256;

    /// Selects a positive prefill chunk size. The loader rejects zero.
    pub fn with_prefill_chunk_size(mut self, prefill_chunk_size: usize) -> Self {
        self.prefill_chunk_size = Some(prefill_chunk_size);
        self
    }

    pub fn prefill_chunk_size(self) -> usize {
        self.prefill_chunk_size
            .unwrap_or(Self::DEFAULT_PREFILL_CHUNK_SIZE)
    }

    /// Preserves omission until the model family and dtype resolve the default.
    pub(super) fn requested_prefill_chunk_size(self) -> Option<usize> {
        self.prefill_chunk_size
    }

    /// Selects the explicit native GDN control for BF16 CUDA models.
    pub fn with_native_gdn_prefill(mut self, enabled: bool) -> Self {
        self.native_gdn_prefill = enabled;
        self
    }

    pub fn native_gdn_prefill(self) -> bool {
        self.native_gdn_prefill
    }

    /// Requests the native BF16 expert prefill control at model load.
    pub fn with_native_moe_prefill(mut self, enabled: bool) -> Self {
        self.native_moe_prefill = enabled;
        self
    }

    pub(super) fn native_moe_prefill(self) -> bool {
        self.native_moe_prefill
    }

    /// Selects the native BF16 routed decode control for testing at model load.
    pub fn with_native_moe_decode(mut self, enabled: bool) -> Self {
        self.native_moe_decode = enabled;
        self
    }

    /// Context tokens per prepared decode attention tile, fixed at construction.
    pub fn with_attention_block_size(mut self, size: AttentionBlockSize) -> Self {
        self.attention_block_size = Some(size);
        self
    }

    /// Returns context tokens per tile, defaulting to the measured 64 tokens.
    pub fn attention_block_size(self) -> AttentionBlockSize {
        self.attention_block_size.unwrap_or_default()
    }

    /// Preserves omission through option conversion. FP8 uses an explicit value
    /// as its QK tile, including 64; omission keeps automatic hardware selection.
    pub fn attention_block_size_override(self) -> Option<AttentionBlockSize> {
        self.attention_block_size
    }

    /// Creates an engine configuration with CUDA graphs and instrumentation disabled.
    pub fn new() -> Self {
        Self::default()
    }

    /// Chooses the kernel policy used to construct the model and label its traces.
    pub fn with_optimize_kernel(mut self, optimize_kernel: bool) -> Self {
        self.optimize_kernel = optimize_kernel;
        self
    }

    /// Returns the model's construction-time kernel policy.
    pub fn optimize_kernel(self) -> bool {
        self.optimize_kernel
    }

    /// Chooses fused or grouped attention for eligible BF16 prefill before
    /// the factory loads the model or prepares CUDA graphs.
    pub fn with_fused_bf16_prefill_attention(mut self, enabled: bool) -> Self {
        self.fused_bf16_prefill_attention = enabled;
        self
    }

    /// Returns the engine's construction-time fused prefill attention preference.
    pub fn fused_bf16_prefill_attention(self) -> bool {
        self.fused_bf16_prefill_attention
    }

    /// Selects paged dense BF16 prefill or the previous linear-cache policy.
    pub fn with_paged_dense_prefill_attention(mut self, enabled: bool) -> Self {
        self.paged_dense_prefill_attention = enabled;
        self
    }

    /// Returns the dense prefill cache-layout preference passed to the loader.
    pub fn paged_dense_prefill_attention(self) -> bool {
        self.paged_dense_prefill_attention
    }

    /// Selects the native reference when constructing the hybrid CUDA decoder.
    pub fn with_native_decode_attention(mut self, enabled: bool) -> Self {
        self.native_decode_attention = enabled;
        self
    }

    /// Reports the explicit native decode request that is forwarded to model loading.
    pub fn native_decode_attention(self) -> bool {
        self.native_decode_attention
    }

    /// Sets the shared K/V staging preference before fused dense BF16 prefill
    /// launches and their graph workspaces are prepared.
    pub fn with_shared_prefill_tile(mut self, enabled: bool) -> Self {
        self.shared_prefill_tile = enabled;
        self
    }

    /// Returns the shared staging preference passed to the model loader.
    pub fn shared_prefill_tile(self) -> bool {
        self.shared_prefill_tile
    }

    /// Selects graph scope; supported regions may remain eager when appropriate.
    pub fn with_cuda_graph(mut self, cuda_graph: CudaGraphMode) -> Self {
        self.cuda_graph = cuda_graph;
        self
    }

    /// Returns the configured CUDA graph preference, not the active execution mode.
    pub fn cuda_graph(self) -> CudaGraphMode {
        self.cuda_graph
    }

    /// Enables host timing and output-logit fingerprints at token boundaries.
    /// Decode also collects host phases and CUDA-event timings when available.
    /// This does not enable CUDA capture or record intermediate layer/state tensors.
    pub fn with_tracing(mut self, tracing: bool) -> Self {
        self.tracing = tracing;
        self
    }

    /// Returns whether generation requests should collect execution traces.
    pub fn tracing(self) -> bool {
        self.tracing
    }

    /// Enables lightweight serving-rate logs without numerical tracing.
    pub fn with_metrics(mut self, metrics: bool) -> Self {
        self.metrics = metrics;
        self
    }

    pub fn metrics(self) -> bool {
        self.metrics
    }

    /// Samples process VRAM independently of throughput logs and numerical traces.
    pub fn with_vram_metrics(mut self, vram_metrics: bool) -> Self {
        self.vram_metrics = vram_metrics;
        self
    }

    pub fn vram_metrics(self) -> bool {
        self.vram_metrics
    }
}

impl From<ModelLoadOptions> for EngineOptions {
    /// Retains model construction choices, including graph mode, and defaults
    /// engine-only instrumentation and limits.
    fn from(options: ModelLoadOptions) -> Self {
        Self {
            optimize_kernel: options.optimize_kernel(),
            fused_bf16_prefill_attention: options.fused_bf16_prefill_attention(),
            paged_dense_prefill_attention: options.paged_dense_prefill_attention(),
            native_decode_attention: options.native_decode_attention(),
            shared_prefill_tile: options.shared_prefill_tile(),
            cuda_graph: options.moe_prefill_graph(),
            prefill_chunk_size: options.prefill_chunk_size(),
            native_gdn_prefill: options.native_gdn_prefill(),
            native_moe_prefill: options.native_moe_prefill(),
            native_moe_decode: options.native_moe_decode(),
            attention_block_size: options.attention_block_size_override(),
            fp8_decode_attention: options.fp8_decode_attention(),
            fp8_prefill_kernel: options.fp8_prefill_kernel_override(),
            fp8_decode_kernel: options.fp8_decode_kernel_override(),
            gdn_prefill_warps: options.gdn_prefill_warps_override(),
            fp8_moe_config: options.fp8_moe_config_override(),
            moe_prefill_config: options.moe_prefill_config(),
            moe_decode_options: options.moe_decode_options(),
            tracing: false,
            metrics: false,
            vram_metrics: false,
            auto_kv_cache_budget: false,
            token_limits: None,
            attention_capacity: None,
            kv_cache_budget: None,
        }
    }
}

impl From<EngineOptions> for ModelLoadOptions {
    /// Projects only construction settings into the model loader.
    fn from(options: EngineOptions) -> Self {
        let mut load = Self::new()
            .with_optimize_kernel(options.optimize_kernel())
            .with_fused_bf16_prefill_attention(options.fused_bf16_prefill_attention())
            .with_paged_dense_prefill_attention(options.paged_dense_prefill_attention())
            .with_native_decode_attention(options.native_decode_attention())
            .with_shared_prefill_tile(options.shared_prefill_tile())
            .with_native_gdn_prefill(options.native_gdn_prefill())
            .with_native_moe_prefill(options.native_moe_prefill)
            .with_native_moe_decode(options.native_moe_decode)
            .with_moe_prefill_graph(options.cuda_graph())
            .with_fp8_decode_attention(options.fp8_decode_attention())
            .with_moe_prefill_config(options.moe_prefill_config())
            .with_moe_decode_options(options.moe_decode_options());
        if let Some(size) = options.requested_prefill_chunk_size() {
            load = load.with_prefill_chunk_size(size);
        }
        if let Some(size) = options.attention_block_size_override() {
            load = load.with_attention_block_size(size);
        }
        if let Some(kernel) = options.fp8_decode_kernel_override() {
            load = load.with_fp8_decode_kernel(kernel);
        }
        if let Some(warps) = options.gdn_prefill_warps_override() {
            load = load.with_gdn_prefill_warps(warps);
        }
        if let Some(config) = options.fp8_moe_config_override() {
            load = load.with_fp8_moe_config(config);
        }
        match options.fp8_prefill_kernel_override() {
            Some(kernel) => load.with_fp8_prefill_kernel(kernel),
            None => load,
        }
    }
}
