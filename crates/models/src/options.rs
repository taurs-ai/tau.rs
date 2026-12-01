//! Caller choices for model construction and execution.
//!
//! The loader checks startup compatibility and passes validated choices to the
//! family constructor and its components.

mod attention;
mod graph;

pub use attention::Fp8DecodeAttentionConfig;
pub use graph::CudaGraphMode;

/// Context tokens per prepared decode tile, chosen before scratch/capture.
/// BF16 partitions the context for attention and merging; FP8 uses this as its
/// QK context tile while keeping whole-prefix softmax and independent PV tiling.
/// The value counts tokens, not CUDA threads or PV output features.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum AttentionBlockSize {
    Tokens32 = 32,
    #[default]
    Tokens64 = 64,
    Tokens128 = 128,
    Tokens256 = 256,
}

impl AttentionBlockSize {
    pub const fn tokens(self) -> usize {
        self as usize
    }
}

impl std::fmt::Display for AttentionBlockSize {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.tokens().fmt(f)
    }
}

impl std::str::FromStr for AttentionBlockSize {
    type Err = String;

    /// Check for supported attention block sizes.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "32" => Ok(Self::Tokens32),
            "64" => Ok(Self::Tokens64),
            "128" => Ok(Self::Tokens128),
            "256" => Ok(Self::Tokens256),
            _ => Err(format!(
                "invalid --attention-block-size value {value:?}; \
                 expected 32, 64, 128, or 256"
            )),
        }
    }
}

/// Construction policy shared with architecture-independent components.
/// The engine supplies execution preferences; validated family loading adds
/// checkpoint precision. Request tracing and mutable generation state stay with
/// their runtime owners rather than this copyable construction value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelLoadOptions {
    optimize_kernel: bool,
    native_gdn_prefill: bool,
    native_moe_prefill: bool,
    native_moe_decode: bool,
    moe_prefill_graph: crate::CudaGraphMode,
    prefill_chunk_size: Option<usize>,
    attention_block_size: Option<AttentionBlockSize>,
    fp8_decode_attention: Fp8DecodeAttentionConfig,
    reference_precision: bool,
    model_dtype: crate::ModelDType,
    fp8_prefill_kernel: Option<crate::Fp8PrefillKernel>,
    fp8_decode_kernel: Option<crate::Fp8DecodeKernel>,
    gdn_prefill_warps: Option<crate::GdnPrefillWarps>,
    dense_block_prefill: bool,
    fused_bf16_prefill_attention: bool,
    paged_dense_prefill_attention: bool,
    native_decode_attention: bool,
    paged_moe_prefill_attention: bool,
    shared_prefill_tile: bool,
    fp8_moe_config: Option<crate::Fp8MoeConfig>,
    moe_prefill_config: Option<crate::MoePrefillConfig>,
    moe_decode_options: Option<crate::MoeDecodeOptions>,
}

impl Default for ModelLoadOptions {
    /// Enables matching tau.rs kernels unless the caller explicitly opts out.
    fn default() -> Self {
        Self {
            optimize_kernel: true,
            native_gdn_prefill: false,
            native_moe_prefill: false,
            native_moe_decode: false,
            moe_prefill_graph: crate::CudaGraphMode::None,
            prefill_chunk_size: None,
            attention_block_size: None,
            fp8_decode_attention: Fp8DecodeAttentionConfig::default(),
            reference_precision: false,
            model_dtype: crate::ModelDType::F32,
            fp8_prefill_kernel: None,
            fp8_decode_kernel: None,
            gdn_prefill_warps: None,
            dense_block_prefill: false,
            fused_bf16_prefill_attention: true,
            paged_dense_prefill_attention: true,
            native_decode_attention: false,
            paged_moe_prefill_attention: false,
            shared_prefill_tile: false,
            fp8_moe_config: None,
            moe_prefill_config: None,
            moe_decode_options: None,
        }
    }
}

impl ModelLoadOptions {
    /// Default outer batch for BF16 CUDA GDN serving.
    pub const DEFAULT_FLASHINFER_PREFILL_CHUNK_SIZE: usize =
        tau_cuda_kernels::FlashInferGdn::MAX_TOKENS;

    /// Explicitly selects Tau's native BF16 CUDA GDN reference at model load.
    pub fn with_native_gdn_prefill(mut self, enabled: bool) -> Self {
        self.native_gdn_prefill = enabled;
        self
    }

    pub fn native_gdn_prefill(self) -> bool {
        self.native_gdn_prefill
    }

    /// Selects Tau's original BF16 CUDA expert prefill for explicit controls.
    pub fn with_native_moe_prefill(mut self, enabled: bool) -> Self {
        self.native_moe_prefill = enabled;
        self
    }

    pub fn native_moe_prefill(self) -> bool {
        self.native_moe_prefill
    }

    /// Selects Tau's native BF16 CUDA routed decode reference at model load.
    pub fn with_native_moe_decode(mut self, enabled: bool) -> Self {
        self.native_moe_decode = enabled;
        self
    }

    pub fn native_moe_decode(self) -> bool {
        self.native_moe_decode
    }

    /// Carries the requested graph mode into expert backend startup validation.
    pub fn with_moe_prefill_graph(mut self, mode: crate::CudaGraphMode) -> Self {
        self.moe_prefill_graph = mode;
        self
    }

    pub fn moe_prefill_graph(self) -> crate::CudaGraphMode {
        self.moe_prefill_graph
    }

    /// Retains the caller's configured outer limit for model-load preflight.
    pub fn with_prefill_chunk_size(mut self, size: usize) -> Self {
        self.prefill_chunk_size = Some(size);
        self
    }

    pub fn prefill_chunk_size(self) -> Option<usize> {
        self.prefill_chunk_size
    }

    /// Resolve and validate the outer limit before graph and weight loading.
    pub fn bf16_cuda_gdn_prefill_limit(self) -> Result<usize, crate::ModelLoadError> {
        let limit = self
            .prefill_chunk_size
            .unwrap_or(Self::DEFAULT_FLASHINFER_PREFILL_CHUNK_SIZE);
        if self.native_gdn_prefill && limit > 256 {
            return Err(crate::ModelLoadError::InvalidConfig(
                "Tau's native chunked gdn accepts prefill chunk size up to 256"
                    .to_owned(),
            ));
        }
        if !self.native_gdn_prefill
            && !(2..=Self::DEFAULT_FLASHINFER_PREFILL_CHUNK_SIZE).contains(&limit)
        {
            return Err(crate::ModelLoadError::InvalidConfig(format!(
                "variable-length FlashInfer GDN accepts prefill chunk sizes 2–2048; requested {limit}"
            )));
        }
        Ok(limit)
    }

    /// Retains a startup recurrence request until GDN construction resolves its
    /// exact prefill layout. Other operators and one-token decode are independent.
    pub fn with_gdn_prefill_warps(mut self, warps: crate::GdnPrefillWarps) -> Self {
        self.gdn_prefill_warps = Some(warps);
        self
    }

    /// Preserves omission through engine conversion and unsupported-path checks.
    pub fn gdn_prefill_warps_override(self) -> Option<crate::GdnPrefillWarps> {
        self.gdn_prefill_warps
    }

    /// Supplies one automatic default; native launchers only receive resolved counts.
    pub fn gdn_prefill_warps(self) -> crate::GdnPrefillWarps {
        self.gdn_prefill_warps.unwrap_or_default()
    }

    /// Carries immutable attention tile requests into each FP8 layer. Independent
    /// auto axes retain measured defaults until device/capacity are known.
    pub fn with_fp8_decode_attention(
        mut self,
        config: Fp8DecodeAttentionConfig,
    ) -> Self {
        self.fp8_decode_attention = config;
        self
    }

    /// Returns the original request, preserving omission through engine conversion.
    pub fn fp8_decode_attention(self) -> Fp8DecodeAttentionConfig {
        self.fp8_decode_attention
    }

    /// Carry FP8-only expert controls without changing tuned BF16 preferences.
    /// Phase choices are fixed before workspace allocation and graph preparation.
    pub fn with_fp8_moe_config(mut self, config: crate::Fp8MoeConfig) -> Self {
        self.fp8_moe_config = Some(config);
        self
    }

    /// Resolve omission independently from ordinary dtypes. Disabled optional
    /// optimizations retain the original expert loop unless explicitly requested.
    pub fn fp8_moe_config(self) -> crate::Fp8MoeConfig {
        self.fp8_moe_config.unwrap_or_else(|| {
            if self.optimize_kernel {
                crate::Fp8MoeConfig::default()
            } else {
                crate::Fp8MoeConfig {
                    prefill: crate::Fp8MoeKernel::Reference,
                    decode: crate::Fp8MoeKernel::Reference,
                }
            }
        })
    }

    /// Preserve no override through engine conversion and dtype/device preflight.
    pub fn fp8_moe_config_override(self) -> Option<crate::Fp8MoeConfig> {
        self.fp8_moe_config
    }

    /// Override M=1 execution for validation/tuning. Omission stays distinct from
    /// an explicit FP8-only request, preserving ordinary F32/BF16 startup.
    pub fn with_fp8_decode_kernel(mut self, kernel: crate::Fp8DecodeKernel) -> Self {
        self.fp8_decode_kernel = Some(kernel);
        self
    }

    /// Components resolve Auto for their GPU/N/K once. Disabled optional
    /// optimizations use baseline unless the caller supplies an explicit request.
    pub fn fp8_decode_kernel(self) -> crate::Fp8DecodeKernel {
        self.fp8_decode_kernel.unwrap_or_else(|| {
            if self.optimize_kernel {
                crate::Fp8DecodeKernel::default()
            } else {
                crate::Fp8DecodeKernel::Baseline
            }
        })
    }

    /// Preserve an omitted setting through engine conversion and preflight.
    pub fn fp8_decode_kernel_override(self) -> Option<crate::Fp8DecodeKernel> {
        self.fp8_decode_kernel
    }
    /// Overrides native FP8 operand staging before projections are constructed.
    /// Keeping omission separate from explicit baseline lets ordinary F32/BF16
    /// loads ignore FP8 defaults while preserving exact tuning controls.
    pub fn with_fp8_prefill_kernel(mut self, kernel: crate::Fp8PrefillKernel) -> Self {
        self.fp8_prefill_kernel = Some(kernel);
        self
    }

    /// Supplies the FP8 request for component construction. Optimized omission
    /// selects Auto; each Linear caches hardware/geometry and resolves a tile
    /// when row count is known. Disabled optional optimizations retain baseline.
    /// Ordinary projections ignore this policy; fewer than 16 rows stay baseline.
    pub fn fp8_prefill_kernel(self) -> crate::Fp8PrefillKernel {
        self.fp8_prefill_kernel.unwrap_or_else(|| {
            if self.optimize_kernel {
                crate::Fp8PrefillKernel::default()
            } else {
                crate::Fp8PrefillKernel::Baseline
            }
        })
    }

    /// Preserves explicit requests through engine conversion and preflight.
    /// An omitted option must not become an explicit FP8-only request on BF16.
    pub fn fp8_prefill_kernel_override(self) -> Option<crate::Fp8PrefillKernel> {
        self.fp8_prefill_kernel
    }
    /// Carries validated checkpoint precision from family loading into shared
    /// components. Callers cannot enable FP8 execution by bypassing the loader.
    pub(crate) fn with_model_dtype(mut self, dtype: crate::ModelDType) -> Self {
        self.model_dtype = dtype;
        self
    }

    /// Enables optional FP8 companions only after validated model construction.
    /// Synthetic/ordinary builders may advertise arbitrary tensor names, so a
    /// companion-name lookup alone cannot determine a projection's precision.
    pub(crate) fn fp8_weights(self) -> bool {
        self.model_dtype == crate::ModelDType::FP8
    }

    /// Selects the wider decoder residual from validated checkpoint precision.
    /// FP8 activations also use BF16, so activation dtype cannot select this path.
    pub(crate) fn fp32_residual(self) -> bool {
        self.model_dtype == crate::ModelDType::BF16
    }

    /// The dense FP8 model loader opts into construction-time hardware selection.
    /// Other model families keep their independently qualified recurrence.
    pub(crate) fn with_dense_block_prefill(mut self) -> Self {
        self.dense_block_prefill = true;
        self
    }

    /// Preserves dtype-specific norm/convolution/projection contracts while
    /// forwarding one common recurrence request. Unquantized norm masters and
    /// the FP8 BF16-normalization boundary retain their accepted storage policy;
    /// native prefill recurrence state/arithmetic remains FP32 for both dtypes.
    pub(crate) fn gdn_precision(self) -> crate::components::GdnPrecision {
        let mut precision = if self.model_dtype == crate::ModelDType::FP8 {
            crate::components::GdnPrecision {
                norm_dtype: candle::DType::BF16,
                dense_block_prefill: self.dense_block_prefill,
                fp8_weights: true,
                flashinfer_prefill: false,
                fp8_prefill_kernel: self.fp8_prefill_kernel(),
                fp8_decode_kernel: self.fp8_decode_kernel(),
                gdn_prefill_warps: crate::GdnPrefillWarps::Auto,
                bf16_convolution_products: true,
                packed_prefill: true,
                #[cfg(test)]
                narrow_prefill_fixture: false,
            }
        } else {
            crate::components::GdnPrecision::default()
        };
        precision.gdn_prefill_warps = self.gdn_prefill_warps();
        precision.flashinfer_prefill =
            self.model_dtype == crate::ModelDType::BF16 && !self.native_gdn_prefill;
        precision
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

    /// Fix both MoE prefill projection geometries before device scratch is built.
    /// None selects the validated device default; an explicit choice must execute.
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

    /// Selects FP32 gates/rotary tables and reference prefill Q/K storage for
    /// MoE and native dense FP8 construction. Ordinary dense BF16 retains its
    /// existing arithmetic; this changes no recurrent-state storage precision.
    pub(crate) fn with_reference_precision(mut self) -> Self {
        self.reference_precision = true;
        self
    }

    /// Requests fused context for eligible BF16 CUDA spans. Family loaders
    /// resolve the preference before allocating cache and graph workspaces.
    pub fn with_fused_bf16_prefill_attention(mut self, enabled: bool) -> Self {
        self.fused_bf16_prefill_attention = enabled;
        self
    }

    /// Returns the fused attention preference carried into model construction.
    pub fn fused_bf16_prefill_attention(self) -> bool {
        self.fused_bf16_prefill_attention
    }

    /// Enables the shared paged backend for eligible dense BF16 attention.
    /// Disabling it restores the dense linear-cache policy for comparisons.
    pub fn with_paged_dense_prefill_attention(mut self, enabled: bool) -> Self {
        self.paged_dense_prefill_attention = enabled;
        self
    }

    /// Returns the dense cache-layout preference used during layer construction.
    pub fn paged_dense_prefill_attention(self) -> bool {
        self.paged_dense_prefill_attention
    }

    /// Selects the retained native full-attention decoder for hybrid CUDA models.
    pub fn with_native_decode_attention(mut self, enabled: bool) -> Self {
        self.native_decode_attention = enabled;
        self
    }

    /// Returns whether the caller explicitly selected native decode attention.
    pub fn native_decode_attention(self) -> bool {
        self.native_decode_attention
    }

    /// Routes the fused attention setting through the MoE paged backend selector.
    pub(crate) fn with_moe_prefill_attention(mut self) -> Self {
        self.paged_moe_prefill_attention = self.fused_bf16_prefill_attention;
        self.fused_bf16_prefill_attention = false;
        self
    }

    /// Returns the MoE attention preference before device and bundle checks.
    pub(crate) fn paged_moe_prefill_attention(self) -> bool {
        self.paged_moe_prefill_attention
    }

    /// Requests one staged K/V tile for each four-head group in fused dense
    /// BF16 prefill. The layer uses this when preparing eligible CUDA launches.
    pub fn with_shared_prefill_tile(mut self, enabled: bool) -> Self {
        self.shared_prefill_tile = enabled;
        self
    }

    /// Returns the shared staging preference passed to prefill layer construction.
    pub fn shared_prefill_tile(self) -> bool {
        self.shared_prefill_tile
    }

    /// Reports the model-family precision preset selected before construction.
    pub(crate) fn reference_precision(self) -> bool {
        self.reference_precision
    }
    /// Creates options that prefer matching repository-owned kernels.
    pub fn new() -> Self {
        Self::default()
    }

    /// Enables custom-first dispatch or forces Candle reference implementations.
    pub fn with_optimize_kernel(mut self, optimize_kernel: bool) -> Self {
        self.optimize_kernel = optimize_kernel;
        self
    }

    /// Returns whether model components should prefer matching custom kernels.
    pub fn optimize_kernel(self) -> bool {
        self.optimize_kernel
    }

    /// Selects prepared decode's fixed context tile before allocating graph scratch.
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
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies that both constructors enable optimized kernels.
    #[test]
    fn optimized_kernels_are_enabled_by_default() {
        assert!(ModelLoadOptions::default().optimize_kernel());
        assert!(ModelLoadOptions::new().optimize_kernel());
    }

    /// Verifies that callers can force the reference implementation.
    #[test]
    fn optimized_kernels_can_be_disabled_for_reference_execution() {
        let options = ModelLoadOptions::new().with_optimize_kernel(false);
        assert!(!options.optimize_kernel());
    }

    /// Sharing the recurrence request must preserve each dtype's independently
    /// accepted norm, convolution and projection policy, including omission.
    #[test]
    fn recurrence_requests_preserve_bf16_fp8_precision_contracts() {
        for dtype in [crate::ModelDType::BF16, crate::ModelDType::FP8] {
            let options = ModelLoadOptions::default().with_model_dtype(dtype);
            assert_eq!(options.gdn_prefill_warps_override(), None);
            for count in ["auto", "1", "2", "4", "8"] {
                let request = count.parse().unwrap();
                let p = options.with_gdn_prefill_warps(request).gdn_precision();
                assert_eq!(p.gdn_prefill_warps, request);
                let fp8 = dtype == crate::ModelDType::FP8;
                assert_eq!(p.fp8_weights, fp8);
                assert_eq!(p.bf16_convolution_products, fp8);
                assert_eq!(p.packed_prefill, fp8);
                assert_eq!(
                    p.norm_dtype,
                    if fp8 {
                        candle::DType::BF16
                    } else {
                        candle::DType::F32
                    }
                );
            }
        }
    }
}
