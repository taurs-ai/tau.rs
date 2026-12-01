//! GDN model dimensions and construction-time precision policy.

use candle::DType;
use candle_nn::Activation;

/// Dimensions and numerical choices needed to construct a Gated DeltaNet layer.
#[derive(Debug, Clone)]
pub(crate) struct GatedDeltaNetConfig {
    pub(crate) hidden_size: usize,
    pub(crate) conv_kernel_size: usize,
    pub(crate) key_head_dim: usize,
    pub(crate) value_head_dim: usize,
    pub(crate) num_key_heads: usize,
    pub(crate) num_value_heads: usize,
    pub(crate) norm_eps: f64,
    pub(crate) conv_activation: Activation,
    pub(crate) gate_activation: Activation,
}

impl GatedDeltaNetConfig {
    /// Checks dimensions required by projection, convolution, and head reshaping.
    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.hidden_size == 0
            || self.conv_kernel_size == 0
            || self.key_head_dim == 0
            || self.value_head_dim == 0
            || self.num_key_heads == 0
            || self.num_value_heads == 0
        {
            return Err(
                "Gated DeltaNet dimensions and head counts must be non-zero".to_owned()
            );
        }
        if !self.num_value_heads.is_multiple_of(self.num_key_heads) {
            return Err(
                "Gated DeltaNet value heads must be divisible by key heads".to_owned()
            );
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err(
                "Gated DeltaNet normalization epsilon must be positive".to_owned()
            );
        }
        Ok(())
    }
}

/// Immutable parameter storage, projection and prefill requests selected by the
/// common decoder after package validation. GDN construction uses this to load
/// weights and resolve its native recurrence layout; prepared owners copy the
/// resulting policy while sharing weights and retaining independent live state.
/// Decode arithmetic remains independent of the prefill recurrence warp request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GdnPrecision {
    pub norm_dtype: DType,
    pub fp8_weights: bool,
    pub flashinfer_prefill: bool,
    pub dense_block_prefill: bool,
    pub fp8_prefill_kernel: crate::Fp8PrefillKernel,
    pub fp8_decode_kernel: crate::Fp8DecodeKernel,
    pub gdn_prefill_warps: crate::GdnPrefillWarps,
    pub bf16_convolution_products: bool,
    pub packed_prefill: bool,
    #[cfg(test)]
    pub narrow_prefill_fixture: bool,
}

impl Default for GdnPrecision {
    /// Preserves the existing unquantized model contracts and FP32 norm masters.
    fn default() -> Self {
        Self {
            norm_dtype: DType::F32,
            fp8_weights: false,
            flashinfer_prefill: false,
            dense_block_prefill: false,
            fp8_prefill_kernel: crate::Fp8PrefillKernel::Baseline,
            fp8_decode_kernel: crate::Fp8DecodeKernel::Baseline,
            gdn_prefill_warps: crate::GdnPrefillWarps::Auto,
            bf16_convolution_products: false,
            packed_prefill: false,
            #[cfg(test)]
            narrow_prefill_fixture: false,
        }
    }
}
