//! GDN prefill backend and geometry choices resolved before recording.

use super::super::{GatedDeltaNet, GatedDeltaNetConfig, GdnPrecision};
use candle::{DType, Device, Result};
use candle_nn::Activation;

#[cfg(test)]
mod tests;

/// Cold choices for prefill on one model/device geometry. Construction retains
/// these choices for eager calls and graph capture. The record owns no tensors
/// and leaves decode dispatch and state with their existing owner.
pub(in crate::components::gated_delta_net) struct GdnPrefillPolicy {
    pub(in crate::components::gated_delta_net) warps: crate::GdnPrefillWarps,
    pub(in crate::components::gated_delta_net) block: bool,
    pub(in crate::components::gated_delta_net) legacy_bf16_producer: bool,
    pub(in crate::components::gated_delta_net) flashinfer_prefill:
        Option<&'static tau_cuda_kernels::FlashInferGdn>,
}

impl GatedDeltaNet {
    /// Supplies the bound model-wide FlashInfer launcher for request preflight.
    pub(crate) fn flashinfer_prefill_backend(
        &self,
    ) -> Option<&'static tau_cuda_kernels::FlashInferGdn> {
        self.flashinfer_prefill
    }

    /// Selects the configured backend or fails before preparing unsupported spans.
    pub(crate) fn flashinfer_prefill_for_span(
        &self,
        tokens: usize,
    ) -> Result<Option<&'static tau_cuda_kernels::FlashInferGdn>> {
        match self.flashinfer_prefill {
            Some(backend) => backend
                .for_span(tokens)
                .map(Some)
                .map_err(candle::Error::wrap),
            None => Ok(None),
        }
    }

    /// Enables prefill launch evidence and reports the resolved producer policy.
    /// Called during model setup. Replay never calls this observer.
    pub(crate) fn set_prefill_tracing(&mut self, enabled: bool) {
        self.trace_prefill = enabled;
        if !enabled {
            return;
        }
        #[cfg(test)]
        crate::test_support::record_gdn_configuration_observation();
        if let Some(backend) = self.flashinfer_prefill {
            eprintln!(
                "tau-models GDN prefill configuration: effective=flashinfer-sm{}; value_heads={}; variable_length=true; contract=bf16",
                backend.architecture(),
                backend.value_heads(),
            );
            return;
        }
        if self.register_b64_prefill {
            eprintln!(
                "tau-models GDN prefill configuration: requested={}; effective=register-b64; value_tile=16; contract=bf16",
                self.precision.gdn_prefill_warps,
            );
            return;
        }
        eprintln!(
            "tau-models GDN prefill configuration: requested={}; effective={}; block256={}; value_tile=32; lanes_per_column={}; contract={}",
            self.precision.gdn_prefill_warps,
            self.prefill_warps,
            self.block_prefill,
            self.prefill_warps as i32,
            if self.precision.fp8_weights {
                "fp8"
            } else if self.conv_weight.dtype() == DType::F32 {
                "f32"
            } else {
                "bf16"
            }
        );
    }

    /// Applies graph-policy eligibility to the width fixed at construction.
    /// The decoder invalidates a captured prefill layer when this changes its
    /// recurrence. The layer-only path retains its qualified ordered behavior.
    pub(crate) fn set_register_b64_prefill_allowed(&mut self, allowed: bool) -> bool {
        let enabled = allowed
            && register_b64_profile(
                self.legacy_bf16_producer,
                self.hidden_size,
                self.precision.gdn_prefill_warps,
            );
        std::mem::replace(&mut self.register_b64_prefill, enabled) != enabled
    }

    /// Restricts block execution to real full chunks with the trained normalized
    /// Q/K precision; explicit native layouts and short tails use the serial path.
    pub(in crate::components::gated_delta_net) fn uses_block_prefill(
        &self,
        tokens: usize,
    ) -> bool {
        self.block_prefill
            && self.reference_precision
            && self.round_prefill_normalized_qk()
            && tokens == 256
    }

    /// Resolves prefill policy before weights and scratch are allocated. The
    /// automatic native mode requires a registered profile. Exact warp counts
    /// and configured bundles bind to their own geometry and resources.
    pub(in crate::components::gated_delta_net) fn resolve_prefill_policy(
        device: &Device,
        activation_dtype: DType,
        cfg: &GatedDeltaNetConfig,
        optimize: bool,
        precision: GdnPrecision,
    ) -> Result<GdnPrefillPolicy> {
        use crate::GdnPrefillWarps;
        let requested = precision.gdn_prefill_warps;
        let flashinfer_requested = device.is_cuda() && precision.flashinfer_prefill;
        let supported = device.is_cuda()
            && activation_dtype == DType::BF16
            && optimize
            && cfg.key_head_dim == 128
            && cfg.value_head_dim == 128;
        if flashinfer_requested && (!supported || precision.fp8_weights) {
            candle::bail!(
                "configured FlashInfer GDN requires unquantized CUDA BF16 D128 prefill"
            );
        }
        if !supported {
            let required =
                optimize && device.is_cuda() && activation_dtype == DType::BF16;
            #[cfg(test)]
            let required = required && !precision.narrow_prefill_fixture;
            if required {
                candle::bail!(
                    "optimized CUDA BF16 GDN requires D128 heads; select --optimize-kernel false for the reference path"
                );
            }
            if requested != GdnPrefillWarps::Auto {
                candle::bail!(
                    "explicit GDN prefill warps require optimized CUDA BF16/FP8 D128 heads"
                )
            }
            return Ok(GdnPrefillPolicy {
                warps: GdnPrefillWarps::One,
                block: false,
                legacy_bf16_producer: false,
                flashinfer_prefill: None,
            });
        }
        use candle::cuda_backend::cudarc::driver::sys::CUdevice_attribute::{
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR as MAJOR,
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR as MINOR,
            CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK as THREADS,
            CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT as SMS,
        };
        let stream = device.as_cuda_device()?.cuda_stream();
        let context = stream.context();
        let capability = (
            context.attribute(MAJOR).map_err(candle::Error::wrap)?,
            context.attribute(MINOR).map_err(candle::Error::wrap)?,
        );
        let sms = context.attribute(SMS).map_err(candle::Error::wrap)? as usize;
        let effective = if flashinfer_requested && requested == GdnPrefillWarps::Auto {
            // The Warp option applies only to Tau's native prefill launcher.
            GdnPrefillWarps::One
        } else {
            recurrence_warp_profile(
                requested,
                precision.fp8_weights,
                capability,
                sms,
                cfg.hidden_size,
                (cfg.num_key_heads, cfg.num_value_heads),
            )
        };
        if effective == GdnPrefillWarps::Auto {
            candle::bail!(
                "no automatic GDN prefill profile for SM{}.{} ({sms} SMs), hidden {}, heads {}/{}; specify --gdn-prefill-warps 1 or 2, or configure FlashInfer",
                capability.0,
                capability.1,
                cfg.hidden_size,
                cfg.num_key_heads,
                cfg.num_value_heads
            );
        }
        let max_threads = context.attribute(THREADS).map_err(candle::Error::wrap)?;
        if effective as i32 * 32 > max_threads {
            candle::bail!("GDN prefill warp request exceeds native device resources")
        }
        let block = !flashinfer_requested
            && precision.dense_block_prefill
            && requested == GdnPrefillWarps::Auto
            && block_profile(
                capability,
                sms,
                cfg.hidden_size,
                (cfg.num_key_heads, cfg.num_value_heads),
            );
        // The loader matches the device to the bundle before the graph owns
        // any state. Model policy checks the operands shared by the images.
        let flashinfer_prefill = flashinfer_requested
            .then(|| Self::load_flashinfer_prefill(device, cfg))
            .transpose()?;
        Ok(GdnPrefillPolicy {
            warps: effective,
            block,
            legacy_bf16_producer: legacy_bf16_producer_profile(
                capability, sms, cfg, precision, effective,
            ),
            flashinfer_prefill,
        })
    }

    /// Validates a model's GDN operands against the device-specific bundle.
    /// Model preflight calls this before opening weights and the layer retains
    /// the same loaded symbol when binding a prepared graph.
    pub(crate) fn load_flashinfer_prefill(
        device: &candle::Device,
        cfg: &GatedDeltaNetConfig,
    ) -> Result<&'static tau_cuda_kernels::FlashInferGdn> {
        if cfg.num_key_heads != 16
            || cfg.key_head_dim != 128
            || cfg.value_head_dim != 128
            || cfg.conv_kernel_size != 4
            || cfg.conv_activation != Activation::Silu
        {
            candle::bail!(
                "FlashInfer GDN requires 16 Q/K heads, D128 and four-tap SiLU convolution"
            );
        }
        use candle::cuda_backend::cudarc::driver::sys::CUdevice_attribute::{
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR as MAJOR,
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR as MINOR,
            CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT as SMS,
        };
        let stream = device.as_cuda_device()?.cuda_stream();
        let context = stream.context();
        let major = context.attribute(MAJOR).map_err(candle::Error::wrap)?;
        let minor = context.attribute(MINOR).map_err(candle::Error::wrap)?;
        let sms = context.attribute(SMS).map_err(candle::Error::wrap)?;
        tau_cuda_kernels::FlashInferGdn::configured_for(
            major * 10 + minor,
            cfg.num_value_heads,
            sms as usize,
        )
        .map_err(candle::Error::wrap)
    }

    /// Resolves the measured preparation policy while weights are constructed.
    /// Untuned devices/head geometries retain the separate exact stages. The
    /// stored decision is copied into prepared owners rather than queried again
    /// during chunk execution, graph capture or replay.
    pub(in crate::components::gated_delta_net) fn qualified_projected_prefill(
        device: &Device,
        heads: (usize, usize),
    ) -> Result<bool> {
        if !device.is_cuda() || heads != (16, 32) {
            return Ok(false);
        }
        use candle::cuda_backend::cudarc::driver::sys::CUdevice_attribute::{
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR as MAJOR,
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR as MINOR,
        };
        let stream = device.as_cuda_device()?.cuda_stream();
        let context = stream.context();
        let capability = (
            context.attribute(MAJOR).map_err(candle::Error::wrap)?,
            context.attribute(MINOR).map_err(candle::Error::wrap)?,
        );
        Ok(projected_prefill_profile(capability, heads))
    }
}

/// Only the locally measured geometry selects fusion automatically. Native
/// operator tests cover other valid shapes without promoting their defaults.
fn projected_prefill_profile(capability: (i32, i32), heads: (usize, usize)) -> bool {
    capability == (12, 0) && heads == (16, 32)
}

// Select compensated recurrence for full dense FP8 chunks on qualified profiles.
const ENABLE_BLOCK_PREFILL: bool = true;
/// Internal build-time hardware profiles (SM major/minor, SM count, hidden size).
/// Qualify a new row with whole-prefill and numerical checks on that GPU.
const BLOCK_PREFILL_PROFILES: &[((i32, i32), usize, usize)] = &[((12, 0), 36, 2560)];
fn block_profile(
    capability: (i32, i32),
    sms: usize,
    hidden: usize,
    heads: (usize, usize),
) -> bool {
    ENABLE_BLOCK_PREFILL
        && heads == (16, 32)
        && BLOCK_PREFILL_PROFILES.contains(&(capability, sms, hidden))
}

/// One independently measured automatic preference for a preparation/weight
/// contract and device geometry. The cold GDN constructor queries this static
/// registry once, retaining only its effective warp count in execution owners.
/// Entries own no live tensors or mutable state. Both contracts execute the same
/// FP32 recurrence; this qualifier preserves independent BF16/FP8 acceptance.
struct QualifiedWarpDefault {
    fp8_weights: bool,
    capability: (i32, i32),
    multiprocessors: usize,
    hidden: &'static [usize],
    heads: (usize, usize),
    warps: crate::GdnPrefillWarps,
}

const QUALIFIED_WARP_DEFAULTS: [QualifiedWarpDefault; 2] = [
    QualifiedWarpDefault {
        // BF16 native, complete-state, ABBA serving and launch-profile acceptance.
        fp8_weights: false,
        capability: (12, 0),
        multiprocessors: 36,
        hidden: &[2048, 2560],
        heads: (16, 32),
        warps: crate::GdnPrefillWarps::Two,
    },
    QualifiedWarpDefault {
        // Preserve the independently qualified native-FP8 preference.
        fp8_weights: true,
        capability: (12, 0),
        multiprocessors: 36,
        hidden: &[2048, 2560],
        heads: (16, 32),
        warps: crate::GdnPrefillWarps::Two,
    },
];

/// Resolves one request without changing exact overrides or consulting runtime
/// state. Returning Auto identifies a missing automatic profile.
fn recurrence_warp_profile(
    requested: crate::GdnPrefillWarps,
    fp8_weights: bool,
    capability: (i32, i32),
    multiprocessors: usize,
    hidden: usize,
    heads: (usize, usize),
) -> crate::GdnPrefillWarps {
    use crate::GdnPrefillWarps;
    if requested != GdnPrefillWarps::Auto {
        return requested;
    }
    QUALIFIED_WARP_DEFAULTS
        .iter()
        .find(|p| {
            p.fp8_weights == fp8_weights
                && p.capability == capability
                && p.multiprocessors == multiprocessors
                && p.hidden.contains(&hidden)
                && p.heads == heads
        })
        .map_or(GdnPrefillWarps::Auto, |p| p.warps)
}

/// Selects the ordinary BF16 producer on the measured local geometry. The
/// launch path still checks each chunk's shape and storage before using it.
fn legacy_bf16_producer_profile(
    capability: (i32, i32),
    sms: usize,
    cfg: &GatedDeltaNetConfig,
    precision: GdnPrecision,
    warps: crate::GdnPrefillWarps,
) -> bool {
    capability == (12, 0)
        && sms == 36
        && matches!(cfg.hidden_size, 2048 | 2560)
        && (cfg.num_key_heads, cfg.num_value_heads) == (16, 32)
        && (cfg.key_head_dim, cfg.value_head_dim) == (128, 128)
        && cfg.conv_kernel_size == 4
        && cfg.conv_activation == Activation::Silu
        && !precision.fp8_weights
        && !precision.bf16_convolution_products
        && warps == crate::GdnPrefillWarps::Two
}

// The ordinary BF16 producer has already checked the local SM120 device,
// SM count, D128 grouping and convolution contract. Add geometries to this
// list after the linked B64 model and complete-prefill gates pass.
const QUALIFIED_REGISTER_B64_HIDDEN: &[usize] = &[2560];

/// Resolves fixed B64 only for qualified BF16 geometries under automatic
/// recurrence selection. Explicit warp choices select the ordered recurrence.
pub(in crate::components::gated_delta_net) fn register_b64_profile(
    legacy_bf16_producer: bool,
    hidden: usize,
    requested: crate::GdnPrefillWarps,
) -> bool {
    legacy_bf16_producer
        && requested == crate::GdnPrefillWarps::Auto
        && QUALIFIED_REGISTER_B64_HIDDEN.contains(&hidden)
}
