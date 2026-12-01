//! Stateful single-token GDN decode: parameter validation, retained workspace,
//! state import/export and native convolution/recurrence/normalization launches.
//! Keeping the runner and its launch together makes pointer ownership explicit.
//!
//! Projected inputs, convolution weights/history, `dt_bias`, convolved Q/K/V and
//! output use BF16. `negative_a = -exp(A_log)` and recurrent state use FP32.
//! Norm gains retain their explicit BF16 or FP32 storage policy. Recurrence and
//! gated normalization compute in FP32, retaining
//! BF16 rounding before normalization and at output.
//!
//! Candle performs the packed input projections and output projection outside
//! this runner. Its binary custom operator launches the native core on Candle's
//! active stream. Production 128x128 heads use tiled recurrence and a separate
//! normalization pass; other head sizes keep the original fused kernel.

use super::cuda_driver_error;
#[cfg(test)]
use candle::Shape;
use candle::cuda_backend::cudarc::driver::CudaSlice;
#[cfg(test)]
use candle::cuda_backend::cudarc::driver::DevicePtr;
use candle::op::BackpropOp;
use candle::{CudaStorage, DType, Result as CandleResult, Storage, Tensor};
use half::bf16;
use std::sync::{Arc, Mutex};

mod launch;
mod state;

const MAX_HEAD_DIMENSION: usize = 256;

#[cfg(test)]
mod recurrence_tests;

/// Static dimensions accepted by one native Gated DeltaNet runner.
#[derive(Debug, Clone, Copy)]
struct GatedDeltaNetDimensions {
    hidden_size: usize,
    conv_kernel_size: usize,
    key_head_dim: usize,
    value_head_dim: usize,
    num_key_heads: usize,
    num_value_heads: usize,
    value_width: usize,
    conv_width: usize,
    qkvz_width: usize,
}

/// BF16 convolution buffers and FP32 recurrent state retained across decode calls.
#[derive(Debug)]
struct GatedDeltaNetWorkspace {
    conv_state: CudaSlice<bf16>,
    recurrent_state: CudaSlice<f32>,
    convolved_qkv: CudaSlice<bf16>,
    // Every tiled recurrence block writes disjoint columns here. Retaining this
    // buffer makes the following full-head norm safe across graph replays.
    recurrence_output: Option<CudaSlice<bf16>>,
}

/// Cloneable layer-owned state and immutable parameters for native decode.
#[derive(Debug, Clone)]
pub(in crate::components) struct GatedDeltaNetRunner {
    conv_weight: Tensor,
    dt_bias: Tensor,
    negative_a: Tensor,
    norm_weight: Tensor,
    dimensions: GatedDeltaNetDimensions,
    epsilon: f32,
    reference_reduction: bool,
    reference_convolution_products: bool,
    workspace: Arc<Mutex<GatedDeltaNetWorkspace>>,
}

impl GatedDeltaNetRunner {
    /// Selects the MoE compatibility reduction without changing dense defaults.
    pub(in crate::components) fn set_reference_reduction(&mut self, enabled: bool) {
        self.reference_reduction = enabled;
    }

    /// Matches the selected FP8 reference's BF16 product storage in decode
    /// convolution. Other policies keep the existing FP32-product arithmetic.
    pub(in crate::components) fn set_reference_convolution_products(
        &mut self,
        enabled: bool,
    ) {
        self.reference_convolution_products = enabled;
    }

    /// Constructs a runner when parameters satisfy the BF16 CUDA decode contract.
    ///
    /// Requires BF16 convolution/bias, FP32 negative decay and BF16/F32 gains.
    /// Checks fixed dimensions, packed parameter layouts, devices and integer
    /// limits before allocating the reusable state. Unsupported parameters return
    /// `Ok(None)` so the model can use Candle; allocation failures remain errors.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::components) fn new(
        hidden_size: usize,
        conv_kernel_size: usize,
        key_head_dim: usize,
        value_head_dim: usize,
        num_key_heads: usize,
        num_value_heads: usize,
        epsilon: f64,
        conv_weight: Tensor,
        dt_bias: Tensor,
        negative_a: Tensor,
        norm_weight: Tensor,
    ) -> CandleResult<Option<Self>> {
        let Some(key_width) = num_key_heads.checked_mul(key_head_dim) else {
            return Ok(None);
        };
        let Some(value_width) = num_value_heads.checked_mul(value_head_dim) else {
            return Ok(None);
        };
        let Some(conv_width) = key_width
            .checked_mul(2)
            .and_then(|width| width.checked_add(value_width))
        else {
            return Ok(None);
        };
        let Some(qkvz_width) = conv_width.checked_add(value_width) else {
            return Ok(None);
        };
        let same_device = conv_weight.device().same_device(dt_bias.device())
            && conv_weight.device().same_device(negative_a.device())
            && conv_weight.device().same_device(norm_weight.device());
        let supported = hidden_size > 0
            && conv_kernel_size > 0
            && key_head_dim > 0
            && value_head_dim > 0
            && key_head_dim <= MAX_HEAD_DIMENSION
            && value_head_dim <= MAX_HEAD_DIMENSION
            && num_key_heads > 0
            && num_value_heads > 0
            && num_value_heads.is_multiple_of(num_key_heads)
            && epsilon.is_finite()
            && epsilon > 0.0
            && epsilon <= f32::MAX as f64
            && conv_weight.device().is_cuda()
            && same_device
            && conv_weight.dtype() == DType::BF16
            && dt_bias.dtype() == DType::BF16
            && negative_a.dtype() == DType::F32
            && matches!(norm_weight.dtype(), DType::F32 | DType::BF16)
            && conv_weight.is_contiguous()
            && dt_bias.is_contiguous()
            && negative_a.is_contiguous()
            && norm_weight.is_contiguous()
            && conv_weight.dims() == [conv_width, 1, conv_kernel_size]
            && dt_bias.dims() == [num_value_heads]
            && negative_a.dims() == [num_value_heads]
            && norm_weight.dims() == [value_head_dim]
            && [
                hidden_size,
                conv_kernel_size,
                key_head_dim,
                value_head_dim,
                num_key_heads,
                num_value_heads,
                key_width,
                value_width,
                conv_width,
                qkvz_width,
            ]
            .into_iter()
            .all(|dimension| i32::try_from(dimension).is_ok());
        if !supported {
            return Ok(None);
        }

        let dimensions = GatedDeltaNetDimensions {
            hidden_size,
            conv_kernel_size,
            key_head_dim,
            value_head_dim,
            num_key_heads,
            num_value_heads,
            value_width,
            conv_width,
            qkvz_width,
        };
        let workspace = Self::allocate_workspace(&conv_weight, dimensions)?;
        Ok(Some(Self {
            conv_weight,
            dt_bias,
            negative_a,
            norm_weight,
            dimensions,
            epsilon: epsilon as f32,
            reference_reduction: false,
            reference_convolution_products: false,
            workspace: Arc::new(Mutex::new(workspace)),
        }))
    }

    /// Checks whether a hidden-state tensor selects the native decode contract.
    ///
    /// Decode accepts one contiguous BF16 token from one sequence, with the
    /// configured hidden width on the runner's CUDA device. Fixed weights were
    /// already checked by `new`; this checks the input that changes on each call.
    pub(in crate::components) fn supports_input(&self, xs: &Tensor) -> bool {
        xs.device().same_device(self.conv_weight.device())
            && xs.dtype() == DType::BF16
            && xs.is_contiguous()
            && xs.dims() == [1, 1, self.dimensions.hidden_size]
    }

    /// Locks reusable state and turns poisoning into a Candle error.
    /// Runner clones share this workspace. The mutex protects host-side access
    /// while copies or kernels are enqueued; it does not wait for GPU completion.
    /// The caller must still serialize execution and graph replay on the stream.
    fn lock_workspace(
        &self,
    ) -> CandleResult<std::sync::MutexGuard<'_, GatedDeltaNetWorkspace>> {
        self.workspace.lock().map_err(|_| {
            candle::Error::Msg("Gated DeltaNet workspace lock is poisoned".to_owned())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::Device;

    /// Rejects CPU parameters before allocating native state.
    #[test]
    fn unsupported_cpu_parameters_do_not_create_runner() {
        let device = Device::Cpu;
        let runner = GatedDeltaNetRunner::new(
            16,
            4,
            8,
            8,
            1,
            2,
            1e-6,
            Tensor::zeros((32, 1, 4), DType::BF16, &device).unwrap(),
            Tensor::zeros(2, DType::BF16, &device).unwrap(),
            Tensor::zeros(2, DType::F32, &device).unwrap(),
            Tensor::zeros(8, DType::BF16, &device).unwrap(),
        )
        .unwrap();

        assert!(runner.is_none());
    }

    /// Ensures native gain reads select their actual BF16/F32 storage type and
    /// reject other formats before pointer dispatch.
    #[test]
    fn accepts_bf16_or_fp32_gains_and_rejects_other_storage() {
        let device = Device::new_cuda(0).expect("Gated DeltaNet test requires CUDA");
        for dtype in [DType::BF16, DType::F16, DType::F32] {
            let runner = GatedDeltaNetRunner::new(
                16,
                4,
                8,
                8,
                1,
                2,
                1e-6,
                Tensor::zeros((32, 1, 4), DType::BF16, &device).unwrap(),
                Tensor::zeros(2, DType::BF16, &device).unwrap(),
                Tensor::zeros(2, DType::F32, &device).unwrap(),
                Tensor::ones(8, dtype, &device).unwrap(),
            )
            .unwrap();
            assert_eq!(runner.is_some(), matches!(dtype, DType::F32 | DType::BF16));
        }
    }
}
