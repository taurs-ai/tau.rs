//! Stateless per-channel causal filtering for GDN prefill/fallback.
//!
//! The calculation depends only on explicit tensor and policy arguments. It
//! returns activated output and next raw history; the layer owns state publication.
//! All inputs are read-only, including during graph warm-up.

use super::cuda;
use candle::{DType, Result as CandleResult, Tensor};
use candle_nn::Activation;

/// Gives each projected Q/K/V feature local token context before GDN recurrence.
///
/// Input is [batch, channels, tokens], where channels pack the Q/K/V features.
/// Each channel has its own learned filter: it combines values along the token
/// axis without mixing channels. The filter is causal, so an output uses only
/// the current token and earlier tokens, never future tokens.
///
/// For the production four-tap filter, each output is conceptually:
/// SiLU(w0 * x[t-3] + w1 * x[t-2] + w2 * x[t-1] + w3 * x[t]).
/// BF16 SiLU keeps the weighted sum in FP32 through activation. The activated
/// BF16 Q/K/V values feed the recurrent update, which maintains longer-term
/// memory. The convolution's short history is separate from that memory.
///
/// `weight` has shape [channels, 1, K], with one filter per input channel.
/// `previous` supplies K raw values per channel, or `None` starts from zeros.
/// Returns (activated output, next raw history) without changing any arguments
/// or retaining state. The caller publishes history only after success.
#[cfg(test)]
pub(super) fn forward(
    xs: &Tensor,
    weight: &Tensor,
    previous: Option<&Tensor>,
    activation: Activation,
    optimize_kernel: bool,
) -> CandleResult<(Tensor, Tensor)> {
    forward_with_precision(
        xs,
        weight,
        previous,
        activation,
        optimize_kernel,
        false,
        false,
    )
}

/// Executes the explicit FP8 reference prefill contract when requested: round
/// BF16 products, accumulate FP32, then apply FP32 SiLU before BF16 output.
/// The caller supplies the cold BF16 producer preference for eligible full
/// chunks. Ordinary BF16 SiLU uses FP32 products and keeps the FP32 sum through
/// activation before storing BF16.
pub(super) fn forward_with_precision(
    xs: &Tensor,
    weight: &Tensor,
    previous: Option<&Tensor>,
    activation: Activation,
    optimize_kernel: bool,
    bf16_products: bool,
    legacy_bf16_producer: bool,
) -> CandleResult<(Tensor, Tensor)> {
    let (batch_size, input_channels, _) = xs.dims3()?;
    let (channels, channels_per_filter, kernel_size) = weight.dims3()?;
    // The weights define the channel count and window. Validate this depthwise
    // contract before choosing either path; no layer configuration is needed.
    if channels == 0
        || kernel_size == 0
        || channels_per_filter != 1
        || input_channels != channels
        || xs.dtype() != weight.dtype()
        || !xs.device().same_device(weight.device())
    {
        candle::bail!(
            "causal convolution requires matching input/weight dtype and device, \
             with input [B,C,T] and nonempty weights [C,1,K]"
        )
    }
    if previous.is_some_and(|history| {
        history.dims() != [batch_size, channels, kernel_size]
            || history.dtype() != xs.dtype()
            || !history.device().same_device(xs.device())
    }) {
        candle::bail!(
            "causal convolution history must have shape [B,C,K] and match \
             the input dtype and device"
        )
    }
    // Continue the previous chunk's raw projected values, or use zero padding
    // at the start of a request. Keep K slots to match the decode state format;
    // the first new output uses the last K-1 history values plus input token 0.
    let previous = match previous {
        Some(state) => state.clone(),
        None => {
            Tensor::zeros((batch_size, channels, kernel_size), xs.dtype(), xs.device())?
        }
    };
    // The native kernel computes every channel/token window in one launch.
    // It reads previous history and this chunk directly, avoiding a full
    // concatenation and separate convolution launches for individual channels.
    let silu = activation == Activation::Silu;
    let reference = bf16_products && silu;
    let supported = if reference {
        cuda::supports_reference_convolution(xs, &previous, weight)
    } else {
        cuda::supports_prefill_convolution(xs, &previous, weight)
    };
    let (output, next) = if optimize_kernel && supported {
        // The kernel stores activated values in the selected physical layout.
        // Token-major output lets preparation load adjacent features.
        let token_major = legacy_bf16_producer
            && !reference
            && silu
            && xs.dims() == [1, 8192, 256]
            && xs.stride()[1] == 1;
        let convolved = if reference {
            cuda::reference_convolution_cuda(xs, &previous, weight)?
        } else {
            cuda::prefill_convolution_cuda(xs, &previous, weight, silu, token_major)?
        };
        // Copy only the next raw window into independent compact storage.
        // History stays read-only during convolution, including graph warm-up.
        let next = next_native_history(xs, &previous)?;
        let output = if silu {
            convolved
        } else {
            convolved.apply(&activation)?
        };
        let output = if token_major {
            output.transpose(1, 2)?
        } else {
            output
        };
        (output, next)
    } else if reference || (silu && xs.dtype() == DType::BF16) {
        forward_silu(xs, weight, &previous, reference)?
    } else {
        forward_reference(xs, weight, &previous, activation)?
    };
    // Return raw projections as history. The caller decides when to publish it;
    // neither ordinary calls nor graph warm-up can mutate the incoming history.
    Ok((output, next))
}

/// Retains the newest raw token window independently of activated outputs.
/// Used after native filtering by the separate and fused prefill paths.
pub(super) fn next_native_history(
    xs: &Tensor,
    previous: &Tensor,
) -> CandleResult<Tensor> {
    let tokens = xs.dim(2)?;
    let width = previous.dim(2)?;
    if tokens >= width {
        xs.narrow(2, tokens - width, width)?.force_contiguous()
    } else {
        let suffix = previous.narrow(2, tokens, width - tokens)?;
        Tensor::cat(&[&suffix, xs], 2)?.contiguous()
    }
}

/// Original concatenation/grouped-convolution expression, retained as fallback.
fn forward_reference(
    xs: &Tensor,
    weight: &Tensor,
    previous: &Tensor,
    activation: Activation,
) -> CandleResult<(Tensor, Tensor)> {
    let sequence_length = xs.dim(2)?;
    let (channels, _, kernel_size) = weight.dims3()?;
    // Materialize the same history-plus-input sequence that the native kernel
    // reads virtually. Its trailing K raw values are the next chunk's history.
    let extended = Tensor::cat(&[previous, xs], 2)?;
    let extended_length = extended.dim(2)?;
    let next = extended.narrow(2, extended_length - kernel_size, kernel_size)?;
    // Setting groups=channels makes each learned filter operate independently.
    // K history values plus T inputs produce T+1 valid convolution outputs.
    let convolved = extended.conv1d(weight, 0, 1, 1, channels)?;
    // Output 0 uses only old history, so discard it. Outputs 1..=T correspond
    // exactly to this chunk's tokens; apply activation after convolution rounds.
    let output = convolved
        .narrow(2, 1, sequence_length)?
        .apply(&activation)?;
    Ok((output, next))
}

/// Portable SiLU prefill for both product policies. Four-tap ordinary BF16
/// uses the native pairwise FP32 sum. The FP8 reference accumulates rounded
/// products in tap order. Both store the activated value once at input dtype
/// and return the raw history from the original storage.
fn forward_silu(
    xs: &Tensor,
    weight: &Tensor,
    previous: &Tensor,
    reference_products: bool,
) -> CandleResult<(Tensor, Tensor)> {
    let tokens = xs.dim(2)?;
    let (_, _, kernel) = weight.dims3()?;
    let extended = Tensor::cat(&[previous, xs], 2)?;
    let (samples, gains) = if reference_products {
        (extended.clone(), weight.clone())
    } else {
        (extended.to_dtype(DType::F32)?, weight.to_dtype(DType::F32)?)
    };
    let product = |tap| {
        let values = samples.narrow(2, tap + 1, tokens)?;
        let gain = gains.narrow(2, tap, 1)?.squeeze(1)?.unsqueeze(0)?;
        values.broadcast_mul(&gain)?.to_dtype(DType::F32)
    };
    let sum = if !reference_products && kernel == 4 {
        ((product(0)? + product(1)?)? + (product(2)? + product(3)?)?)?
    } else {
        let mut sum = Tensor::zeros(xs.shape(), DType::F32, xs.device())?;
        for tap in 0..kernel {
            sum = (sum + product(tap)?)?;
        }
        sum
    };
    let output = sum.apply(&Activation::Silu)?.to_dtype(xs.dtype())?;
    let next = extended.narrow(2, extended.dim(2)? - kernel, kernel)?;
    Ok((output, next))
}
