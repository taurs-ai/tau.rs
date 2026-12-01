//! Linear layers shared by dense, attention, GDN and expert computations.
//!
//! A layer computes output = input * weight^T, plus an optional bias. Its weight
//! matrix has shape [output_features, input_features]. Constructors assemble the
//! layer from weight tensors; forward methods later receive token activations
//! and perform the calculation during prefill or decode.
//!
//! Ordinary layers use floating-point weights directly. FP8 layers retain E4M3
//! weights with FP32 block scales and quantize BF16 activations during execution.
//! Both use the same interface. Bias-free CUDA/BF16 layers and native block-FP8
//! layers can register fixed output/scratch slots with a prepared decode program;
//! the model executes that program directly or captures it for graph replay.

pub(super) mod cuda;

use candle::{DType, Module, Result, Tensor};
use candle_nn::VarBuilder;
pub(in crate::components) use cuda::fp8::{ScaleAccumulation, prepare_prefill_gdn};
pub(in crate::components) use cuda::linear_bf16_fp32;
use tau_cuda_kernels::Fp8TmaOutputRole;

/// Weight tensors and numerical policy for one linear transformation.
#[derive(Debug, Clone)]
pub(crate) enum Linear {
    /// An ordinary floating-point linear layer, with optional bias.
    Plain(candle_nn::Linear),
    /// Native FP8 weights and their dequantization scales, used with BF16 input.
    BlockFp8 {
        weight: Tensor,
        scales: Tensor,
        accumulation: ScaleAccumulation,
        prefill: cuda::fp8::PrefillPlan,
        decode: cuda::fp8::DecodePlan,
    },
}

impl Linear {
    /// Constructs an ordinary linear layer from existing weights and optional bias.
    /// Family constructors and packing helpers supply an [output, input] weight
    /// matrix and, when present, an [output] bias vector. This wraps those tensors;
    /// the matrix multiplication happens later in forward. Use from_parts when
    /// the weight tensor is FP8 and requires companion dequantization scales.
    pub(crate) fn new(weight: Tensor, bias: Option<Tensor>) -> Self {
        Self::Plain(candle_nn::Linear::new(weight, bias))
    }

    /// Constructs a linear layer from already allocated weight/scale/bias tensors.
    /// Expert-bank views and packed gate/up layers use this to keep native storage.
    /// For FP8, checks matrix dimensions, CUDA placement and the FP32 scale grid:
    /// each 128-by-128 weight block has one dequantization multiplier. FP8 bias is
    /// unsupported. Other weights use the ordinary layer without block scales.
    /// Payload finiteness is checked when the checkpoint opens; this constructor
    /// checks how the supplied tensors fit together and keeps FP8 weights encoded.
    pub(crate) fn from_parts(
        weight: Tensor,
        scales: Option<Tensor>,
        bias: Option<Tensor>,
    ) -> Result<Self> {
        match (weight.dtype(), scales) {
            (DType::F8E4M3, Some(scales)) => {
                let (n, k) = weight.dims2()?;
                if n == 0
                    || k == 0
                    || !k.is_multiple_of(128)
                    || scales.dtype() != DType::F32
                    || scales.dims() != [n.div_ceil(128), k / 128]
                    || !weight.device().is_cuda()
                    || !weight.device().same_device(scales.device())
                    || bias.is_some()
                {
                    candle::bail!("unsupported native block FP8 projection")
                }
                let decode = cuda::fp8::DecodePlan::new(
                    &weight,
                    crate::Fp8DecodeKernel::default(),
                )?;
                let prefill = cuda::fp8::PrefillPlan::new(
                    &weight,
                    crate::Fp8PrefillKernel::default(),
                )?;
                Ok(Self::BlockFp8 {
                    weight,
                    scales,
                    accumulation: ScaleAccumulation::Separate,
                    prefill,
                    decode,
                })
            }
            (DType::F8E4M3, None) => {
                candle::bail!("FP8 weight is missing block scales")
            }
            (_, Some(_)) => candle::bail!("block scales require E4M3 weight storage"),
            (_, None) => Ok(Self::new(weight, bias)),
        }
    }

    /// Loads one linear projection and returns a Linear layer, not a raw tensor.
    /// Each call reads one main weight matrix, plus an optional bias vector and
    /// FP8 block scales when applicable. MLP, attention and GDN builders call it
    /// separately for each projection; for example, MLP gate, up and down use
    /// three calls before any later gate/up packing.
    ///
    /// This shared loading path handles FP32, BF16 and eligible FP8 weights.
    /// The reader is already scoped to this layer's checkpoint names and carries
    /// the destination device and ordinary dtype. `input`/`output` specify the
    /// feature counts, giving a weight matrix of shape [output, input].
    ///
    /// Loading selects the weight representation, reads any scales and bias,
    /// then validates and constructs the matching Linear variant. It retains
    /// native FP8 bytes; it does not quantize ordinary weights. Matrix arithmetic
    /// happens later in forward, when prefill or decode supplies activations.
    pub(crate) fn load(
        input: usize,
        output: usize,
        bias: bool,
        fp8_weights: bool,
        prefill_kernel: crate::Fp8PrefillKernel,
        decode_kernel: crate::Fp8DecodeKernel,
        vb: VarBuilder,
    ) -> Result<Self> {
        // FP8 models also contain deliberately unquantized projections. Only
        // eligible weights with a scale companion use native FP8 storage. The
        // family contract checks mandatory companions before model construction.
        let quantized = fp8_weights && vb.contains_tensor("weight_scale_inv");
        // Ordinary FP32/BF16 layers inherit the reader's dtype. Quantized layers
        // explicitly request E4M3 so loading preserves their encoded weights.
        let weight = if quantized {
            vb.to_dtype(DType::F8E4M3).get((output, input), "weight")?
        } else {
            vb.get((output, input), "weight")?
        };
        // Each 128x128 weight block has one FP32 dequantization multiplier.
        // Despite its checkpoint name, weight_scale_inv stores that multiplier;
        // the kernel applies it directly, without another reciprocal operation.
        let scales = if quantized {
            Some(vb.to_dtype(DType::F32).get(
                (output.div_ceil(128), input.div_ceil(128)),
                "weight_scale_inv",
            )?)
        } else {
            None
        };
        // Bias has one value per output feature and uses the ordinary dtype.
        // Unsupported weight/scale/bias combinations are rejected below.
        let bias = if bias {
            Some(vb.get(output, "bias")?)
        } else {
            None
        };
        // Validate the assembled tensors and choose Plain or BlockFp8. Retain
        // the construction-time kernel policy only for the FP8 variant; ordinary
        // layers ignore it and keep their existing execution path.
        Self::from_parts(weight, scales, bias)?
            .with_fp8_prefill_kernel(prefill_kernel)?
            .with_fp8_decode_kernel(decode_kernel)
    }

    /// Resolves M=1 dispatch once for these fixed weights. Packing/splitting
    /// preserves the request while recalculating geometry-dependent selection.
    pub(crate) fn with_fp8_decode_kernel(
        mut self,
        kernel: crate::Fp8DecodeKernel,
    ) -> Result<Self> {
        if let Self::BlockFp8 { weight, decode, .. } = &mut self {
            *decode = cuda::fp8::DecodePlan::new(weight, kernel)?;
        }
        Ok(self)
    }

    /// Packing compares requested policies; effective tiles may differ by N/K.
    fn fp8_decode_kernel(&self) -> crate::Fp8DecodeKernel {
        match self {
            Self::BlockFp8 { decode, .. } => decode.requested,
            Self::Plain(_) => crate::Fp8DecodeKernel::Baseline,
        }
    }

    /// Keeps the model's prefill selection with native weights, including views
    /// and packed layers. Sensitive ordinary projections ignore this FP8 policy.
    pub(crate) fn with_fp8_prefill_kernel(
        mut self,
        kernel: crate::Fp8PrefillKernel,
    ) -> Result<Self> {
        if let Self::BlockFp8 {
            weight, prefill, ..
        } = &mut self
        {
            *prefill = cuda::fp8::PrefillPlan::new(weight, kernel)?;
        }
        Ok(self)
    }

    /// Lets packing reject incompatible execution policies before concatenation.
    fn fp8_prefill_kernel(&self) -> crate::Fp8PrefillKernel {
        match self {
            Self::BlockFp8 { prefill, .. } => prefill.requested,
            Self::Plain(_) => crate::Fp8PrefillKernel::Baseline,
        }
    }

    /// Borrows the stored weight matrix for packing, byte counts and kernel checks.
    /// An FP8 matrix contains quantized values before block scales are applied;
    /// callers must check its dtype before handing it to an ordinary matrix op.
    pub(crate) fn weight(&self) -> &Tensor {
        match self {
            Self::Plain(layer) => layer.weight(),
            Self::BlockFp8 { weight, .. } => weight,
        }
    }

    /// Borrows the existing bias vector for packing and prepared-operation checks.
    /// FP8 layers return None because their current matrix kernel has no bias.
    pub(crate) fn bias(&self) -> Option<&Tensor> {
        match self {
            Self::Plain(layer) => layer.bias(),
            Self::BlockFp8 { .. } => None,
        }
    }

    /// Tells constructors and execution planners whether weights need FP8 scales.
    /// This describes stored weights; FP8 layers still consume BF16 activations.
    pub(crate) fn is_fp8(&self) -> bool {
        matches!(self, Self::BlockFp8 { .. })
    }

    /// Sets how the FP8 matrix multiply combines activation and weight scales.
    /// Expert construction selects this once to preserve its FP32 rounding order;
    /// weight/scale tensors remain unchanged. Ordinary layers have no such scales,
    /// so this call leaves their behavior unchanged.
    pub(crate) fn set_accumulation(&mut self, mode: ScaleAccumulation) {
        if let Self::BlockFp8 { accumulation, .. } = self {
            *accumulation = mode;
        }
    }

    /// Returns the scale-order policy to preserve it when weights are joined or
    /// split. Plain layers use the common default for compatibility comparisons;
    /// they do not perform FP8 scale arithmetic.
    fn accumulation(&self) -> ScaleAccumulation {
        match self {
            Self::BlockFp8 { accumulation, .. } => *accumulation,
            Self::Plain(_) => ScaleAccumulation::Separate,
        }
    }

    /// Constructs one layer by stacking two weight matrices along the output axis.
    /// Applying it to a shared input produces the two outputs concatenated on the
    /// feature axis. MLP gate/up and GDN input packing use this at construction.
    /// New tensors hold the joined rows in their original dtype. Both layers must
    /// be bias-free with matching precision/scale order; an FP8 join must land on
    /// a 128-row block boundary so each row keeps the correct scale multiplier.
    pub(crate) fn concatenate(first: &Self, second: &Self) -> Result<Self> {
        if first.bias().is_some()
            || second.bias().is_some()
            || first.is_fp8() != second.is_fp8()
            || first.accumulation() != second.accumulation()
            || first.fp8_prefill_kernel() != second.fp8_prefill_kernel()
            || first.fp8_decode_kernel() != second.fp8_decode_kernel()
        {
            candle::bail!("incompatible packed projection precision/bias")
        }
        let weight = Tensor::cat(&[first.weight(), second.weight()], 0)?;
        let scales = match (first, second) {
            (Self::BlockFp8 { scales: a, .. }, Self::BlockFp8 { scales: b, .. }) => {
                if !first.weight().dim(0)?.is_multiple_of(128) {
                    candle::bail!("FP8 packing requires complete output blocks")
                }
                Some(Tensor::cat(&[a, b], 0)?)
            }
            _ => None,
        };
        let mut projection = Self::from_parts(weight, scales, None)?;
        projection.set_accumulation(first.accumulation());
        projection = projection.with_fp8_prefill_kernel(first.fp8_prefill_kernel())?;
        projection = projection.with_fp8_decode_kernel(first.fp8_decode_kernel())?;
        Ok(projection)
    }

    /// Constructs two layers from views split at first_rows on the output axis.
    /// Weights, scales and any bias share the original backing storage. GDN uses
    /// these views to retain logical QKV/Z and B/A layers alongside packed inputs.
    /// FP8 splits must respect 128-row block boundaries to preserve scale lookup.
    pub(crate) fn split_output(&self, first_rows: usize) -> Result<(Self, Self)> {
        let rows = self.weight().dim(0)?;
        if first_rows == 0
            || first_rows >= rows
            || (self.is_fp8() && !first_rows.is_multiple_of(128))
        {
            candle::bail!("packed projection split must preserve complete blocks")
        }
        let part = |start: usize, count: usize| -> Result<Self> {
            let weight = self.weight().narrow(0, start, count)?;
            let bias = self.bias().map(|b| b.narrow(0, start, count)).transpose()?;
            let scales = match self {
                Self::BlockFp8 { scales, .. } => {
                    Some(scales.narrow(0, start / 128, count.div_ceil(128))?)
                }
                Self::Plain(_) => None,
            };
            let mut projection = Self::from_parts(weight, scales, bias)?;
            projection.set_accumulation(self.accumulation());
            projection =
                projection.with_fp8_prefill_kernel(self.fp8_prefill_kernel())?;
            projection = projection.with_fp8_decode_kernel(self.fp8_decode_kernel())?;
            Ok(projection)
        };
        Ok((part(0, first_rows)?, part(first_rows, rows - first_rows)?))
    }

    /// Checks fixed weight storage before a caller selects prepared decode.
    /// This does no allocation or execution; the caller supplies the operation's
    /// actual input shape later. FP8 keeps complete activation-scale groups and
    /// the selected decode kernel's weight-view alignment requirement.
    pub(crate) fn supports_prepared_weights(&self) -> bool {
        let weight = self.weight();
        let Ok((n, k)) = weight.dims2() else {
            return false;
        };
        if n == 0
            || k == 0
            || n > i32::MAX as usize
            || k > i32::MAX as usize
            || !weight.device().is_cuda()
            || !weight.is_contiguous()
            || self.bias().is_some()
        {
            return false;
        }
        match self {
            Self::Plain(_) => weight.dtype() == DType::BF16,
            Self::BlockFp8 { scales, decode, .. } => {
                weight.dtype() == DType::F8E4M3
                    && k.is_multiple_of(128)
                    && weight.elem_count() <= i32::MAX as usize
                    && scales.dtype() == DType::F32
                    && scales.dims() == [n.div_ceil(128), k / 128]
                    && scales.is_contiguous()
                    && scales.device().same_device(weight.device())
                    && decode.effective != crate::Fp8DecodeKernel::Auto
                    && (decode.effective == crate::Fp8DecodeKernel::Baseline
                        || weight.layout().start_offset().is_multiple_of(16))
            }
        }
    }

    /// Tests a single token against this layer without recording partial work.
    /// Dense/shared MLP, attention and GDN use it before changing live state.
    pub(crate) fn supports_prepared_input(&self, input: &Tensor) -> bool {
        self.supports_prepared_weights()
            && input.dtype() == DType::BF16
            && input.is_contiguous()
            && input.device().same_device(self.weight().device())
            && input.elem_count() == self.weight().dims()[1]
            && input.dims().last() == Some(&self.weight().dims()[1])
    }

    /// Checks chunk projections without weakening the single-token contract.
    /// Chunk size is caller-selected; native rows keep the eager BF16 inputs,
    /// weight layout, prefill kernel and scale-application order.
    pub(crate) fn supports_prepared_prefill(&self, input: &Tensor) -> bool {
        self.supports_prepared_weights()
            && input.dtype() == DType::BF16
            && input.is_contiguous()
            && input.device().same_device(self.weight().device())
            && input
                .dims3()
                .is_ok_and(|(b, t, h)| b == 1 && t > 1 && h == self.weight().dims()[1])
    }

    /// Registers a chunk projection into reusable prefill scratch. Deliberately
    /// excluded BF16 weights use the eager flattened GEMM geometry; quantized
    /// projections retain their native bytes and per-token block scales.
    pub(crate) fn prepare_prefill(
        &self,
        program: &mut super::PreparedProgram,
        input: &Tensor,
    ) -> Result<Tensor> {
        self.prepare_prefill_with_output_role(program, input, None)
    }

    /// Records an output projection with the producer's semantic role. Only
    /// eligible FP8 shapes consult the role-specific TMA preset registry.
    pub(crate) fn prepare_prefill_with_output_role(
        &self,
        program: &mut super::PreparedProgram,
        input: &Tensor,
        output_role: Option<Fp8TmaOutputRole>,
    ) -> Result<Tensor> {
        if !self.supports_prepared_prefill(input) {
            candle::bail!("unsupported prepared prefill projection")
        }
        match self {
            Self::Plain(layer) => {
                let (_, rows, inner) = input.dims3()?;
                let out = program
                    .matmul(&input.reshape((rows, inner))?, &layer.weight().t()?)?;
                out.reshape((1, rows, layer.weight().dim(0)?))
            }
            Self::BlockFp8 { .. } => {
                cuda::fp8::prepare_prefill(program, self, input, output_role)
            }
        }
    }

    /// Selects measured activation/quantization fusion for native FP8 MLP prefill.
    /// The cold builder queries this before recording a packed SiLU producer;
    /// ordinary weights, decode and unqualified devices retain their current path.
    pub(crate) fn prefers_prepared_silu_quantization(&self) -> bool {
        matches!(self, Self::BlockFp8 { prefill, .. }
            if prefill.prefers_silu_quantization())
    }

    /// Records an eligible MLP down projection directly from packed gate/up rows.
    /// Quantization still consumes the SiLU product rounded to BF16. The checked
    /// builder validates this wider producer input before registering any work.
    pub(crate) fn prepare_prefill_silu(
        &self,
        program: &mut super::PreparedProgram,
        input: &Tensor,
    ) -> Result<Tensor> {
        cuda::fp8::prepare_prefill_silu(program, self, input)
    }

    /// Registers this layer's single-token multiply in a prepared decode program.
    /// The program retains a reusable output slot and the layer's immutable
    /// weights. Ordinary BF16 layers use the existing prepared cuBLAS backend;
    /// native FP8 layers reserve quantized activation and scale scratch before
    /// registering quantization and GEMM with direct BF16 output. FP32 dot and
    /// scale accumulators stay inside the kernel, without a device output scratch.
    /// Each invocation recomputes activation scales for its current input. This
    /// prepares one bias-free projection for decode, without enabling graphs.
    pub(crate) fn prepare(
        &self,
        program: &mut super::PreparedProgram,
        input: &Tensor,
    ) -> Result<Tensor> {
        match self {
            Self::Plain(layer) => program.linear(input, layer),
            Self::BlockFp8 { .. } => cuda::fp8::prepare(program, self, input),
        }
    }

    /// Computes an FP8 linear layer's output and leaves the scaled result in FP32.
    /// BF16 activations are flattened to token rows, dynamically quantized, then
    /// multiplied by encoded weights with both dequantization scales applied.
    /// Leading batch/token axes are restored with the output feature width.
    /// Routed expert down layers use this so their caller can multiply by routing
    /// probabilities before the final BF16 round. It requires FP8 weight storage.
    pub(crate) fn forward_fp32(&self, input: &Tensor) -> Result<Tensor> {
        self.forward_native(input, DType::F32)
    }

    /// Shares FP8 shape/quantization flow across output policies. Ordinary forward
    /// requests direct BF16 storage; routed-down weighting retains FP32 until its
    /// caller has applied probabilities. Neither choice expands native weights.
    fn forward_native(&self, input: &Tensor, output_dtype: DType) -> Result<Tensor> {
        let Self::BlockFp8 {
            weight,
            scales,
            accumulation,
            prefill,
            decode,
        } = self
        else {
            candle::bail!("native FP8 accumulator requires block FP8 storage")
        };
        let mut shape = input.dims().to_vec();
        let width = shape.pop().ok_or_else(|| {
            candle::Error::Msg("projection input has no channel axis".to_owned())
        })?;
        if width == 0 || width != weight.dim(1)? {
            candle::bail!("FP8 projection input has an invalid channel width")
        }
        let rows = input.elem_count() / width;
        let flat = input.reshape((rows, width))?.contiguous()?;
        let output = cuda::fp8::linear_fp8_to_dtype(
            &flat,
            weight,
            scales,
            *accumulation,
            prefill.effective(rows)?,
            decode.effective,
            output_dtype,
        )?;
        shape.push(weight.dim(0)?);
        output.reshape(shape)
    }
}

impl Module for Linear {
    /// Computes output = input * weight^T plus any bias during prefill or decode.
    /// Leading batch/token axes are preserved; the last axis becomes output width.
    /// Ordinary layers use their floating-point operation directly. FP8 layers
    /// require BF16 input and store directly as BF16 after scaled FP32 accumulation.
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        match self {
            Self::Plain(layer) => layer.forward(input),
            Self::BlockFp8 { .. } => self.forward_native(input, DType::BF16),
        }
    }
}
