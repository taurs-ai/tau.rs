//! FP8-only fixed-output adapter; tuned BF16 prepared execution is unchanged.
//! It prepares the routed region only; the model composes it with prepared
//! projections and stateful mixers. This adapter does not enable model capture.

use super::*;
use crate::components::cuda::program::PreparedProgram;
use candle::InplaceOp1;
use std::rc::Rc;

impl Fp8MoeRunner {
    /// Validates multi-row prefill before the router or any model state runs.
    pub(in crate::components) fn supports_prepared_prefill_input(
        &self,
        input: &Tensor,
    ) -> bool {
        input
            .dims3()
            .is_ok_and(|(b, t, h)| b == 1 && t > 1 && t <= 65535 && h == self.hidden)
            && input.dtype() == DType::BF16
            && input.is_contiguous()
            && input.device().same_device(self.weights[0].device())
            && self.kernels.prefill != Fp8MoeKernel::Reference
    }
    /// Checks the outer single-token block before router or state operations are
    /// prepared. Routing logits are produced later in the same GPU program.
    pub(in crate::components) fn supports_prepared_input(
        &self,
        input: &Tensor,
    ) -> bool {
        input.dims() == [1, 1, self.hidden]
            && input.dtype() == DType::BF16
            && input.is_contiguous()
            && input.device().same_device(self.weights[0].device())
            && self.kernels.decode != Fp8MoeKernel::Reference
    }
    /// Reserve one token's scratch and output while building the program.
    /// The closure owns a private runner clone and all addresses used by replay.
    pub(in crate::components) fn prepare(
        &self,
        program: &mut PreparedProgram,
        input: &Tensor,
        logits: &Tensor,
    ) -> Result<Tensor> {
        if !self.supports(input, logits, true) {
            candle::bail!("unsupported prepared FP8 MoE region")
        }
        let runner = self.clone();
        *runner.decode.lock().unwrap() = Some(Workspace::new(
            input.device().as_cuda_device()?,
            1,
            self.hidden,
            self.intermediate,
            true,
        )?);
        let output = program.buffer((1, self.hidden))?;
        let operation = Prepared {
            runner: Rc::new(runner),
            input: input.clone(),
            logits: logits.clone(),
            tokens: 1,
            mode: LaunchMode::PreparedDecode,
        };
        let target = output.clone();
        program.push(Box::new(move || target.inplace_op1(&operation)));
        Ok(output)
    }

    /// Reserves routed-region scratch for the requested chunk capacity. A
    /// shorter live chunk reuses the cached runner; expert IDs/counts remain
    /// device data and all dispatch padding is initialized by the existing kernel.
    pub(in crate::components) fn prepare_prefill(
        &self,
        program: &mut PreparedProgram,
        input: &Tensor,
        logits: &Tensor,
    ) -> Result<Tensor> {
        if !self.supports(input, logits, false) {
            candle::bail!("unsupported prepared FP8 MoE prefill")
        }
        let tokens = input.dim(0)?;
        let runner = program.resource(|| {
            let runner = self.clone();
            *runner.prefill.lock().unwrap() = Some(Workspace::new(
                input.device().as_cuda_device()?,
                tokens,
                self.hidden,
                self.intermediate,
                false,
            )?);
            Ok(runner)
        })?;
        let reserved = runner.prefill.lock().map_err(|_| {
            candle::Error::Msg("prepared FP8 MoE prefill lock poisoned".to_owned())
        })?;
        if reserved.as_ref().is_none_or(|w| w.tokens < tokens) {
            candle::bail!("prepared FP8 MoE prefill exceeds its reserved chunk size")
        }
        drop(reserved);
        let output = program.buffer((tokens, self.hidden))?;
        let operation = Prepared {
            runner,
            input: input.clone(),
            logits: logits.clone(),
            tokens,
            mode: LaunchMode::PreparedPrefill,
        };
        let target = output.clone();
        program.push(Box::new(move || target.inplace_op1(&operation)));
        Ok(output)
    }
}

/// A retained routed-expert operation for prepared FP8 decode or prefill. It stores a
/// runner with reserved native workspace, input and router-logit views, live token
/// count and launch phase. The program closure separately owns the BF16 result slot.
///
/// prepare reserves the single-row runner; prepare_prefill reuses maximum-chunk
/// resources from the program cache. InplaceOp1::cuda_fwd borrows the current tensor
/// views and dispatches into the existing destination, allowing route IDs and
/// quantization values to change without reallocating during capture/replay. name
/// identifies failures and cpu_fwd rejects an implicit fallback. The shared-expert
/// branch is composed by the outer model.
struct Prepared {
    runner: Rc<Fp8MoeRunner>,
    input: Tensor,
    logits: Tensor,
    tokens: usize,
    mode: LaunchMode,
}

impl InplaceOp1 for Prepared {
    /// Attribute capture failures to this independently qualified FP8 region.
    fn name(&self) -> &'static str {
        "tau-prepared-fp8-moe"
    }
    /// Prepared FP8 never silently falls back to CPU execution.
    fn cpu_fwd(&self, _: &mut CpuStorage, _: &Layout) -> Result<()> {
        candle::bail!("prepared FP8 MoE is CUDA-only")
    }
    /// Borrow retained inputs and enqueue into the unchanged output allocation.
    /// Capture/replay uses the private stream and cannot grow scratch here.
    fn cuda_fwd(&self, out: &mut CudaStorage, layout: &Layout) -> Result<()> {
        if layout.start_offset() != 0
            || layout.dims() != [self.tokens, self.runner.hidden]
        {
            candle::bail!("prepared FP8 MoE output slot changed")
        }
        let (x, il) = self.input.storage_and_layout();
        let (l, ll) = self.logits.storage_and_layout();
        let (Storage::Cuda(x), Storage::Cuda(l)) = (&*x, &*l) else {
            candle::bail!("prepared FP8 MoE requires CUDA inputs")
        };
        self.runner.launch_into(x, il, l, ll, out, self.mode)
    }
}
