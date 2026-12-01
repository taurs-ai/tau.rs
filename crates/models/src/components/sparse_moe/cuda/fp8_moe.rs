//! FP8-only routed expert execution with separate prefill/decode workspaces.
//!
//! Grouping batches independent expert GEMMs into coordinated CUDA grids. It is
//! not fusion of every MoE stage. The sparse block selects this runner only for
//! validated native FP8 banks; tuned BF16 runners and presets remain untouched.

#[cfg(test)]
mod observation;
// Complete uncaptured FP8 decode composes this routed-region adapter with the
// other prepared components. Model-level graph rollout stays a separate gate.
mod prepared;
mod workspace;

use candle::backend::BackendStorage;
use candle::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
use candle::{
    CpuStorage, CudaStorage, CustomOp2, DType, Layout, Result, Shape, Storage, Tensor,
};
use float8::F8E4M3;
use half::bf16;
use std::sync::Mutex;
use tau_cuda_kernels::{Fp8MoeConfig, Fp8MoeKernel};
use workspace::Workspace;

/// Phase and output-ownership contract for an enqueue. A one-row prompt remains
/// Prefill; PreparedDecode requires preallocated scratch and a fixed output slot.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LaunchMode {
    Prefill,
    Decode,
    PreparedDecode,
    PreparedPrefill,
}

/// Immutable encoded gate/up, down and their FP32 scale banks. Clones share
/// weight storage while mutable execution scratch belongs to the new layer.
#[derive(Debug)]
pub(in crate::components) struct Fp8MoeRunner {
    weights: [Tensor; 4],
    hidden: usize,
    intermediate: usize,
    kernels: Fp8MoeConfig,
    requested: Fp8MoeConfig,
    prefill: Mutex<Option<Workspace>>,
    decode: Mutex<Option<Workspace>>,
}

impl Clone for Fp8MoeRunner {
    /// Model clones retain native weights but cannot overwrite another clone's
    /// eager or graph-retained scratch. Prepared adapters warm their own clone.
    fn clone(&self) -> Self {
        Self {
            weights: self.weights.clone(),
            hidden: self.hidden,
            intermediate: self.intermediate,
            kernels: self.kernels,
            requested: self.requested,
            prefill: Mutex::new(None),
            decode: Mutex::new(None),
        }
    }
}

impl Fp8MoeRunner {
    /// Validate packed [expert,N,K] banks and companion scales before retaining
    /// an FP8 execution owner. BF16 banks return None without querying hardware
    /// or allocating workspace. Explicit unsupported profiles fail visibly.
    pub(in crate::components) fn new(
        weights: [Tensor; 4],
        requested: Fp8MoeConfig,
    ) -> Result<Option<Self>> {
        if weights[0].dtype() != DType::F8E4M3 || weights[1].dtype() != DType::F8E4M3 {
            return Ok(None);
        }
        let (experts, twice_inner, hidden) = weights[0].dims3()?;
        let inner = twice_inner / 2;
        let supported = experts == 256
            && twice_inner == inner * 2
            && hidden >= 256
            && inner >= 256
            && hidden.is_multiple_of(128)
            && inner.is_multiple_of(128)
            && weights[1].dims() == [256, hidden, inner]
            && weights[2].dtype() == DType::F32
            && weights[3].dtype() == DType::F32
            && weights[2].dims() == [256, twice_inner.div_ceil(128), hidden / 128]
            && weights[3].dims() == [256, hidden.div_ceil(128), inner / 128]
            && weights.iter().all(|w| {
                w.is_contiguous()
                    && w.device().is_cuda()
                    && w.device().same_device(weights[0].device())
            });
        let explicit = [requested.prefill, requested.decode]
            .iter()
            .any(|p| *p != Fp8MoeKernel::Reference);
        if !supported {
            if explicit {
                candle::bail!("unsupported grouped FP8 MoE banks")
            }
            return Ok(None);
        }
        use candle::cuda_backend::cudarc::driver::sys::CUdevice_attribute::{
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR as MAJOR,
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR as MINOR,
        };
        let stream = weights[0].device().as_cuda_device()?.cuda_stream();
        let capability = (
            stream
                .context()
                .attribute(MAJOR)
                .map_err(candle::Error::wrap)?,
            stream
                .context()
                .attribute(MINOR)
                .map_err(candle::Error::wrap)?,
        );
        if capability < (8, 9) {
            if explicit {
                candle::bail!("grouped FP8 MoE requires native FP8 MMA")
            }
            return Ok(None);
        }
        let kernels = Fp8MoeConfig {
            prefill: requested.prefill.resolve(capability, hidden, inner),
            decode: requested.decode.resolve(capability, hidden, inner),
        };
        if (requested.prefill == Fp8MoeKernel::Auto
            && kernels.prefill == Fp8MoeKernel::Reference)
            || (requested.decode == Fp8MoeKernel::Auto
                && kernels.decode == Fp8MoeKernel::Reference)
        {
            candle::bail!(
                "no automatic grouped FP8 MoE profile for SM{}.{} H{hidden}/I{inner}; select grouped:32/64/128 or baseline explicitly",
                capability.0,
                capability.1
            );
        }
        if kernels.prefill == Fp8MoeKernel::Reference
            && kernels.decode == Fp8MoeKernel::Reference
        {
            return Ok(None);
        }
        Ok(Some(Self {
            weights,
            hidden,
            intermediate: inner,
            kernels,
            requested,
            prefill: Mutex::new(None),
            decode: Mutex::new(None),
        }))
    }

    /// Select supported BF16 token/logit views without route/count readback.
    /// A one-row prompt still uses the prefill owner unless decode is explicit.
    pub(in crate::components) fn supports(
        &self,
        input: &Tensor,
        logits: &Tensor,
        decode: bool,
    ) -> bool {
        let Ok((tokens, hidden)) = input.dims2() else {
            return false;
        };
        let profile = if decode {
            self.kernels.decode
        } else {
            self.kernels.prefill
        };
        profile != Fp8MoeKernel::Reference
            && tokens > 0
            && tokens <= 65535
            && (!decode || tokens == 1)
            && hidden == self.hidden
            && logits.dims() == [tokens, 256]
            && [input, logits].iter().all(|t| {
                t.dtype() == DType::BF16
                    && t.is_contiguous()
                    && t.device().same_device(self.weights[0].device())
            })
    }

    /// Both automatic and exact native selections require native execution.
    pub(in crate::components) fn requires_native(&self, decode: bool) -> bool {
        let requested = if decode {
            self.requested.decode
        } else {
            self.requested.prefill
        };
        requested != Fp8MoeKernel::Reference
    }

    /// Ordinary eager execution returns an independently owned output. Later
    /// calls may reuse scratch without overwriting retained layer results.
    pub(in crate::components) fn forward(
        &self,
        input: &Tensor,
        logits: &Tensor,
        decode: bool,
    ) -> Result<Tensor> {
        if !self.supports(input, logits, decode) {
            candle::bail!("unsupported grouped FP8 MoE input")
        }
        let output = input.apply_op2_no_bwd(
            logits,
            &Operation {
                runner: self,
                decode,
            },
        )?;
        #[cfg(test)]
        if crate::test_support::tensor_capture::active() {
            self.observe(input.dim(0)?, decode)?;
        }
        Ok(output)
    }

    /// Queue into a fixed caller-owned output, shared by eager and prepared
    /// execution. The latter reserves scratch before capture and forbids growth.
    fn launch_into(
        &self,
        input: &CudaStorage,
        il: &Layout,
        logits: &CudaStorage,
        ll: &Layout,
        output: &mut CudaStorage,
        mode: LaunchMode,
    ) -> Result<()> {
        let decode = matches!(mode, LaunchMode::Decode | LaunchMode::PreparedDecode);
        let prepared = matches!(
            mode,
            LaunchMode::PreparedDecode | LaunchMode::PreparedPrefill
        );
        let (tokens, hidden) = il.shape().dims2()?;
        if hidden != self.hidden
            || tokens == 0
            || tokens > 65535
            || (decode && tokens != 1)
            || ll.dims() != [tokens, 256]
            || input.dtype() != DType::BF16
            || logits.dtype() != DType::BF16
            || output.dtype() != DType::BF16
            || output.device.id() != input.device.id()
            || logits.device.id() != input.device.id()
        {
            candle::bail!("invalid grouped FP8 MoE storage")
        }
        let range = |l: &Layout| {
            l.contiguous_offsets().ok_or_else(|| {
                candle::Error::Msg(
                    "grouped FP8 MoE requires contiguous views".to_owned(),
                )
            })
        };
        let (start, end) = range(il)?;
        let x = input.as_cuda_slice::<bf16>()?.slice(start..end);
        let (start, end) = range(ll)?;
        let scores = logits.as_cuda_slice::<bf16>()?.slice(start..end);
        let retained = self.weights.each_ref().map(Tensor::storage_and_layout);
        // Four fixed banks need no host vectors in the token/capture loop.
        let [gate, down, gate_scale, down_scale] = retained.each_ref().map(|(s, l)| {
            let Storage::Cuda(s) = &**s else {
                candle::bail!("CUDA FP8 banks required")
            };
            if s.device.id() != input.device.id() {
                candle::bail!("FP8 bank device changed")
            }
            let (start, end) = range(l)?;
            Ok((s, start..end))
        });
        let cuda = [gate?, down?, gate_scale?, down_scale?];
        let [a, b] = [0, 1].map(|index| {
            cuda[index]
                .0
                .as_cuda_slice::<F8E4M3>()
                .map(|s| s.slice(cuda[index].1.clone()))
        });
        let encoded = [a?, b?];
        let [a, b] = [2, 3].map(|index| {
            cuda[index]
                .0
                .as_cuda_slice::<f32>()
                .map(|s| s.slice(cuda[index].1.clone()))
        });
        let scales = [a?, b?];
        let stream = input.device.cuda_stream();
        let (xp, xg) = x.device_ptr(&stream);
        let (lp, lg) = scores.device_ptr(&stream);
        let wp = encoded.each_ref().map(|t| t.device_ptr(&stream));
        let sp = scales.each_ref().map(|t| t.device_ptr(&stream));
        let owner = if decode { &self.decode } else { &self.prefill };
        let mut owner = owner
            .lock()
            .map_err(|_| candle::Error::Msg("FP8 MoE workspace poisoned".to_owned()))?;
        if owner.as_ref().is_none_or(|w| w.tokens < tokens) {
            if prepared {
                candle::bail!("FP8 MoE scratch was not reserved")
            }
            *owner = Some(Workspace::new(
                &input.device,
                tokens,
                self.hidden,
                self.intermediate,
                decode,
            )?);
        }
        let kernel = if decode {
            self.kernels.decode
        } else {
            self.kernels.prefill
        };
        owner.as_mut().unwrap().enqueue(
            &input.device,
            output,
            [xp, lp, wp[0].0, wp[1].0, sp[0].0, sp[1].0],
            [tokens, self.hidden, self.intermediate],
            kernel,
            decode,
        )?;
        drop((sp, wp, lg, xg));
        Ok(())
    }
}

struct Operation<'a> {
    runner: &'a Fp8MoeRunner,
    decode: bool,
}

impl CustomOp2 for Operation<'_> {
    /// Identify failures at the FP8-only expert execution boundary.
    fn name(&self) -> &'static str {
        "tau-grouped-fp8-moe"
    }
    /// CPU/F32 execution remains with the existing sparse reference path.
    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle::bail!("grouped FP8 MoE is CUDA-only")
    }
    /// Allocate only the independent result; all intermediate buffers are
    /// retained by the phase owner and rewritten by the native launch sequence.
    fn cuda_fwd(
        &self,
        x: &CudaStorage,
        il: &Layout,
        l: &CudaStorage,
        ll: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let count = il.shape().elem_count();
        // SAFETY: Native ordered combination initializes every returned element.
        let buffer = unsafe { x.device.alloc::<bf16>(count)? };
        let mut output = CudaStorage::wrap_cuda_slice(buffer, x.device.clone());
        self.runner.launch_into(
            x,
            il,
            l,
            ll,
            &mut output,
            if self.decode {
                LaunchMode::Decode
            } else {
                LaunchMode::Prefill
            },
        )?;
        Ok((output, il.shape().clone()))
    }
}
