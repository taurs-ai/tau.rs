//! FlashInfer routed prefill and concurrent BF16 decode.

use crate::CudaGraphMode;
use crate::components::cuda::program::{Enqueue, PreparedProgram, enqueue_eager};
use candle::cuda_backend::cudarc::driver::CudaStream;
use candle::{DType, Device, Result, Tensor};
use std::sync::Arc;
use tau_cuda_kernels::{
    FlashInferMoe, FlashInferMoeLayout, FlashInferMoeShape, FlashInferMoeWorkspace,
};

const K_BLOCK: usize = 64;

/// Runs one sparse layer's FlashInfer BF16 prefill and decode. Both phases
/// reuse the packed expert weights; CUTLASS can also share FC2 with native
/// decode. Each program retains its activation and scratch views, and the
/// runner records the fork and join for concurrent decode.
#[derive(Debug, Clone)]
pub(crate) struct FlashInferMoeRunner {
    backend: &'static FlashInferMoe,
    fc1: Tensor,
    fc2: Tensor,
    experts: usize,
    top_k: usize,
    hidden: usize,
    intermediate: usize,
    use_decode: bool,
}

impl FlashInferMoeRunner {
    /// Verifies the selected launcher before the checkpoint allocates weights.
    pub(crate) fn preflight(
        device: &Device,
        mode: CudaGraphMode,
        use_decode: bool,
    ) -> Result<&'static FlashInferMoe> {
        let device = device.as_cuda_device()?;
        let stream = device.cuda_stream();
        let (major, minor) = stream
            .context()
            .compute_capability()
            .map_err(candle::Error::wrap)?;
        let bit = match mode {
            CudaGraphMode::None => 1,
            CudaGraphMode::Layer => 2,
            CudaGraphMode::Full => 4,
        };
        let arch = (major * 10 + minor) as u32;
        let phase = if use_decode { "decode" } else { "prefill" };
        FlashInferMoe::configured_for(arch, bit, mode.as_str(), use_decode).map_err(
            |error| {
                candle::Error::Msg(format!(
                    "FlashInfer BF16 MoE {phase} is unavailable on SM{arch}: {error}. \
                 Install the matching {phase}-capable bundle or explicitly select \
                 --native-moe-{phase} for the native reference"
                ))
            },
        )
    }

    /// Check the selected BF16 profile before allocating checkpoint tensors.
    pub(crate) fn validate_geometry(
        experts: usize,
        top_k: usize,
        hidden: usize,
        intermediate: usize,
    ) -> Result<()> {
        if (experts, top_k, hidden, intermediate) != (256, 8, 2048, 512) {
            candle::bail!("FlashInfer BF16 MoE requires E256/top8/H2048/I512 geometry");
        }
        Ok(())
    }

    /// Packs expert weights once during model load for the selected BF16 profile.
    pub(in crate::components) fn new(
        gate_up: &Tensor,
        down: &Tensor,
        top_k: usize,
        mode: CudaGraphMode,
        use_decode: bool,
    ) -> Result<Self> {
        let (experts, hidden, intermediate) = down.dims3()?;
        if gate_up.dims3()? != (experts, 2 * intermediate, hidden)
            || gate_up.dtype() != DType::BF16
            || down.dtype() != DType::BF16
            || !gate_up.device().same_device(down.device())
        {
            candle::bail!(
                "FlashInfer BF16 MoE requires E256/top8/H2048/I512 packed CUDA BF16 weights"
            );
        }
        Self::validate_geometry(experts, top_k, hidden, intermediate)?;
        let backend = Self::preflight(down.device(), mode, use_decode)?;
        let (fc1, fc2) = match backend.weight_layout() {
            FlashInferMoeLayout::BlockMajor => (
                pack_block_major(gate_up, true)?,
                pack_block_major(down, false)?,
            ),
            FlashInferMoeLayout::UpGate => (
                Tensor::cat(
                    &[
                        gate_up.narrow(1, intermediate, intermediate)?,
                        gate_up.narrow(1, 0, intermediate)?,
                    ],
                    1,
                )?,
                down.clone(),
            ),
        };
        Ok(Self {
            backend,
            fc1,
            fc2,
            experts,
            top_k,
            hidden,
            intermediate,
            use_decode,
        })
    }

    /// Indicates that this model selected concurrent FlashInfer decode.
    pub(in crate::components) fn uses_decode(&self) -> bool {
        self.use_decode
    }

    /// Validates the activation that both decode branches will read.
    pub(in crate::components) fn supports_decode_input(&self, input: &Tensor) -> bool {
        self.uses_decode()
            && input.dims() == [1, 1, self.hidden]
            && input.dtype() == DType::BF16
            && input.is_contiguous()
            && input.device().same_device(self.fc1.device())
    }

    pub(in crate::components) fn supports_input(
        &self,
        input: &Tensor,
        logits: &Tensor,
    ) -> bool {
        self.supports_rows(input)
            && logits.dims2().is_ok_and(|(tokens, experts)| {
                input.dim(0).is_ok_and(|rows| rows == tokens) && experts == self.experts
            })
            && logits.dtype() == DType::BF16
            && logits.is_contiguous()
            && logits.device().same_device(input.device())
    }

    pub(in crate::components) fn supports_rows(&self, input: &Tensor) -> bool {
        input.dims2().is_ok_and(|(tokens, hidden)| {
            tokens > 0 && i32::try_from(tokens).is_ok() && hidden == self.hidden
        }) && input.dtype() == DType::BF16
            && input.is_contiguous()
            && input.device().same_device(self.fc1.device())
    }

    /// Runs the same retained operator used for capture directly on Tau's CUDA
    /// stream. This also handles one-token prompt tails as prefill.
    pub(in crate::components) fn forward_prefill(
        &self,
        input: &Tensor,
        logits: &Tensor,
    ) -> Result<Tensor> {
        let (shape, plan) = self.prefill_workspace(input, logits)?;
        let scratch =
            Tensor::zeros(plan.allocation_bytes(), DType::U8, input.device())?;
        let output =
            Tensor::zeros((input.dim(0)?, self.hidden), DType::BF16, input.device())?;
        enqueue_eager(
            output,
            &[input, logits, &self.fc1, &self.fc2, &scratch],
            self.enqueue(shape, plan, None),
        )
    }

    /// Allocates scratch during planning. The byte range aligns within a
    /// retained U8 arena slot shared by serialized layers.
    pub(in crate::components) fn prepare_prefill(
        &self,
        program: &mut PreparedProgram,
        input: &Tensor,
        logits: &Tensor,
    ) -> Result<Tensor> {
        let (shape, plan) = self.prefill_workspace(input, logits)?;
        let scratch = program.buffer_dtype(plan.allocation_bytes(), DType::U8)?;
        let output = program.buffer((input.dim(0)?, self.hidden))?;
        program.enqueue_into(
            output,
            &[input, logits, &self.fc1, &self.fc2, &scratch],
            self.enqueue(shape, plan, None),
        )
    }

    /// Records a stream fork and join for routed decode. The model
    /// supplies its router projection and shared MLP. The caller records the
    /// shared gate and final combine after this returns both retained outputs.
    pub(in crate::components) fn prepare_decode(
        &self,
        program: &mut PreparedProgram,
        input: &Tensor,
        router: impl FnOnce(&mut PreparedProgram) -> Result<Tensor>,
        shared: impl FnOnce(&mut PreparedProgram) -> Result<Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        if !self.uses_decode() {
            candle::bail!("FlashInfer MoE decode was not configured");
        }

        let (mut shared_branch, mut routed_branch) = program.decode_branches()?;
        let shared = shared(&mut shared_branch)?;
        let logits = router(&mut routed_branch)?;
        let routed = self.prepare_routed_decode(&mut routed_branch, input, &logits)?;
        let main_stream = program.cuda_stream()?;
        let routed_stream = routed_branch.cuda_stream()?;
        let input_ready = main_stream
            .context()
            .new_event(None)
            .map_err(candle::Error::wrap)?;
        let routed_done = main_stream
            .context()
            .new_event(None)
            .map_err(candle::Error::wrap)?;
        program.push(Box::new(move || {
            input_ready
                .record(&main_stream)
                .map_err(candle::Error::wrap)?;
            routed_stream
                .wait(&input_ready)
                .map_err(candle::Error::wrap)?;
            // Give routing and dispatch a head start so they can overlap the shared MLP.
            let branches = routed_branch.run().and_then(|()| shared_branch.run());
            // Close the fork even if one enqueue reported an error. The main
            // stream publishes the outputs or releases the retained storage.
            routed_done
                .record(&routed_stream)
                .map_err(candle::Error::wrap)?;
            main_stream
                .wait(&routed_done)
                .map_err(candle::Error::wrap)?;
            branches
        }));
        Ok((routed, shared))
    }

    /// Binds the paired vendor projections to this branch's prepared stream and
    /// output slot. Its scratch is private to the routed branch through the join.
    fn prepare_routed_decode(
        &self,
        program: &mut PreparedProgram,
        input: &Tensor,
        logits: &Tensor,
    ) -> Result<Tensor> {
        let input = input.reshape((1, self.hidden))?;
        let logits = logits.reshape((1, self.experts))?;
        let stream = program.cuda_stream()?;
        let (shape, plan) = self.workspace_on(&input, &logits, &stream, true)?;
        let scratch = program.buffer_dtype(plan.allocation_bytes(), DType::U8)?;
        let output = program.buffer((1, self.hidden))?;
        program
            .enqueue_into(
                output,
                &[&input, &logits, &self.fc1, &self.fc2, &scratch],
                self.enqueue(shape, plan, Some(stream)),
            )?
            .reshape((1, 1, self.hidden))
    }

    fn prefill_workspace(
        &self,
        input: &Tensor,
        logits: &Tensor,
    ) -> Result<(FlashInferMoeShape, FlashInferMoeWorkspace)> {
        let stream = input.device().as_cuda_device()?.cuda_stream();
        self.workspace_on(input, logits, &stream, false)
    }

    fn workspace_on(
        &self,
        input: &Tensor,
        logits: &Tensor,
        stream: &CudaStream,
        decode: bool,
    ) -> Result<(FlashInferMoeShape, FlashInferMoeWorkspace)> {
        if !self.supports_input(input, logits) {
            candle::bail!(
                "FlashInfer BF16 MoE received incompatible input or routing logits"
            );
        }
        let tokens = input.dim(0)?;
        stream
            .context()
            .bind_to_thread()
            .map_err(candle::Error::wrap)?;
        let shape = FlashInferMoeShape {
            device: stream.context().ordinal() as i32,
            tokens: tokens as i32,
            experts: self.experts as i32,
            top_k: self.top_k as i32,
            hidden: self.hidden as i32,
            intermediate: self.intermediate as i32,
        };
        // SAFETY: The current context owns this stream; no device storage is
        // referenced by the sizing call.
        let plan = unsafe {
            let stream = stream.cu_stream().cast();
            if decode {
                self.backend.decode_workspace(shape, stream)
            } else {
                self.backend.prefill_workspace(shape, stream)
            }
        }
        .map_err(candle::Error::wrap)?;
        Ok((shape, plan))
    }

    // Reused for eager enqueue and graph warm-up/capture. Only CUDA work and
    // host shape dispatch happen in this closure.
    fn enqueue(
        &self,
        shape: FlashInferMoeShape,
        plan: FlashInferMoeWorkspace,
        decode_stream: Option<Arc<CudaStream>>,
    ) -> Enqueue {
        let backend = self.backend;
        let launch = if decode_stream.is_some() {
            FlashInferMoe::enqueue_decode
        } else {
            FlashInferMoe::enqueue_prefill
        };
        Box::new(move |pointers, output, device| {
            let &[input, logits, fc1, fc2, scratch] = pointers else {
                candle::bail!("invalid FlashInfer BF16 MoE prepared operands");
            };
            let stream = decode_stream
                .clone()
                .unwrap_or_else(|| device.cuda_stream());
            stream
                .context()
                .bind_to_thread()
                .map_err(candle::Error::wrap)?;
            // SAFETY: Prefill retains its typed operands through enqueue.
            // The decode branch owns scratch through the join and plans it on
            // the same stream used here. Scratch includes alignment padding.
            unsafe {
                launch(
                    backend,
                    shape,
                    stream.cu_stream().cast(),
                    [input, logits, fc1, fc2],
                    output,
                    scratch,
                    plan,
                )
            }
            .map_err(candle::Error::wrap)
        })
    }
}

/// Permutes four groups of eight rows in each 32-row tile, then stores 64 BF16
/// elements per K block. FC1 converts the canonical [gate, up] halves into
/// interleaved [up, gate] pairs before applying the same row permutation.
fn pack_block_major(weight: &Tensor, gated: bool) -> Result<Tensor> {
    let (experts, rows, columns) = weight.dims3()?;
    if !rows.is_multiple_of(32) || !columns.is_multiple_of(K_BLOCK) {
        candle::bail!("unsupported FlashInfer MoE block-major weight shape");
    }
    let index: Vec<u32> = (0..rows)
        .map(|destination| {
            let lane = destination % 32;
            let source = destination - lane + (lane % 8) * 4 + lane / 8;
            let row = if gated {
                source / 2 + (1 - source % 2) * (rows / 2)
            } else {
                source
            };
            row as u32
        })
        .collect();
    let index = Tensor::from_vec(index, rows, weight.device())?;
    weight
        .index_select(&index, 1)?
        .reshape((experts, rows, columns / K_BLOCK, K_BLOCK))?
        .transpose(1, 2)?
        .contiguous()
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;
    use sha2::{Digest, Sha256};

    // The expected digests come from an independent pinned FlashInfer 0.7.6
    // CPU packing run over the same distinct experts, rows and K blocks.
    fn check_layout(device: &Device) -> Result<()> {
        let words = (0..3 * 64 * 128)
            .map(|index| {
                bf16::from_bits(0x3000 + ((index * 73 + index / 11) % 0x3f00) as u16)
            })
            .collect::<Vec<_>>();
        let weights = Tensor::from_vec(words, (3, 64, 128), device)?;
        for (gated, expected) in [
            (
                true,
                "da0216ecec9c411bc35d40956b3dc313e370f75dee396b3bf7516b40a3caf987",
            ),
            (
                false,
                "fd765dbb52be5fb28debbe06366ba8c3851c9b9ad6f7d3206a210b2e9cee8c65",
            ),
        ] {
            let packed = pack_block_major(&weights, gated)?;
            assert_eq!(packed.dims(), [3, 2, 64, 64]);
            let words = packed.flatten_all()?.to_vec1::<bf16>()?;
            let bytes: Vec<u8> = words
                .iter()
                .flat_map(|x| x.to_bits().to_le_bytes())
                .collect();
            assert_eq!(format!("{:x}", Sha256::digest(bytes)), expected);
        }
        Ok(())
    }

    #[test]
    fn flashinfer_moe_cpu_pack_matches_pinned_layout() -> Result<()> {
        check_layout(&Device::Cpu)
    }

    #[test]
    fn flashinfer_moe_cuda_pack_matches_pinned_layout() -> Result<()> {
        check_layout(&Device::new_cuda(0)?)
    }
}
