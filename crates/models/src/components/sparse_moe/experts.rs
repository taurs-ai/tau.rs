//! Expert weight ownership, layout adaptation and portable expert execution.

use super::config::{SparseMoeConfig, SparseMoeWeightLayout};
use super::routing::RoutingPlan;
use crate::components::{Linear, Mlp};
use candle::{DType, Result as CandleResult, Tensor};
use candle_nn::VarBuilder;

#[derive(Debug, Clone)]
struct PackedExpertWeights {
    gate_up: Tensor,
    down: Tensor,
    // BF16 banks retain only one empty optional pointer. Native FP8 keeps the
    // paired scale owners here; individual expert views share their GPU bytes.
    fp8_scales: Option<Box<[Tensor; 2]>>,
}

#[derive(Debug, Clone)]
pub(super) struct ExpertBank {
    experts: Vec<Mlp>,
    packed: Option<PackedExpertWeights>,
}

impl ExpertBank {
    pub(super) fn load(
        cfg: &SparseMoeConfig,
        options: crate::ModelLoadOptions,
        vb: VarBuilder,
    ) -> CandleResult<Self> {
        match cfg.weight_layout {
            SparseMoeWeightLayout::Individual => {
                let mut experts = Vec::with_capacity(cfg.num_experts);
                for expert in 0..cfg.num_experts {
                    experts.push(
                        Mlp::new(
                            cfg.hidden_size,
                            cfg.expert_intermediate_size,
                            cfg.expert_activation,
                            options,
                            vb.pp(expert),
                        )?
                        .for_routed_expert(),
                    );
                }
                Ok(Self {
                    experts,
                    packed: None,
                })
            }
            SparseMoeWeightLayout::Packed => Self::load_packed(cfg, options, vb),
        }
    }

    fn load_packed(
        cfg: &SparseMoeConfig,
        options: crate::ModelLoadOptions,
        vb: VarBuilder,
    ) -> CandleResult<Self> {
        let optimize_kernel = options.optimize_kernel();
        let gate_quantized =
            options.fp8_weights() && vb.contains_tensor("gate_up_proj_scale_inv");
        let down_quantized =
            options.fp8_weights() && vb.contains_tensor("down_proj_scale_inv");
        let gate_vb = if gate_quantized {
            vb.to_dtype(DType::F8E4M3)
        } else {
            vb.clone()
        };
        let down_vb = if down_quantized {
            vb.to_dtype(DType::F8E4M3)
        } else {
            vb.clone()
        };
        let gate_up = gate_vb.get(
            (
                cfg.num_experts,
                cfg.expert_intermediate_size * 2,
                cfg.hidden_size,
            ),
            "gate_up_proj",
        )?;
        let down = down_vb.get(
            (
                cfg.num_experts,
                cfg.hidden_size,
                cfg.expert_intermediate_size,
            ),
            "down_proj",
        )?;
        let scale_vb = vb.to_dtype(DType::F32);
        let gate_scales = if gate_quantized {
            Some(scale_vb.get(
                (
                    cfg.num_experts,
                    (cfg.expert_intermediate_size * 2).div_ceil(128),
                    cfg.hidden_size.div_ceil(128),
                ),
                "gate_up_proj_scale_inv",
            )?)
        } else {
            None
        };
        let down_scales = if down_quantized {
            Some(scale_vb.get(
                (
                    cfg.num_experts,
                    cfg.hidden_size.div_ceil(128),
                    cfg.expert_intermediate_size.div_ceil(128),
                ),
                "down_proj_scale_inv",
            )?)
        } else {
            None
        };
        let mut experts = Vec::with_capacity(cfg.num_experts);
        for expert in 0..cfg.num_experts {
            // These are views into the original packed storage. Keeping both
            // forms lets reference MLPs and the GPU runner share weight bytes.
            let gate_up_view = gate_up.narrow(0, expert, 1)?.squeeze(0)?;
            let down_view = down.narrow(0, expert, 1)?.squeeze(0)?;
            let scales = |source: &Option<Tensor>| -> CandleResult<Option<Tensor>> {
                source
                    .as_ref()
                    .map(|s| s.narrow(0, expert, 1)?.squeeze(0))
                    .transpose()
            };
            experts.push(
                Mlp::from_packed_projections(
                    Linear::from_parts(gate_up_view, scales(&gate_scales)?, None)?
                        .with_fp8_prefill_kernel(options.fp8_prefill_kernel())?
                        .with_fp8_decode_kernel(options.fp8_decode_kernel())?,
                    Linear::from_parts(down_view, scales(&down_scales)?, None)?
                        .with_fp8_prefill_kernel(options.fp8_prefill_kernel())?
                        .with_fp8_decode_kernel(options.fp8_decode_kernel())?,
                    cfg.expert_intermediate_size,
                    cfg.expert_activation,
                    optimize_kernel,
                )?
                .for_routed_expert(),
            );
        }
        Ok(Self {
            experts,
            packed: Some(PackedExpertWeights {
                gate_up,
                down,
                fp8_scales: gate_scales
                    .zip(down_scales)
                    .map(|(gate, down)| Box::new([gate, down])),
            }),
        })
    }

    pub(super) fn packed_weights(&self) -> Option<(&Tensor, &Tensor)> {
        self.packed
            .as_ref()
            .map(|weights| (&weights.gate_up, &weights.down))
    }

    /// Borrow the original encoded bank/scale allocations for grouped FP8.
    /// Reference expert views and the new runner share these bytes; BF16 loading
    /// retains its existing pair and never builds a second weight representation.
    pub(super) fn packed_fp8_weights(&self) -> Option<[Tensor; 4]> {
        let bank = self.packed.as_ref()?;
        if bank.gate_up.dtype() != DType::F8E4M3 || bank.down.dtype() != DType::F8E4M3 {
            return None;
        }
        Some([
            bank.gate_up.clone(),
            bank.down.clone(),
            bank.fp8_scales.as_ref()?[0].clone(),
            bank.fp8_scales.as_ref()?[1].clone(),
        ])
    }

    pub(super) fn forward_reference(
        &self,
        input: &Tensor,
        plan: &RoutingPlan,
    ) -> CandleResult<Tensor> {
        debug_assert_eq!(plan.expert_count(), self.experts.len());
        let (tokens, top_k) = plan.geometry();
        let hidden = input.dim(1)?;
        let assignments = tokens.checked_mul(top_k).ok_or_else(|| {
            candle::Error::Msg("MoE assignment count overflow".to_owned())
        })?;
        // Preserve each weighted BF16 result independently, then sum in routing
        // rank order in FP32. Expert scheduling must not dictate rounding/order.
        let mut staged =
            Tensor::zeros((assignments, hidden), input.dtype(), input.device())?;
        for (expert_index, expert) in self.experts.iter().enumerate() {
            let (tokens, weights) = plan.for_expert(expert_index);
            if tokens.is_empty() {
                continue;
            }
            #[cfg(test)]
            let _capture = crate::test_support::tensor_capture::scope(format!(
                "expert-{expert_index}-"
            ));
            #[cfg(test)]
            if crate::test_support::tensor_capture::active() {
                crate::test_support::tensor_capture::host(
                    "tokens",
                    vec![tokens.len()],
                    tokens.iter().map(|id| *id as f32).collect(),
                );
            }
            let indices = Tensor::new(tokens, input.device())?;
            let weights = Tensor::new(weights, input.device())?.reshape(((), 1))?;
            let expert_input = input.index_select(&indices, 0)?;
            let expert_output = expert.forward_weighted(&expert_input, &weights)?;
            #[cfg(test)]
            crate::test_support::tensor_capture::tensor(
                "weighted_down",
                &expert_output,
            );
            let slots =
                Tensor::new(plan.slots_for_expert(expert_index), input.device())?;
            staged = staged.index_add(&slots, &expert_output, 0)?;
        }
        let staged = staged.reshape((tokens, top_k, hidden))?;
        let mut output = Tensor::zeros((tokens, hidden), DType::F32, input.device())?;
        for rank in 0..top_k {
            let contribution = staged
                .narrow(1, rank, 1)?
                .squeeze(1)?
                .to_dtype(DType::F32)?;
            output = (&output + contribution)?;
        }
        output.to_dtype(input.dtype())
    }

    #[cfg(test)]
    pub(super) fn expert_for_test(&self, expert: usize) -> &Mlp {
        &self.experts[expert]
    }
}
