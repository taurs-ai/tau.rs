//! Reserved chunk execution and replay. Layer mode captures complete layers;
//! full mode records one raw embedding-to-hidden/logits program per prefix.
//! Shape variants own immutable metadata while sharing serialized scratch.

use super::*;
use crate::components::fused_bf16_prefill_geometry;
use crate::components::{
    GdnPrefillState, PreparedExecution, PreparedProgram, ProgramBuffers,
    ProgramResources,
};
use std::{cell::RefCell, collections::VecDeque, rc::Rc};

/// Retains the shared FP32 residual and BF16 attention-output slots for one
/// full chunk. HybridTextModel binds every eligible layer to these tensors.
/// Attention projections share the same stream-local cuBLAS workspace across
/// chunks, and layer graphs retain their slot handles through replay.
#[derive(Debug)]
pub(super) struct Bf16PrefillSlots {
    activation: candle::Var,
    attention: Tensor,
    resources: Rc<ProgramResources>,
}

impl Bf16PrefillSlots {
    /// Allocates the fixed-address slots before any bound graph is recorded.
    fn new(device: &Device) -> CandleResult<Self> {
        Ok(Self {
            activation: candle::Var::zeros((1, 256, 2560), DType::F32, device)?,
            attention: Tensor::zeros((1, 256, 2560), DType::BF16, device)?,
            resources: ProgramResources::new(device)?,
        })
    }
}

impl<F: GraphFeedForward> HybridTextModel<F> {
    /// Stages a full chunk and runs each layer on the shared stream. A layer
    /// consumes the current residual before its final add produces the next.
    pub(super) fn forward_bound_prefill(
        &mut self,
        input: &Tensor,
        offset: usize,
    ) -> CandleResult<Tensor> {
        if self.bf16_prefill_slots.is_none() {
            self.bf16_prefill_slots = Some(Bf16PrefillSlots::new(&self.device)?);
        }
        let slots = self.bf16_prefill_slots.as_ref().unwrap();
        let embeddings = self.embed_tokens.forward(input)?;
        let mut program = PreparedProgram::with_resources(Rc::clone(&slots.resources));
        program.cast_into(&embeddings, &slots.activation)?;
        program.run()?;
        let mask = self.causal_mask(1, 256, offset)?;
        for (index, layer) in self.layers.iter_mut().enumerate() {
            let _ = index;
            #[cfg(test)]
            let _scope = crate::test_support::tensor_capture::root_scope(format!(
                "layer-{index}-"
            ));
            layer.forward_bound_prefill(
                &slots.activation,
                &slots.attention,
                &mask,
                offset,
                &slots.resources,
            )?;
            #[cfg(test)]
            crate::test_support::tensor_capture::tensor("hidden", &slots.activation);
        }
        self.normalize_residual(&slots.activation)
    }
}

const MAX_PREFIX_PLANS: usize = 32;

mod plan;
use plan::{Plan, capture_warmed};

type CacheKey = Option<(candle::TensorId, candle::TensorId, usize, bool)>;

/// All retained resources for prepared prefill on one serialized model stream:
/// chunk/context capacities, staged IDs/metadata, shared temporary banks, per-layer
/// outputs and GDN state slots, library resources and bounded prefix-specific plans. KV
/// identity keys detect when cached views must be rebuilt.
///
/// HybridCausalLm::prepare_prefill_buffers reserves maximum geometry before token
/// execution. build_prefill_plan binds live views, reusing prefix-independent GDN
/// programs and caching exact attention geometry. forward_reserved_prefill stages
/// inputs/state, selects uncaptured/layer/full execution and publishes sequence state
/// after success.
///
/// Temporary banks may be reused by sequential layers; persistent outputs and state
/// remain independent. A bounded shape and prefix cache limits graph retention.
/// Capacity/layout changes drop old plans before replacing
/// storage. Graph/program owners retain their allocations through outstanding work;
/// test diagnostics inspect readiness, reuse and allocation-free capture.
pub(super) struct PreparedPrefill {
    plan: Option<Plan>,
    cache: VecDeque<Plan>,
    gdn: Vec<Option<Rc<RefCell<PreparedExecution>>>>,
    graph_tokens: Option<usize>,
    resources: Rc<ProgramResources>,
    root: Rc<RefCell<ProgramBuffers>>,
    layers: Vec<Rc<RefCell<ProgramBuffers>>>,
    layer_outputs: Vec<Tensor>,
    states: Vec<Option<GdnPrefillState>>,
    ids: Tensor,
    metadata: Tensor,
    max_tokens: usize,
    context: usize,
    grouped_fallback: Option<(usize, usize)>,
    pub(super) keys: Vec<CacheKey>,
    runs: usize,
}

impl std::fmt::Debug for PreparedPrefill {
    /// Reports capacities/readiness without reading device state or activations.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedPrefill")
            .field("max_tokens", &self.max_tokens)
            .field("context", &self.context)
            .field("runs", &self.runs)
            .field("planned", &self.plan.is_some())
            .field("layers", &self.plan.as_ref().map(|p| p.outputs.len()))
            .field("root_tensor_bytes", &self.root.borrow().tensor_bytes())
            .finish()
    }
}

impl<F: GraphFeedForward> HybridCausalLm<F> {
    /// Supplies expected topology to actual-path replay gates without exposing
    /// mutable decoder layers outside architecture ownership.
    #[cfg(test)]
    pub(crate) fn prepared_prefill_layer_count(&self) -> usize {
        self.model.layers.len()
    }

    /// Counts retained prefix plans for the bounded-cache lifecycle gate.
    #[cfg(test)]
    pub(crate) fn prepared_prefill_cached_plans(&self) -> usize {
        self.prefill
            .as_ref()
            .map_or(0, |p| p.cache.len() + usize::from(p.plan.is_some()))
    }
    /// Makes a metadata-only BF16 hidden view for component eligibility. Normal
    /// trained checkpoints have more vocabulary rows than supported chunk tokens.
    fn prefill_probe(&self, tokens: usize) -> CandleResult<Option<Tensor>> {
        let weight = self.model.embed_tokens.embeddings();
        let (vocabulary, hidden) = weight.dims2()?;
        if tokens <= 1
            || tokens > vocabulary
            || !(self.fp8_weights || self.uses_prepared_flashinfer_prefill())
        {
            return Ok(None);
        }
        Ok(Some(
            weight.narrow(0, 0, tokens)?.reshape((1, tokens, hidden))?,
        ))
    }

    /// Selects the complete prepared path before any component advances state.
    pub(super) fn supports_reserved_prefill(
        &self,
        tokens: usize,
    ) -> CandleResult<bool> {
        Ok(self.prefill_probe(tokens)?.as_ref().is_some_and(|input| {
            self.model
                .layers
                .iter()
                .all(|l| l.supports_prepared_prefill(input))
        }))
    }

    /// Allocates the requested maximum chunk/context outside execution. Building
    /// the largest launch geometry reserves every intermediate and opaque native
    /// workspace, without running a token or publishing new cache/recurrent state.
    #[cfg(test)]
    pub(crate) fn prepare_prefill_buffers(
        &mut self,
        tokens: usize,
        context: usize,
    ) -> CandleResult<()> {
        self.reserve_prefill_buffers(tokens, context, None)
    }

    /// Also plans the actual grouped tail when it exceeds the ordinary short
    /// tail reservation. All live plans bind slots only after this cold step.
    fn reserve_prefill_buffers(
        &mut self,
        tokens: usize,
        context: usize,
        grouped_fallback: Option<(usize, usize)>,
    ) -> CandleResult<()> {
        if tokens <= 1
            || context < tokens
            || i32::try_from(context).is_err()
            || !self.supports_reserved_prefill(tokens)?
        {
            candle::bail!("unsupported prepared prefill reservation")
        }
        let keys = self
            .model
            .layers
            .iter()
            .map(|l| l.prefill_cache_key(None))
            .collect::<Vec<_>>();
        if keys.iter().flatten().any(|key| context > key.2) {
            candle::bail!("prefill context exceeds allocated KV capacity")
        }
        if self.prefill.as_ref().is_some_and(|p| {
            p.max_tokens >= tokens
                && p.context >= context
                && p.keys == keys
                && grouped_fallback.is_none_or(|(rows, live)| {
                    p.grouped_fallback
                        .is_some_and(|(r, l)| r >= rows && l >= live)
                })
        }) {
            return Ok(());
        }
        // Capacity growth is a cold boundary. Drop old scratch before allocating
        // replacement storage; published sequence state retains its own handles.
        self.prefill = None;
        let device = &self.model.device;
        let mut owner = PreparedPrefill {
            plan: None,
            cache: VecDeque::new(),
            gdn: (0..self.model.layers.len()).map(|_| None).collect(),
            graph_tokens: None,
            resources: ProgramResources::for_execution(device)?,
            root: ProgramBuffers::new(device),
            layers: ProgramBuffers::regions(device, self.model.layers.len()),
            layer_outputs: self
                .model
                .layers
                .iter()
                .map(|_| {
                    Tensor::zeros(
                        (1, tokens, self.model.embed_tokens.embeddings().dims()[1]),
                        self.model.residual_dtype,
                        device,
                    )
                })
                .collect::<CandleResult<Vec<_>>>()?,
            states: self
                .model
                .layers
                .iter()
                .map(|l| l.new_prefill_state())
                .collect::<CandleResult<Vec<_>>>()?,
            ids: Tensor::zeros(tokens, DType::U32, device)?,
            metadata: Tensor::zeros(2, DType::U32, device)?,
            max_tokens: tokens,
            context,
            grouped_fallback: None,
            keys,
            runs: 0,
        };
        let (planned_rows, planned_live) = if self.model.linear_fused_prefill_attention
            && self.uses_prepared_flashinfer_prefill()
        {
            // Reserve the largest eligible fused workspace; a full grouped
            // matrix is reserved only when an actual grouped span needs it.
            let live = context.min(4096) / 64 * 64;
            let rows = tokens.min(live) / 64 * 64;
            if fused_bf16_prefill_geometry(rows, live) {
                (rows, live)
            } else {
                (tokens, context)
            }
        } else {
            (tokens, context)
        };
        self.build_prefill_plan(
            &mut owner,
            planned_rows,
            planned_live - planned_rows,
            true,
        )?;
        // Native short tails and fixed FlashInfer chunks can use different
        // temporary slots. Reserve both launch shapes before sealing the bank.
        if self.uses_prepared_flashinfer_prefill() && tokens >= 256 {
            self.build_prefill_plan(&mut owner, 255, context - 255, true)?;
            owner.grouped_fallback = Some((255, context));
        }
        if let Some((rows, live)) = grouped_fallback
            && owner
                .grouped_fallback
                .is_none_or(|(r, l)| rows > r || live > l)
        {
            self.build_prefill_plan(&mut owner, rows, live - rows, true)?;
            owner.grouped_fallback = Some((rows, live));
        }
        // A later planning region may grow a shared tensor slot. Live launch
        // lists must bind the bank's final addresses, not an earlier small view.
        owner.plan = None;
        owner.root.borrow_mut().rewind(false);
        for buffers in &owner.layers {
            buffers.borrow_mut().rewind(false);
        }
        self.prefill = Some(Box::new(owner));
        // One cold-boundary receipt identifies the selected serving path without
        // per-chunk logging or numerical/profiler instrumentation.
        if self.trace_graphs {
            eprintln!(
                "tau-models prepared prefill: reserved max_chunk={tokens}; \
                   context_capacity={context}; graph-ready=true"
            );
        }
        Ok(())
    }

    /// FlashInfer's prepared bank also reserves the fixed 256-row geometry.
    /// Startup uses the same rows when checking scratch and score indexing.
    pub(super) fn prepared_prefill_rows(&self, tokens: usize, context: usize) -> usize {
        if self.uses_prepared_flashinfer_prefill() {
            tokens.max(256).min(context)
        } else {
            tokens.min(context)
        }
    }

    /// Executes reserved prefill with the selected graph scope. Input validation,
    /// reservation growth and prefix-plan rebuild precede execution. State seeding
    /// and publication stay explicit around each layer's allocation-free program.
    pub(super) fn forward_reserved_prefill(
        &mut self,
        input: &Tensor,
        offset: usize,
        last: bool,
        mode: CudaGraphMode,
    ) -> CandleResult<Option<Tensor>> {
        if mode.is_enabled() && self.model.device.as_cuda_device()?.is_event_tracking()
        {
            candle::bail!("prefill graph capture requires a private capture device")
        }
        let (batch, tokens) = input.dims2()?;
        if batch != 1
            || tokens <= 1
            || input.dtype() != DType::U32
            || !input.is_contiguous()
            || !input.device().same_device(&self.model.device)
        {
            candle::bail!("prepared prefill requires one packed CUDA U32 token chunk")
        }
        let end = offset.checked_add(tokens).ok_or_else(|| {
            candle::Error::Msg("prepared prefill offset overflow".to_owned())
        })?;
        self.model.validate_prefill_offset(1, tokens, offset)?;
        let context = self
            .model
            .layers
            .iter()
            .filter_map(|l| l.prefill_cache_key(None))
            .map(|k| k.2)
            .min()
            .unwrap_or(end);
        if end > context {
            candle::bail!("prepared prefill exceeds reserved context")
        }
        let reserve = self.prepared_prefill_rows(tokens, context);
        let grouped_fallback = (self.model.linear_fused_prefill_attention
            && self.uses_prepared_flashinfer_prefill()
            && !fused_bf16_prefill_geometry(tokens, end))
        .then_some((tokens, end));
        self.reserve_prefill_buffers(reserve, context, grouped_fallback)?;
        let mut owner = self.prefill.take().unwrap();
        let result = (|| {
            if owner
                .plan
                .as_ref()
                .is_none_or(|p| p.tokens != tokens || p.offset != offset)
            {
                self.build_prefill_plan(&mut owner, tokens, offset, false)?;
            }
            PreparedProgram::copy_now(
                &input.flatten_all()?,
                &owner.ids.narrow(0, 0, tokens)?,
            )?;
            crate::components::write_metadata(
                &owner.metadata,
                [tokens as u32, offset as u32],
            )?;
            let full = mode == CudaGraphMode::Full;
            if full {
                for (index, layer) in self.model.layers.iter_mut().enumerate() {
                    layer.seed_reserved_prefill(owner.states[index].as_ref())?;
                }
                let plan = owner.plan.as_mut().unwrap();
                let execution = plan.complete(Rc::clone(&owner.resources), last);
                let created = capture_warmed(
                    execution,
                    &self.model.device,
                    "full",
                    tokens,
                    offset,
                    self.trace_graphs,
                )?;
                execution.replay()?;
                if self.trace_graphs {
                    self.prefill_graph_stats.forward_graph_captures +=
                        usize::from(created);
                    self.prefill_graph_stats.forward_graph_replays += 1;
                }
                for (index, layer) in self.model.layers.iter_mut().enumerate() {
                    layer.publish_prefill(owner.states[index].as_ref(), end);
                }
            } else {
                let plan = owner.plan.as_ref().unwrap();
                plan.embedding.run()?;
                for (index, layer) in self.model.layers.iter_mut().enumerate() {
                    #[cfg(test)]
                    let _diagnostic_scope =
                        std::env::var_os("TAU_FLASHINFER_MOE_DIAGNOSTIC").map(|_| {
                            crate::test_support::tensor_capture::root_scope(format!(
                                "layer-{index}-"
                            ))
                        });

                    layer.seed_reserved_prefill(owner.states[index].as_ref())?;
                    let attention = layer.prefill_depends_on_prefix();
                    let capture = mode.is_enabled();
                    let mut execution = plan.layers[index].borrow_mut();
                    if capture {
                        let created = capture_warmed(
                            &mut execution,
                            &self.model.device,
                            if attention { "attention" } else { "gdn" },
                            tokens,
                            offset,
                            self.trace_graphs,
                        )?;
                        execution.replay()?;
                        if self.trace_graphs {
                            if attention {
                                self.prefill_graph_stats
                                    .attention_layer_graph_captures +=
                                    usize::from(created);
                                self.prefill_graph_stats
                                    .attention_layer_graph_replays += 1;
                            } else {
                                self.prefill_graph_stats.gdn_layer_graph_captures +=
                                    usize::from(created);
                                self.prefill_graph_stats.gdn_layer_graph_replays += 1;
                            }
                        }
                    } else {
                        execution.run()?;
                    }
                    layer.publish_prefill(owner.states[index].as_ref(), end);
                }
                plan.finish.run()?;
                if last {
                    plan.head.run()?;
                }
            }
            #[cfg(test)]
            for (index, output) in
                owner.plan.as_ref().unwrap().outputs.iter().enumerate()
            {
                let _scope = crate::test_support::tensor_capture::root_scope(format!(
                    "layer-{index}-"
                ));
                crate::test_support::tensor_capture::tensor("hidden", output);
            }
            if self.trace_graphs {
                owner.runs += 1;
            }
            Ok(last.then(|| owner.plan.as_ref().unwrap().logits.clone()))
        })();
        self.prefill = Some(owner);
        result
    }

    /// Executes the same reserved prefill program without recording/replaying
    /// graphs, so correctness gates can isolate graph mechanics from preparation.
    #[cfg(test)]
    pub(crate) fn forward_prepared_prefill(
        &mut self,
        input: &Tensor,
        offset: usize,
        last: bool,
    ) -> CandleResult<Option<Tensor>> {
        self.forward_reserved_prefill(input, offset, last, CudaGraphMode::None)
    }

    /// Reports reserved tensor storage and actual prefill execution to gates.
    /// Opaque native scratch is excluded from this subtotal, not from VRAM reports.
    #[cfg(test)]
    pub(crate) fn prepared_prefill_info(
        &self,
    ) -> Option<(usize, usize, Vec<candle::TensorId>)> {
        self.prefill.as_ref().map(|p| {
            let mut bytes = p.root.borrow().tensor_bytes();
            let mut ids = p.root.borrow().identities();
            let mut banks = std::collections::HashSet::new();
            banks.insert(p.root.borrow().bank_id());
            for pool in &p.layers {
                if banks.insert(pool.borrow().bank_id()) {
                    bytes += pool.borrow().tensor_bytes();
                    ids.extend(pool.borrow().identities());
                }
            }
            bytes += p
                .layer_outputs
                .iter()
                .map(|t| t.elem_count() * 2)
                .sum::<usize>();
            ids.extend(p.layer_outputs.iter().map(Tensor::id));
            ids.extend([p.ids.id(), p.metadata.id()]);
            (p.runs, bytes, ids)
        })
    }

    /// Inspects warmed launch lists without retaining/replaying a prefill graph.
    /// The unused head can be warmed safely: it reads completed normalized
    /// activations and changes no KV/GDN state. Capturing only records GPU work.
    #[cfg(test)]
    pub(crate) fn prepared_prefill_allocation_nodes(&self) -> CandleResult<Vec<usize>> {
        let owner = self.prefill.as_ref().expect("prefill reservation");
        let plan = owner.plan.as_ref().expect("live prefill plan");
        plan.head.run()?;
        self.model.device.synchronize()?;
        let mut nodes = Vec::new();
        for program in [&plan.embedding, &plan.finish, &plan.head] {
            // SAFETY: No work is replayed, and the model retains all buffers.
            let graph = unsafe {
                crate::components::CapturedGraph::capture(&self.model.device, || {
                    program.run()
                })
            }?;
            nodes.push(graph.allocation_nodes()?);
        }
        for execution in &plan.layers {
            nodes.push(execution.borrow().allocation_nodes()?);
        }
        Ok(nodes)
    }
}
