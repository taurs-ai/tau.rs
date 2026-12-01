//! Bounded prefix plans and raw-program composition. Activation/native scratch
//! is shared by serialized executions; each plan owns immutable layout words.

use super::*;

/// Warms only a cold execution, then records/instantiates it on the owning
/// stream. State inputs remain authoritative until the caller's real replay.
/// Capture diagnostics exclude warm-up and never read a clock on hot replay.
pub(super) fn capture_warmed(
    execution: &mut PreparedExecution,
    device: &Device,
    scope: &str,
    tokens: usize,
    offset: usize,
    tracing: bool,
) -> CandleResult<bool> {
    if execution.is_captured() {
        return Ok(false);
    }
    execution.run()?;
    device.synchronize()?;
    let started = tracing.then(std::time::Instant::now);
    let created = execution.ensure_capture()?;
    if let Some(started) = started {
        eprintln!(
            "tau-models prepared prefill graph: scope={scope}; chunk={tokens}; \
               offset={offset}; capture_us={:.3}",
            started.elapsed().as_secs_f64() * 1e6
        );
    }
    Ok(created)
}

/// One exact chunk-length/prefix geometry retained by PreparedPrefill. It owns the
/// embedding/mask, decoder, final-norm and optional head operation lists, output views
/// and immutable layout metadata. Attention geometry belongs to this prefix; compatible
/// GDN executions can be shared across plans.
///
/// Layer mode uses the retained layer executions independently. complete lazily
/// composes raw operations into a whole-chunk execution, with separate final/non-final
/// variants so only the final chunk evaluates the vocabulary head. It bypasses existing
/// layer graphs during recording. The parent model stages inputs and publishes KV/GDN
/// state around execution; this plan owns neither sampling nor request scheduling.
pub(super) struct Plan {
    pub(super) embedding: Rc<PreparedProgram>,
    pub(super) layers: Vec<Rc<RefCell<PreparedExecution>>>,
    pub(super) outputs: Vec<Tensor>,
    pub(super) finish: Rc<PreparedProgram>,
    pub(super) head: Rc<PreparedProgram>,
    pub(super) full: [Option<PreparedExecution>; 2],
    pub(super) logits: Tensor,
    pub(super) tokens: usize,
    pub(super) offset: usize,
}

impl Plan {
    /// Composes raw operation lists into one graph recording. Existing layer
    /// graphs are bypassed; recorded nodes are never nested replay launches.
    pub(super) fn complete(
        &mut self,
        resources: Rc<ProgramResources>,
        last: bool,
    ) -> &mut PreparedExecution {
        let index = usize::from(last);
        self.full[index].get_or_insert_with(|| {
            let mut program = PreparedProgram::with_resources(resources);
            let embedding = Rc::clone(&self.embedding);
            program.push(Box::new(move || embedding.run()));
            for layer in &self.layers {
                layer.borrow().append_to(&mut program);
            }
            let finish = Rc::clone(&self.finish);
            program.push(Box::new(move || finish.run()));
            if last {
                let head = Rc::clone(&self.head);
                program.push(Box::new(move || head.run()));
            }
            PreparedExecution::new(program)
        })
    }
}

impl<F: GraphFeedForward> HybridCausalLm<F> {
    /// Records maximum geometry for reservation, or selects/builds a bounded
    /// live-prefix plan. Tensor views and parameters preserve eager shapes;
    /// attention plans retain their layouts while GDN reuses one chunk program.
    pub(super) fn build_prefill_plan(
        &self,
        owner: &mut PreparedPrefill,
        tokens: usize,
        offset: usize,
        planning: bool,
    ) -> CandleResult<()> {
        if !planning {
            if owner.graph_tokens != Some(tokens) {
                if !self.uses_prepared_flashinfer_prefill() {
                    owner.plan = None;
                    owner.cache.clear();
                }
                for slot in &mut owner.gdn {
                    *slot = None;
                }
                owner.graph_tokens = Some(tokens);
            }
            if let Some(previous) = owner.plan.take() {
                owner.cache.push_back(previous);
            }
            if let Some(index) = owner
                .cache
                .iter()
                .position(|p| p.tokens == tokens && p.offset == offset)
            {
                let plan = owner.cache.remove(index).unwrap();
                for (index, layer) in self.model.layers.iter().enumerate() {
                    if !layer.prefill_depends_on_prefix() {
                        owner.gdn[index] = Some(Rc::clone(&plan.layers[index]));
                    }
                }
                owner.plan = Some(plan);
                return Ok(());
            }
            while owner.cache.len() >= MAX_PREFIX_PLANS {
                owner.cache.pop_front();
            }
        }
        owner.root.borrow_mut().rewind(planning);
        for buffers in &owner.layers {
            buffers.borrow_mut().rewind(planning);
        }
        let resources = Rc::clone(&owner.resources);
        let mut embedding = PreparedProgram::with_buffers(
            Rc::clone(&resources),
            Rc::clone(&owner.root),
        );
        let ids = owner.ids.narrow(0, 0, tokens)?;
        let mut hidden = embedding.embed(&ids, self.model.embed_tokens.embeddings())?;
        if hidden.dtype() != self.model.residual_dtype {
            hidden = embedding.cast(&hidden, self.model.residual_dtype)?;
        }
        let mask = embedding.causal_mask(&owner.metadata, tokens, offset + tokens)?;
        let mut layers = Vec::new();
        let mut outputs = Vec::new();
        for (index, layer) in self.model.layers.iter().enumerate() {
            #[cfg(test)]
            let _diagnostic_scope = if !planning
                && std::env::var_os("TAU_FLASHINFER_MOE_DIAGNOSTIC").is_some()
            {
                Some(crate::test_support::tensor_capture::root_scope(format!(
                    "layer-{index}-"
                )))
            } else {
                None
            };
            let stable = owner.layer_outputs[index].narrow(1, 0, tokens)?;
            if !planning
                && !layer.prefill_depends_on_prefix()
                && let Some(execution) = &owner.gdn[index]
            {
                hidden = stable;
                outputs.push(hidden.clone());
                layers.push(Rc::clone(execution));
                continue;
            }
            let mut program = PreparedProgram::with_buffers(
                Rc::clone(&resources),
                Rc::clone(&owner.layers[index]),
            );
            hidden = layer.prepare_prefill_program(
                &mut program,
                &hidden,
                &mask,
                offset,
                owner.states[index].as_ref(),
                self.uses_prepared_flashinfer_prefill(),
            ).map_err(|error| candle::Error::Msg(format!(
                "prefill plan layer {index} ({tokens} rows, prefix {offset}, planning={planning}): {error}"
            )))?;
            program.copy_into(&hidden, &stable)?;
            hidden = stable;
            if !planning {
                let execution = Rc::new(RefCell::new(PreparedExecution::new(program)));
                if !layer.prefill_depends_on_prefix() {
                    owner.gdn[index] = Some(Rc::clone(&execution));
                }
                outputs.push(hidden.clone());
                layers.push(execution);
            }
        }
        let mut finish = PreparedProgram::with_buffers(
            Rc::clone(&resources),
            Rc::clone(&owner.root),
        );
        let normalized = if hidden.dtype() == self.model.dtype {
            self.model.norm.prepare_prefill(&mut finish, &hidden)?
        } else {
            self.model
                .norm
                .prepare_fp32_residual_norm(&mut finish, &hidden, None)?
                .1
        };
        let mut head = PreparedProgram::with_buffers(resources, Rc::clone(&owner.root));
        let logits =
            head.linear(&normalized.narrow(1, tokens - 1, 1)?, &self.lm_head)?;
        if planning {
            return Ok(());
        }
        owner.plan = Some(Plan {
            embedding: Rc::new(embedding),
            layers,
            outputs,
            finish: Rc::new(finish),
            head: Rc::new(head),
            full: [None, None],
            logits,
            tokens,
            offset,
        });
        Ok(())
    }
}
