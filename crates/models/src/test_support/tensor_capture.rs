//! Test-only observations of the operators actually used by a feed-forward call.
//!
//! Production builds contain none of these callbacks. Tensor handles retain the
//! observed outputs until readback; tests separately verify observation does not
//! change the call's output. Host routing metadata is copied without GPU work.

use candle::Tensor;
use std::{cell::RefCell, collections::BTreeMap, rc::Rc};

#[derive(Clone)]
pub(crate) enum Value {
    Tensor(Tensor),
    Host { shape: Vec<usize>, values: Vec<f32> },
}

/// Thread-local observation state for one diagnostic forward. begin/finish own
/// its lifetime; scope guards qualify names by layer/component, tensor retains
/// selected boundaries and snapshot freezes graph scratch before another replay.
/// Optional filters bound trained prefill/decode captures without changing execution.
struct Capture {
    values: BTreeMap<String, Value>,
    root_prefix: String,
    prefix: String,
    router_override: Option<Tensor>,
    enabled: bool,
    layer_outputs_only: bool,
    projection_inputs_only: bool,
    projection_count: usize,
    projection_layer_prefixes: Option<Vec<String>>,
    selected: Option<Vec<String>>,
    overrides: BTreeMap<String, Tensor>,
    deferred: BTreeMap<String, Rc<dyn Fn() -> BTreeMap<String, Value>>>,
}

thread_local! {
    static ACTIVE: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

/// Starts one isolated observation; nested captures would mix unrelated calls.
pub(crate) fn begin(router_override: Option<Tensor>) {
    ACTIVE.with_borrow_mut(|active| {
        assert!(active.is_none(), "nested tensor capture");
        *active = Some(Capture {
            router_override,
            values: BTreeMap::new(),
            root_prefix: String::new(),
            prefix: String::new(),
            enabled: true,
            layer_outputs_only: false,
            projection_inputs_only: false,
            projection_count: 0,
            projection_layer_prefixes: None,
            selected: None,
            overrides: BTreeMap::new(),
            deferred: BTreeMap::new(),
        });
    });
}

/// Restricts tensor observations to exact layer-qualified names. Large trained
/// prefill diagnostics use this to retain selected attention boundaries without
/// keeping every projection and expert temporary alive through a whole forward.
pub(crate) fn begin_selected(names: Vec<String>) {
    begin(None);
    ACTIVE.with_borrow_mut(|active| active.as_mut().unwrap().selected = Some(names));
}

/// Observes only common prepared FP8 projections on explicit decode captures.
/// Builders register stable input/weight/scale/output slots; snapshot reads them
/// after replay. Ordinary model observers and production builds do no such work.
pub(crate) fn begin_projections() {
    begin_selected(Vec::new());
    ACTIVE.with_borrow_mut(|active| {
        active.as_mut().unwrap().projection_inputs_only = true;
    });
}

/// Bounds trained operand exports to selected decoder layers. The full model
/// still executes; only eligible readers retain weights/slots for snapshot.
/// Large-model decode and eager-prefill probes share the same observer/exporter.
pub(crate) fn begin_projection_layers(layers: &[usize]) {
    begin_projections();
    ACTIVE.with_borrow_mut(|active| {
        active.as_mut().unwrap().projection_layer_prefixes = Some(
            layers
                .iter()
                .map(|layer| format!("layer-{layer}-"))
                .collect(),
        );
    });
}

/// Retains the exact operands and BF16 destination of one common FP8 projection.
/// Prepared decode calls this while constructing its program. Unique ordinals
/// distinguish equal-shaped Q/K/V or successive layers without reading clocks
/// or tensors during capture/replay; snapshot owns CPU bytes before slot reuse.
pub(crate) fn projection(
    input: &Tensor,
    weight: &Tensor,
    scales: &Tensor,
    output: &Tensor,
) {
    ACTIVE.with_borrow_mut(|active| {
        let Some(capture) = active
            .as_mut()
            .filter(|c| c.enabled && c.projection_inputs_only)
        else {
            return;
        };
        let prefix = format!(
            "{}{}fp8-projection-{:03}",
            capture.root_prefix, capture.prefix, capture.projection_count
        );
        capture.projection_count += 1;
        if capture
            .projection_layer_prefixes
            .as_ref()
            .is_some_and(|layers| !layers.iter().any(|layer| prefix.starts_with(layer)))
        {
            return;
        }
        let tensors = BTreeMap::from([
            ("input".to_owned(), Value::Tensor(input.clone())),
            ("weight".to_owned(), Value::Tensor(weight.clone())),
            ("weight_scale".to_owned(), Value::Tensor(scales.clone())),
            ("output".to_owned(), Value::Tensor(output.clone())),
        ]);
        capture
            .selected
            .as_mut()
            .unwrap()
            .extend(tensors.keys().map(|name| format!("{prefix}-{name}")));
        assert!(
            capture
                .deferred
                .insert(prefix, Rc::new(move || tensors.clone()))
                .is_none()
        );
    });
}

/// Observes completed decoder layers with immediate CPU ownership. Prepared
/// prefill can reuse layer scratch, so keeping GPU aliases until model return
/// would observe overwritten values. Other operator observations are skipped.
pub(crate) fn begin_layers() {
    begin(None);
    ACTIVE.with_borrow_mut(|active| {
        active.as_mut().unwrap().layer_outputs_only = true;
    });
}

/// Registers scratch readback during program construction without reading it
/// inside graph capture. Snapshot callers evaluate it after the selected replay.
pub(crate) fn defer(name: &str, read: impl Fn() -> BTreeMap<String, Value> + 'static) {
    ACTIVE.with_borrow_mut(|active| {
        if let Some(capture) = active
            .as_mut()
            .filter(|capture| capture.enabled && !capture.layer_outputs_only)
        {
            let key = format!("{}{}{name}", capture.root_prefix, capture.prefix);
            assert!(capture.deferred.insert(key, Rc::new(read)).is_none());
        }
    });
}

/// Owns CPU copies of the current graph slots and deferred scratch before another
/// replay can overwrite them. Registration remains active for later snapshots.
pub(crate) fn snapshot() -> BTreeMap<String, Value> {
    let (mut values, deferred, selected) = ACTIVE.with_borrow(|active| {
        let capture = active.as_ref().expect("capture not active");
        (
            capture.values.clone(),
            capture.deferred.clone(),
            capture.selected.clone(),
        )
    });
    // A selected decode observation keeps readers registered across replays,
    // but only freezes requested layer/component values. Other graph scratch
    // can be large and need not be read to qualify these attention boundaries.
    if let Some(names) = &selected {
        values.retain(|name, _| names.contains(name));
    }
    for (prefix, read) in deferred {
        if selected.as_ref().is_some_and(|names| {
            !names
                .iter()
                .any(|name| name.starts_with(&format!("{prefix}-")))
        }) {
            continue;
        }
        for (name, value) in read() {
            let name = format!("{prefix}-{name}");
            if selected.as_ref().is_none_or(|names| names.contains(&name)) {
                assert!(values.insert(name, value).is_none());
            }
        }
    }
    for value in values.values_mut() {
        if let Value::Tensor(tensor) = value {
            *tensor = tensor
                .to_device(&candle::Device::Cpu)
                .unwrap()
                .copy()
                .unwrap();
        }
    }
    values
}

/// Returns registered tensor/host handles and clears state. Call `snapshot`
/// first when deferred scratch or CPU-owned values are needed; `finish` itself
/// performs no device readback and does not evaluate deferred readers.
pub(crate) fn finish() -> BTreeMap<String, Value> {
    ACTIVE.with_borrow_mut(|active| active.take().expect("capture not active").values)
}

/// Replaces one explicitly named operator output in a diagnostic forward.
/// Layer-qualified names keep a counterfactual isolated to its intended stage;
/// this mechanism is test-only and does not select serving arithmetic.
pub(crate) fn override_tensor(name: String, value: Tensor) {
    ACTIVE.with_borrow_mut(|active| {
        assert!(
            active
                .as_mut()
                .expect("capture not active")
                .overrides
                .insert(name, value)
                .is_none()
        );
    });
}

/// Applies a diagnostic replacement after the original operator has run. The
/// ordinary computation/state update is retained, allowing one boundary's
/// downstream effect to be isolated without changing production dispatch.
pub(crate) fn substitute(name: &str, actual: Tensor) -> Tensor {
    ACTIVE.with_borrow(|active| {
        let Some(capture) = active else { return actual };
        let key = format!("{}{}{name}", capture.root_prefix, capture.prefix);
        let Some(value) = capture.overrides.get(&key) else {
            return actual;
        };
        assert_eq!(value.shape(), actual.shape());
        assert_eq!(value.dtype(), actual.dtype());
        assert!(value.device().same_device(actual.device()));
        value.clone()
    })
}

/// Substitutes explicit router scores only in controlled validation fixtures.
pub(crate) fn router_logits(projected: Tensor) -> Tensor {
    ACTIVE.with_borrow(|active| {
        active
            .as_ref()
            .and_then(|capture| capture.router_override.clone())
            .unwrap_or(projected)
    })
}

/// Retains a tensor at its actual operator boundary, without evaluating it again.
pub(crate) fn tensor(name: &str, value: &Tensor) {
    ACTIVE.with_borrow_mut(|active| {
        if let Some(capture) = active.as_mut().filter(|capture| capture.enabled) {
            if capture.layer_outputs_only && name != "hidden" {
                return;
            }
            let key = format!("{}{}{name}", capture.root_prefix, capture.prefix);
            if capture
                .selected
                .as_ref()
                .is_some_and(|names| !names.contains(&key))
            {
                return;
            }
            let value = if capture.layer_outputs_only {
                value
                    .to_device(&candle::Device::Cpu)
                    .unwrap()
                    .copy()
                    .unwrap()
            } else {
                value.clone()
            };
            assert!(capture.values.insert(key, Value::Tensor(value)).is_none());
        }
    });
}

/// Inserts an eager-only sample before a prepared prefill slot can be reused.
/// The correctness-history probe selects the layer and mirrors its execution
/// scope when the sample runs. CPU ownership keeps later scratch writes out.
pub(crate) fn eager_prefill_stage(
    program: &mut crate::components::PreparedProgram,
    name: &'static str,
    value: &Tensor,
) {
    if std::env::var_os("TAU_CORRECTNESS_PREFILL_STAGES").is_none() {
        return;
    }
    let selected = ACTIVE.with_borrow(|active| {
        active
            .as_ref()
            .filter(|capture| capture.enabled)
            .is_some_and(|capture| {
                let key = format!("{}{}{name}", capture.root_prefix, capture.prefix);
                capture
                    .selected
                    .as_ref()
                    .is_some_and(|names| names.contains(&key))
            })
    });
    if selected {
        let value = value.clone();
        program.push(Box::new(move || {
            tensor(name, &value.to_device(&candle::Device::Cpu)?.copy()?);
            Ok(())
        }));
    }
}

/// Stores routing/group metadata which the current fallback already owns on CPU.
pub(crate) fn host(name: &str, shape: Vec<usize>, values: Vec<f32>) {
    ACTIVE.with_borrow_mut(|active| {
        if let Some(capture) = active
            .as_mut()
            .filter(|capture| capture.enabled && !capture.layer_outputs_only)
        {
            let key = format!("{}{}{name}", capture.root_prefix, capture.prefix);
            assert!(
                capture
                    .values
                    .insert(key, Value::Host { shape, values })
                    .is_none()
            );
        }
    });
}

/// Appends one device execution receipt while retaining its dynamic row count.
/// Precision-aware projections use this only during explicit model observations.
pub(crate) fn append_row(name: &str, row: &[f32]) {
    ACTIVE.with_borrow_mut(|active| {
        if let Some(capture) = active.as_mut().filter(|capture| capture.enabled) {
            let entry = capture
                .values
                .entry(format!("{}{}{name}", capture.root_prefix, capture.prefix))
                .or_insert_with(|| Value::Host {
                    shape: vec![0, row.len()],
                    values: Vec::new(),
                });
            let Value::Host { shape, values } = entry else {
                panic!("receipt capture type changed")
            };
            assert_eq!(shape[1], row.len());
            shape[0] += 1;
            values.extend_from_slice(row);
        }
    });
}

/// Appends values in the actual operator's iteration order, preserving route rank.
pub(crate) fn append_host(name: &str, shape: Vec<usize>, value: f32) {
    ACTIVE.with_borrow_mut(|active| {
        if let Some(capture) = active.as_mut().filter(|capture| capture.enabled) {
            let entry = capture
                .values
                .entry(format!("{}{}{name}", capture.root_prefix, capture.prefix))
                .or_insert_with(|| Value::Host {
                    shape,
                    values: Vec::new(),
                });
            let Value::Host { values, .. } = entry else {
                panic!("host capture type changed")
            };
            values.push(value);
        }
    });
}

/// Reports whether observers should collect optional, potentially costly metadata.
pub(crate) fn active() -> bool {
    ACTIVE.with_borrow(|active| {
        active
            .as_ref()
            .is_some_and(|capture| capture.enabled && !capture.layer_outputs_only)
    })
}

/// Disables observation while retaining a controlled routing fixture for replay.
pub(crate) fn pause() {
    ACTIVE.with_borrow_mut(|active| {
        active.as_mut().expect("capture not active").enabled = false
    });
}

pub(crate) struct Scope(String);

pub(crate) struct RootScope(String);

/// Keeps a decoder-layer label outside component-local scopes. Whole-model
/// diagnostics use this so identically named shared/expert stages in successive
/// layers remain distinct; standalone operator captures keep their usual names.
pub(crate) fn root_scope(prefix: String) -> RootScope {
    RootScope(ACTIVE.with_borrow_mut(|active| {
        active
            .as_mut()
            .map(|capture| std::mem::replace(&mut capture.root_prefix, prefix))
            .unwrap_or_default()
    }))
}

impl Drop for RootScope {
    fn drop(&mut self) {
        ACTIVE.with_borrow_mut(|active| {
            if let Some(capture) = active {
                capture.root_prefix = self.0.clone();
            }
        });
    }
}

/// Labels nested dense MLP operations with their expert or shared-branch owner.
pub(crate) fn scope(prefix: String) -> Scope {
    Scope(ACTIVE.with_borrow_mut(|active| {
        active
            .as_mut()
            .map(|capture| std::mem::replace(&mut capture.prefix, prefix))
            .unwrap_or_default()
    }))
}

impl Drop for Scope {
    /// Restores the caller's label even when an observed operator returns an error.
    fn drop(&mut self) {
        ACTIVE.with_borrow_mut(|active| {
            if let Some(capture) = active {
                capture.prefix = self.0.clone();
            }
        });
    }
}

/// Writes observed values through the existing safetensors container. Family
/// diagnostics share this exporter; capture hooks remain absent in production.
pub(crate) fn save(
    path: &std::path::Path,
    values: BTreeMap<String, Value>,
) -> candle::Result<()> {
    let tensors = values
        .into_iter()
        .map(|(name, value)| {
            let tensor = match value {
                Value::Tensor(tensor) => tensor,
                Value::Host { shape, values } => {
                    Tensor::from_vec(values, shape, &candle::Device::Cpu)?
                }
            };
            Ok((name, tensor))
        })
        .collect::<candle::Result<std::collections::HashMap<_, _>>>()?;
    candle::safetensors::save(&tensors, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_filters_skip_unselected_layers_and_keep_global_ordinals() {
        let value = Tensor::new(&[[1f32]], &candle::Device::Cpu).unwrap();
        for root in [true, false] {
            begin_projection_layers(&[2]);
            for layer in [0, 2] {
                if root {
                    let _scope = root_scope(format!("layer-{layer}-"));
                    projection(&value, &value, &value, &value);
                } else {
                    let _scope = scope(format!("layer-{layer}-"));
                    projection(&value, &value, &value, &value);
                }
            }
            let saved = snapshot();
            assert_eq!(saved.len(), 4);
            assert!(
                saved
                    .keys()
                    .all(|key| key.starts_with("layer-2-fp8-projection-001-"))
            );
            finish();
        }
    }

    #[test]
    fn projection_snapshots_read_current_slots_and_skip_unselected_readers() {
        let device = &candle::Device::Cpu;
        let input = candle::Var::zeros((1, 2), candle::DType::F32, device).unwrap();
        let weight = Tensor::new(&[[3f32, 4.]], device).unwrap();
        let scales = Tensor::new(&[[1f32]], device).unwrap();
        let output = Tensor::new(&[[7f32]], device).unwrap();
        begin_projections();
        defer("unrelated", || panic!("unselected reader must not run"));
        projection(&input, &weight, &scales, &output);
        for expected in [0f32, 9.] {
            input
                .set(&Tensor::full(expected, (1, 2), device).unwrap())
                .unwrap();
            let saved = snapshot();
            assert_eq!(saved.len(), 4);
            let Value::Tensor(value) = &saved["fp8-projection-000-input"] else {
                panic!("projection input must be a tensor")
            };
            assert_eq!(value.to_vec2::<f32>().unwrap(), [[expected; 2]]);
        }
        finish();
    }

    #[test]
    fn selected_snapshots_skip_unrequested_deferred_readbacks() {
        begin_selected(vec!["target-kept".to_owned()]);
        defer("unrelated", || panic!("unselected reader must not run"));
        defer("target", || {
            BTreeMap::from([
                (
                    "kept".to_owned(),
                    Value::Host {
                        shape: vec![1],
                        values: vec![7.],
                    },
                ),
                (
                    "other".to_owned(),
                    Value::Host {
                        shape: vec![1],
                        values: vec![9.],
                    },
                ),
            ])
        });
        for _ in 0..2 {
            let values = snapshot();
            assert_eq!(values.keys().collect::<Vec<_>>(), ["target-kept"]);
        }
        finish();
    }

    #[test]
    fn selected_boundaries_keep_exact_layer_names_only() {
        begin_selected(vec!["layer-3-attention-query".to_owned()]);
        let value = Tensor::new(&[1f32], &candle::Device::Cpu).unwrap();
        for layer in [0, 3, 7] {
            let _scope = root_scope(format!("layer-{layer}-"));
            tensor("attention-query", &value);
            tensor("attention-value", &value);
        }
        let values = finish();
        assert_eq!(
            values.keys().collect::<Vec<_>>(),
            vec!["layer-3-attention-query"]
        );
    }

    #[test]
    fn snapshots_freeze_deferred_values_before_the_next_replay() {
        let slot = candle::Var::from_tensor(
            &Tensor::new(&[1f32], &candle::Device::Cpu).unwrap(),
        )
        .unwrap();
        begin(None);
        tensor("input", &slot.as_detached_tensor());
        let read_slot = slot.clone();
        defer("scratch", move || {
            BTreeMap::from([(
                "output".to_owned(),
                Value::Tensor(read_slot.as_detached_tensor()),
            )])
        });
        let first = snapshot();
        slot.set(&Tensor::new(&[2f32], &candle::Device::Cpu).unwrap())
            .unwrap();
        let second = snapshot();
        finish();
        for (values, expected) in [(first, 1.), (second, 2.)] {
            for name in ["input", "scratch-output"] {
                let Value::Tensor(value) = &values[name] else {
                    panic!("tensor expected")
                };
                assert_eq!(value.to_vec1::<f32>().unwrap(), [expected]);
            }
        }
    }

    #[test]
    fn substitution_is_layer_scoped_and_survives_observer_pause() {
        let original = Tensor::new(&[1f32], &candle::Device::Cpu).unwrap();
        let replacement = Tensor::new(&[2f32], &candle::Device::Cpu).unwrap();
        begin(None);
        override_tensor("layer-0-output".to_owned(), replacement.clone());
        pause();
        for layer in 0..2 {
            let _scope = root_scope(format!("layer-{layer}-"));
            let value = substitute("output", original.clone());
            assert_eq!(
                value.to_vec1::<f32>().unwrap(),
                if layer == 0 { vec![2.] } else { vec![1.] }
            );
        }
        assert!(finish().is_empty());
        assert_eq!(substitute("output", original.clone()).id(), original.id());
    }

    #[test]
    fn layer_labels_survive_component_scope_changes() {
        begin(None);
        for layer in 0..2 {
            let _layer = root_scope(format!("layer-{layer}-"));
            {
                let _component = scope("shared-".to_owned());
                host("output", vec![1], vec![layer as f32]);
            }
            host("output", vec![1], vec![layer as f32]);
        }
        host("output", vec![1], vec![2.]);
        let observed = finish();
        assert_eq!(
            observed.keys().map(String::as_str).collect::<Vec<_>>(),
            [
                "layer-0-output",
                "layer-0-shared-output",
                "layer-1-output",
                "layer-1-shared-output",
                "output"
            ]
        );
    }
}
