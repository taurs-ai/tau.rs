//! Shared CUDA graph, tensor preparation, and operator support.
//! Component-local CUDA modules own their projection, activation, and norm launches.

pub(crate) mod program;
// The low-level primitive is exercised by capture tests until model integration.
#[allow(dead_code)]
pub(crate) mod graph;
