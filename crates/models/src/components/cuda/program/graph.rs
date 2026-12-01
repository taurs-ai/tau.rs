//! Capture lifetime for an already prepared operation list. Architecture owners
//! still warm, restore state, update metadata and publish logical cache lengths.

use super::PreparedProgram;
use crate::components::CapturedGraph;
use candle::Result;
use std::rc::Rc;

type Operation = Box<dyn FnMut() -> Result<()>>;

/// One sealed GPU operation list together with its optional captured CUDA graph.
/// Layer-decode, full-decode and prefill owners use this unit so GPU nodes cannot
/// outlive the operations, weights, tensor slots or library workspace they reference.
///
/// new retains a program without executing it. run enqueues its raw operations for
/// warmup or uncaptured execution; ensure_capture records a warmed program once and
/// rejects allocation/free nodes. replay launches the retained graph, while append_to
/// contributes raw operations to a larger recording without nested replays.
///
/// Architecture owners stage current inputs, preserve incoming state during warmup and
/// publish cache lengths after successful execution. Values are recomputed on every
/// step despite fixed addresses. Teardown destroys/waits on the graph before releasing
/// the program; readiness and allocation inspection methods support lifecycle gates.
pub(crate) struct PreparedExecution {
    graph: Option<CapturedGraph<Operation>>,
    program: Rc<PreparedProgram>,
}

impl std::fmt::Debug for PreparedExecution {
    /// Exposes readiness without dumping launch closures or native handles.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedExecution")
            .field("captured", &self.is_captured())
            .finish_non_exhaustive()
    }
}

impl PreparedExecution {
    /// Appends raw recorded operations to a larger program. This records their
    /// GPU nodes directly during capture; it never nests a graph replay.
    pub(crate) fn append_to(&self, target: &mut PreparedProgram) {
        let program = Rc::clone(&self.program);
        target.has_decode_fork |= program.has_decode_fork;
        target.push(Box::new(move || program.run()));
    }

    /// Retains a sealed program without executing or publishing a model step.
    /// Architecture owners warm it and preserve incoming state before capture.
    pub fn new(program: PreparedProgram) -> Self {
        Self {
            graph: None,
            program: Rc::new(program),
        }
    }

    /// Queues retained operations without capture for cold warm-up, graph-disabled
    /// execution and correctness controls. State publication stays with the caller.
    pub fn run(&self) -> Result<()> {
        self.program.run()
    }

    /// Records a warmed program once, rejecting graph allocation/free nodes.
    /// The caller serializes all graph/input/state use on the private stream.
    pub fn ensure_capture(&mut self) -> Result<bool> {
        if self.is_captured() {
            return Ok(false);
        }
        let program = Rc::clone(&self.program);
        let operation: Operation = Box::new(move || program.run());
        // SAFETY: The program owns all weights, slots, and state. It joins any
        // auxiliary fork before restaging or publishing model state. Metadata,
        // replay, and teardown otherwise remain ordered on the main stream.
        let mut graph =
            unsafe { CapturedGraph::capture(self.program.device(), operation) }?;
        if self.program.has_decode_fork {
            graph.synchronize_context_on_drop();
        }
        if graph.allocation_nodes()? != 0 {
            candle::bail!("prepared program captured allocation/free nodes")
        }
        self.graph = Some(graph);
        Ok(true)
    }

    /// Launches recorded work; calling it before successful capture is an error.
    pub fn replay(&mut self) -> Result<()> {
        self.graph
            .as_mut()
            .ok_or_else(|| {
                candle::Error::Msg("prepared graph has not been captured".to_owned())
            })?
            .replay()
    }

    /// Lets owners report actual capture state without inferring it from policy.
    pub fn is_captured(&self) -> bool {
        self.graph.is_some()
    }

    /// Reports the actual program's library owner, not a caller's resource handle.
    /// Layer-depth gates use this to detect accidental per-program workspaces.
    #[cfg(test)]
    pub(crate) fn blas_identity(&self) -> Option<usize> {
        self.program.resources.blas_identity()
    }

    /// Verifies capture readiness without replaying or advancing model state.
    #[cfg(test)]
    pub(crate) fn allocation_nodes(&self) -> Result<usize> {
        if let Some(graph) = &self.graph {
            return graph.allocation_nodes();
        }
        // SAFETY: Same retained program/stream contract as ensure_capture; this
        // temporary graph is inspected and destroyed before its borrow expires.
        let graph = unsafe {
            CapturedGraph::capture(self.program.device(), || self.program.run())
        }?;
        graph.allocation_nodes()
    }
}
