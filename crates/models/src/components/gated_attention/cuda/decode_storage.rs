//! Retained BF16-storage decode attention with explicit workspace and launch policy.
//! Measured execution and test controls share native binding/lifetimes. Diagnostic
//! selectors/readback slots exist only in tests; model-state publication remains
//! outside this owner.

use super::super::capacity::fused_decode_context_limit;
use super::decode::validate_geometry;
use crate::components::cuda::program::{PreparedProgram, error};
use candle::{DType, Result, Tensor};
#[cfg(test)]
use std::{cell::Cell, collections::BTreeMap};
use tau_cuda_kernels::{
    DecodeAttentionExecution as Mode, DecodeAttentionProfile as Profile,
    DecodeAttentionStorage,
};

#[cfg(test)]
thread_local! {
    static SELECTED: Cell<Option<Mode>> = const { Cell::new(None) };
    static PROFILE: Cell<Profile> = const { Cell::new(Profile::serial()) };
}

/// Test-thread selection retained while a model builds its decode programs.
/// from_environment opts an ignored model gate into a control before preparation;
/// new also supports isolated tests. Drop restores the previous selection even
/// during a panic. No CLI option, model weight policy or production lookup uses it.
#[cfg(test)]
pub(crate) struct AttentionControlScope {
    previous_mode: Option<Mode>,
    previous_profile: Profile,
}

#[cfg(test)]
impl AttentionControlScope {
    /// Selects only subsequent program construction; existing graphs are unchanged.
    pub(crate) fn new(mode: Mode) -> Self {
        Self::with_profile(mode, Profile::default())
    }

    /// Selects exact development geometry while retaining prior test-thread state.
    pub(crate) fn with_profile(mode: Mode, profile: Profile) -> Self {
        Self {
            previous_mode: SELECTED.with(|s| s.replace(Some(mode))),
            previous_profile: PROFILE.with(|p| p.replace(profile)),
        }
    }

    /// Activates a deliberately named model-test control, rejecting misspellings.
    /// An unset variable preserves the ordinary production builder exactly.
    pub(crate) fn from_environment() -> Result<Option<Self>> {
        let mode = match std::env::var("TAU_DECODE_ATTENTION_CONTROL") {
            Err(std::env::VarError::NotPresent) => return Ok(None),
            Ok(value) if value == "observe-fused" => Mode::ObservedFused,
            Ok(value) if value == "three-pass" => Mode::ThreePass,
            Ok(value) if value == "partial" => Mode::PartialThreePass,
            _ => candle::bail!("invalid decode attention correctness control"),
        };
        let profile = std::env::var("TAU_DECODE_ATTENTION_PROFILE")
            .map_or(Ok(Profile::default()), |s| s.parse().map_err(error))?;
        if mode == Mode::ObservedFused && profile != Profile::default() {
            candle::bail!("fused observation requires original launch geometry")
        }
        Ok(Some(Self::with_profile(mode, profile)))
    }
}

#[cfg(test)]
impl Drop for AttentionControlScope {
    /// Prevents one qualification case from changing another test's backend.
    fn drop(&mut self) {
        SELECTED.with(|selected| selected.set(self.previous_mode));
        PROFILE.with(|profile| profile.set(self.previous_profile));
    }
}

/// Read once by the test-only branch of attention_with_bf16_stores during build.
#[cfg(test)]
pub(crate) fn selected() -> Option<Mode> {
    SELECTED.with(Cell::get)
}

/// Fixed development geometry read during construction, never during replay.
#[cfg(test)]
pub(crate) fn selected_profile() -> Profile {
    PROFILE.with(Cell::get)
}

/// Optional diagnostic slots holding actual pre-storage values and softmax state.
/// PreparedDecodeAttention allocates these only for explicit observations and
/// retains them with the native operation. tensors exposes live views after run
/// or replay, before another token can overwrite them. No readback occurs while
/// a program is being captured or enqueued.
#[cfg(test)]
struct AttentionDiagnostics {
    qk_f32: Tensor,
    qk_bf16: Tensor,
    statistics: Tensor,
    context_f32: Tensor,
}

/// Cold-prepared buffers and output for one BF16-storage decode operation.
/// scaled_scores and probabilities are the only staged workspace: two BF16
/// [heads,capacity] allocations. context is the usual BF16 model output; optional
/// diagnostics retain actual arithmetic boundaries for independent comparisons.
///
/// with_profile validates inputs, reserves slots and appends a native
/// operation to PreparedProgram. The operation retains every tensor even after
/// this convenience object is dropped. Test-only new selects mechanical ownership;
/// tensors returns live-prefix observations
/// only after callers run/replay and synchronize/read them. Layer/full graph
/// owners keep the program alive and serialize metadata, KV and workspace use.
pub(crate) struct PreparedDecodeAttention {
    pub(crate) context: Tensor,
    scaled_scores: Tensor,
    probabilities: Tensor,
    #[cfg(test)]
    diagnostics: Option<AttentionDiagnostics>,
}

impl PreparedDecodeAttention {
    /// Registers observed fused arithmetic or the three-pass control. Q/K/V and
    /// position remain retained inputs; private stage/diagnostic slots are written
    /// only by this operation on the model's serialized capture stream.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        program: &mut PreparedProgram,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        metadata: &Tensor,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        capacity: usize,
        transposed: bool,
        mode: Mode,
        observe: bool,
    ) -> Result<Self> {
        Self::with_profile(
            program,
            query,
            key,
            value,
            metadata,
            heads,
            kv_heads,
            dim,
            capacity,
            transposed,
            mode,
            observe,
            Profile::default(),
        )
    }

    /// Registers exact stage geometry; the zero/zero profile is the frozen
    /// mechanical control. Diagnostics and arithmetic are independent of tiling.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_profile(
        program: &mut PreparedProgram,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        metadata: &Tensor,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        capacity: usize,
        transposed: bool,
        mode: Mode,
        observe: bool,
        profile: Profile,
    ) -> Result<Self> {
        validate_geometry(query, key, value, heads, kv_heads, dim, capacity)?;
        let limit = if mode == Mode::ObservedFused {
            fused_decode_context_limit(program.device(), true)?
        } else {
            staged_decode_context_limit(program.device(), profile)?
        };
        if capacity > limit {
            candle::bail!(
                "FP8 decode attention capacity {capacity} exceeds the {limit}-token launch limit"
            );
        }
        if [heads, kv_heads, dim, capacity]
            .iter()
            .any(|n| i32::try_from(*n).is_err())
        {
            candle::bail!("decode attention geometry exceeds native dimensions")
        }
        if program.device().as_cuda_device()?.is_event_tracking()
            || [query, key, value].iter().any(|t| {
                t.dtype() != DType::BF16
                    || !t.is_contiguous()
                    || !t.device().same_device(program.device())
            })
            || metadata.dtype() != DType::U32
            || metadata.dims() != [2]
            || !metadata.is_contiguous()
            || !metadata.device().same_device(program.device())
        {
            candle::bail!("invalid prepared decode attention storage/stream")
        }
        #[cfg(not(test))]
        if observe {
            candle::bail!("decode diagnostics are available only in tests")
        }
        let context = program.buffer((1, 1, heads * dim))?;
        let scaled_scores = program.buffer((heads, capacity))?;
        let probabilities = program.buffer((heads, capacity))?;
        #[cfg(test)]
        let diagnostics = observe
            .then(|| -> Result<AttentionDiagnostics> {
                Ok(AttentionDiagnostics {
                    qk_f32: program.buffer_dtype((heads, capacity), DType::F32)?,
                    qk_bf16: program.buffer((heads, capacity))?,
                    statistics: program.buffer_dtype((heads, 3), DType::F32)?,
                    context_f32: program.buffer_dtype((heads, dim), DType::F32)?,
                })
            })
            .transpose()?;
        let inputs = vec![query, key, value, metadata, &scaled_scores, &probabilities];
        #[cfg(test)]
        let inputs = {
            let mut inputs = inputs;
            if let Some(d) = &diagnostics {
                inputs.extend([&d.qk_f32, &d.qk_bf16, &d.statistics, &d.context_f32]);
            }
            inputs
        };
        program.enqueue_into(
            context.clone(),
            &inputs,
            Box::new(move |p, out, d| {
                let storage =
                    DecodeAttentionStorage::workspace(p[4] as *mut _, p[5] as *mut _);
                #[cfg(test)]
                let storage = {
                    let mut storage = storage;
                    if observe {
                        storage.qk_f32 = p[6] as *mut f32;
                        storage.qk_bf16 = p[7] as *mut _;
                        storage.statistics = p[8] as *mut f32;
                        storage.context_f32 = p[9] as *mut f32;
                    }
                    storage
                };
                // SAFETY: All checked inputs and private disjoint workspace/output
                // slots are retained by this launch. The private stream serializes
                // writes to scratch passed as retained inputs; no other stream or
                // tensor operation can access these buffers during enqueue/replay.
                unsafe {
                    tau_cuda_kernels::launch_attention_storage(
                        p[0] as *const _,
                        p[1] as *const _,
                        p[2] as *const _,
                        out as *mut _,
                        p[3] as *const u32,
                        &storage,
                        heads as i32,
                        kv_heads as i32,
                        dim as i32,
                        capacity as i32,
                        i32::from(transposed),
                        mode,
                        &profile,
                        d.cuda_stream().cu_stream().cast(),
                    )
                }
                .map_err(error)
            }),
        )?;
        let prepared = Self {
            context,
            scaled_scores,
            probabilities,
            #[cfg(test)]
            diagnostics,
        };
        debug_assert_eq!(prepared.workspace_bytes(), heads * capacity * 4);
        Ok(prepared)
    }

    /// Counts the two exact stage allocations independently of optional diagnostics
    /// or allocator overhead. Reservation gates use this before capture/replay.
    pub(crate) fn workspace_bytes(&self) -> usize {
        (self.scaled_scores.elem_count() + self.probabilities.elem_count()) * 2
    }

    /// Borrows current intermediate views for readback after an observed replay.
    /// Prefix slicing excludes stale/poisoned capacity; callers must copy results
    /// before another token reuses the slots. This method enqueues no GPU work.
    #[cfg(test)]
    pub(crate) fn tensors(&self, length: usize) -> Result<BTreeMap<String, Tensor>> {
        if length == 0 || length > self.scaled_scores.dim(1)? {
            candle::bail!("invalid attention observation prefix")
        }
        let d = self
            .diagnostics
            .as_ref()
            .ok_or_else(|| error("attention diagnostics were not reserved"))?;
        let live = |t: &Tensor| t.narrow(1, 0, length);
        Ok(BTreeMap::from([
            ("qk_f32".to_owned(), live(&d.qk_f32)?),
            ("qk_bf16".to_owned(), live(&d.qk_bf16)?),
            ("scaled_scores".to_owned(), live(&self.scaled_scores)?),
            ("statistics".to_owned(), d.statistics.clone()),
            ("probabilities".to_owned(), live(&self.probabilities)?),
            ("context_f32".to_owned(), d.context_f32.clone()),
            ("context".to_owned(), self.context.clone()),
        ]))
    }
}

/// Each staged QK block covers one tile on the grid's Y axis. A zero tile
/// covers the full context in a single block, using the signed index range.
pub(crate) fn staged_decode_context_limit(
    device: &candle::Device,
    profile: Profile,
) -> Result<usize> {
    use candle::cuda_backend::cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y;
    let tile = profile.context_tile() as usize;
    if tile == 0 {
        return Ok(i32::MAX as usize);
    }
    let grid_y = device
        .as_cuda_device()?
        .cuda_stream()
        .context()
        .attribute(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y)
        .map_err(error)? as usize;
    Ok(grid_y.saturating_mul(tile).min(i32::MAX as usize))
}

/// Resolves immutable QK/PV requests at startup or during cold registration.
/// The explicit fused policy returns no staged profile.
pub(crate) fn resolve_profile(
    device: &candle::Device,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    capacity: usize,
    request: crate::Fp8DecodeAttentionConfig,
) -> Result<Option<Profile>> {
    if request.is_fused() {
        if request.qk_tile().is_some() {
            candle::bail!(
                "fused FP8 attention cannot take an attention block size override"
            );
        }
        return Ok(None);
    }
    if !request.is_explicit()
        && (heads != 16 || !matches!(kv_heads, 2 | 4) || dim != 256)
    {
        candle::bail!(
            "no automatic FP8 decode attention profile for {heads}/{kv_heads} heads of width {dim}; specify tiles or select fused explicitly"
        );
    }
    let cuda = device.as_cuda_device()?;
    if cuda.is_event_tracking() {
        candle::bail!(
            "parallel FP8 decode attention requires a private CUDA device; select fused explicitly for tracked devices"
        );
    }
    use candle::cuda_backend::cudarc::driver::sys::CUdevice_attribute::{
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR as MAJOR,
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR as MINOR,
    };
    let stream = cuda.cuda_stream();
    let capability = (
        stream.context().attribute(MAJOR).map_err(error)?,
        stream.context().attribute(MINOR).map_err(error)?,
    );
    let profile = request.resolve(capability, heads, kv_heads, dim, capacity).ok_or_else(|| {
        candle::Error::Msg(format!("no automatic FP8 decode attention profile for SM{}.{} and capacity {capacity}; specify tiles or select fused explicitly", capability.0, capability.1))
    })?;
    Ok(Some(profile))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A failed diagnostic must not select a backend for later model tests on
    /// the same harness thread. Production builds contain neither scope nor cell.
    #[test]
    fn control_scope_restores_selection_after_unwind() {
        assert_eq!(selected(), None);
        {
            let _outer = AttentionControlScope::new(Mode::ObservedFused);
            assert_eq!(selected(), Some(Mode::ObservedFused));
            let failed = std::panic::catch_unwind(|| {
                let _inner = AttentionControlScope::new(Mode::ThreePass);
                assert_eq!(selected(), Some(Mode::ThreePass));
                panic!("explicit diagnostic failure");
            });
            assert!(failed.is_err());
            assert_eq!(selected(), Some(Mode::ObservedFused));
        }
        assert_eq!(selected(), None);
    }
}
