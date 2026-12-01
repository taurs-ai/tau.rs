//! Loads FlashInfer's architecture-specific BF16 routed MoE bridges. The model
//! supplies expert weights, scratch and a stream for eager or captured execution.

use crate::cuda_ffi;
use libloading::Library;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

/// Carries the active token count, expert geometry and CUDA device across the
/// native ABI. The model runner keeps the same descriptor from workspace sizing
/// through prefill or single-token decode enqueue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct FlashInferMoeShape {
    pub device: c_int,
    pub tokens: c_int,
    pub experts: c_int,
    pub top_k: c_int,
    pub hidden: c_int,
    pub intermediate: c_int,
}

// The bridge sizes scratch from the descriptor and stream before operands are bound.
type Workspace = unsafe extern "C" fn(*const FlashInferMoeShape, *mut c_void) -> i64;

// TRT-LLM consumes BF16 routing logits and handles expert selection internally.
type LaunchTrtllm = unsafe extern "C" fn(
    *const FlashInferMoeShape,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    i64,
    *mut c_void,
) -> c_int;

// Pre-routed launchers consume separate I32 expert IDs and FP32 weights.
type LaunchRouted = unsafe extern "C" fn(
    *const FlashInferMoeShape,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    i64,
) -> c_int;

/// Tells the model loader how to pack immutable expert weights once for use by
/// prefill and decode launches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlashInferMoeLayout {
    /// TRT-LLM uses permuted rows and 64-element K blocks for both matrices.
    /// FC1 interleaves up and gate rows before applying the row permutation.
    BlockMajor,
    /// CUTLASS expects separate up and gate halves in FC1, in that order. FC2 can
    /// share the standard contiguous weight used by native decode.
    UpGate,
}

/// Couples a backend's launch signature, workspace layout and weight packing to
/// the GPU architecture selected during model loading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackendKind {
    Trtllm,
    Cutlass,
}

impl BackendKind {
    /// Selects the pinned backend before preflight opens the architecture bundle.
    fn for_arch(arch: u32) -> Result<Self, String> {
        match arch {
            100 | 103 => Ok(Self::Trtllm),
            90 | 120 => Ok(Self::Cutlass),
            _ => Err(format!(
                "no pinned FlashInfer BF16 MoE backend for SM{arch}"
            )),
        }
    }

    /// Labels load and launch errors with the selected backend.
    const fn name(self) -> &'static str {
        match self {
            Self::Trtllm => "TRT-LLM",
            Self::Cutlass => "CUTLASS",
        }
    }

    /// Returns the ABI that preflight requires before binding launch symbols.
    /// SM90 requires the bridge with H200 tactic selection and separate finalization.
    const fn abi(self, arch: u32) -> u32 {
        match self {
            Self::Trtllm => 1,
            Self::Cutlass if arch == 90 => 3,
            Self::Cutlass => 2,
        }
    }
}

/// Keeps launch signatures tied to their bundle. The separate decode entries
/// use pre-routed inputs. Older bundles can still serve FlashInfer prefill
/// when the caller explicitly selects native decode.
#[derive(Debug)]
enum Launch {
    Trtllm {
        prefill: LaunchTrtllm,
        decode: Result<(LaunchRouted, Workspace), String>,
    },
    Cutlass {
        prefill: LaunchRouted,
        decode: Result<LaunchRouted, String>,
    },
}

// Align both the workspace base and the two CUTLASS routing planes.
const ALIGNMENT: usize = 512;

/// Describes one shape's scratch layout for prefill or decode. The runner
/// uses [Self::allocation_bytes] to reserve storage in its tensor or arena. Enqueue
/// aligns that storage and uses the recorded offsets to place caller-computed
/// expert IDs and weights after the native workspace on pre-routed launches.
#[derive(Debug, Clone, Copy)]
pub struct FlashInferMoeWorkspace {
    vendor_bytes: usize,
    route_offset: usize,
    route_plane_bytes: usize,
    allocation_bytes: usize,
}

impl FlashInferMoeWorkspace {
    /// Returns the number of bytes the caller must reserve, including padding to
    /// align the raw tensor or arena address at enqueue.
    pub fn allocation_bytes(self) -> usize {
        self.allocation_bytes
    }
}

// Borrows the current thread's diagnostic string from the native bridge.
type LastError = unsafe extern "C" fn() -> *const c_char;

/// Owns the loaded native bridge and keeps its function pointers valid for the
/// life of the process. Prefill and decode share it across layers and reuse cached
/// workspace sizes by device and shape. Eager and prepared callers supply their
/// own tensors and stream. Prepared programs retain their device addresses for
/// capture and replay.
#[derive(Debug)]
pub struct FlashInferMoe {
    _library: Library,
    kind: BackendKind,
    workspace: Workspace,
    launch: Launch,
    error: LastError,
    arch: u32,
    graph_modes: u32,
    workspace_sizes: Mutex<HashMap<FlashInferMoeShape, usize>>,
}

impl FlashInferMoe {
    /// Lets model preflight resolve and initialize the bundle before allocating
    /// weights. The first call caches the bundle or its load error for the process.
    /// Every caller checks the active architecture and its eager, layer or full
    /// graph mode against the bundle's capabilities. Callers that select
    /// FlashInfer decode also require the decode entry points.
    pub fn configured_for(
        arch: u32,
        graph_mode: u32,
        mode_name: &str,
        require_decode: bool,
    ) -> io::Result<&'static Self> {
        static BACKEND: OnceLock<Result<FlashInferMoe, String>> = OnceLock::new();
        let backend = BACKEND
            .get_or_init(|| {
                let kind = BackendKind::for_arch(arch)?;
                let (path, _) = super::library_path(
                    "TAU_FLASHINFER_MOE_LIBRARY",
                    &format!("flashinfer-moe-sm{arch}"),
                    "libtau_flashinfer_moe.so",
                )?;
                Self::load(&path, kind, arch, graph_mode, mode_name).map_err(|e| {
                    format!(
                        "FlashInfer {} BF16 MoE for SM{arch} ({}) — {e}",
                        kind.name(),
                        path.display()
                    )
                })
            })
            .as_ref()
            .map_err(|e| io::Error::other(e.clone()))?;
        check_capabilities(
            backend.arch,
            backend.graph_modes,
            arch,
            graph_mode,
            mode_name,
        )
        .map_err(io::Error::other)?;
        if require_decode {
            backend.decode_launch()?;
        }
        Ok(backend)
    }

    /// Checks the bridge metadata and binds the selected launch signature, then
    /// initializes the native image and its dependencies from the bridge directory.
    fn load(
        path: &Path,
        kind: BackendKind,
        arch: u32,
        graph_mode: u32,
        mode_name: &str,
    ) -> Result<Self, String> {
        // SAFETY: The user-selected bundle is native process code. After checking
        // its ABI and capability metadata all symbol types follow that binding.
        unsafe {
            let library = Library::new(path).map_err(|e| e.to_string())?;
            let metadata = |name: &[u8]| -> Result<u32, String> {
                let symbol = library
                    .get::<unsafe extern "C" fn() -> u32>(name)
                    .map_err(|e| e.to_string())?;
                Ok(symbol())
            };
            let abi = metadata(b"tau_flashinfer_moe_abi\0")?;
            let image_arch = metadata(b"tau_flashinfer_moe_arch\0")?;
            let graph_modes = metadata(b"tau_flashinfer_moe_graph_modes\0")?;
            check_capabilities(image_arch, graph_modes, arch, graph_mode, mode_name)?;
            let expected_abi = kind.abi(arch);
            if abi != expected_abi {
                return Err(format!(
                    "expected {} ABI {expected_abi}, found ABI {abi}",
                    kind.name(),
                ));
            }
            let init = library
                .get::<unsafe extern "C" fn(*const c_char) -> c_int>(
                    b"tau_flashinfer_moe_init\0",
                )
                .map_err(|e| e.to_string())?;
            let error = *library
                .get::<LastError>(b"tau_flashinfer_moe_error\0")
                .map_err(|e| e.to_string())?;
            let workspace = *library
                .get::<Workspace>(b"tau_flashinfer_moe_workspace\0")
                .map_err(|e| e.to_string())?;
            let launch = match kind {
                BackendKind::Trtllm => {
                    let prefill = *library
                        .get::<LaunchTrtllm>(b"tau_flashinfer_moe_launch\0")
                        .map_err(|e| e.to_string())?;
                    let decode = (|| {
                        let launch = *library
                            .get::<LaunchRouted>(b"tau_flashinfer_moe_decode_launch\0")
                            .map_err(|e| e.to_string())?;
                        let query = *library
                            .get::<Workspace>(b"tau_flashinfer_moe_decode_workspace\0")
                            .map_err(|e| e.to_string())?;
                        Ok((launch, query))
                    })();
                    Launch::Trtllm { prefill, decode }
                }
                BackendKind::Cutlass => Launch::Cutlass {
                    prefill: *library
                        .get::<LaunchRouted>(b"tau_flashinfer_moe_cutlass_launch\0")
                        .map_err(|e| e.to_string())?,
                    decode: library
                        .get::<LaunchRouted>(
                            b"tau_flashinfer_moe_cutlass_decode_launch\0",
                        )
                        .map(|launch| *launch)
                        .map_err(|e| e.to_string()),
                },
            };
            let path = path.canonicalize().map_err(|e| e.to_string())?;
            let root = path
                .parent()
                .ok_or_else(|| "bundle directory missing".to_owned())?;
            let root =
                CString::new(root.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
            if init(root.as_ptr()) != 0 {
                return Err(CStr::from_ptr(error()).to_string_lossy().into_owned());
            }
            Ok(Self {
                _library: library,
                kind,
                workspace,
                launch,
                error,
                arch: image_arch,
                graph_modes,
                workspace_sizes: Mutex::new(HashMap::new()),
            })
        }
    }

    /// Copies the bridge's thread-local diagnostic after a sizing or launch failure.
    fn last_error(&self) -> io::Error {
        // SAFETY: The bridge owns its null-terminated error text on this thread.
        let message = unsafe { CStr::from_ptr((self.error)()) };
        io::Error::other(format!(
            "FlashInfer {} BF16 MoE: {}",
            self.kind.name(),
            message.to_string_lossy()
        ))
    }

    /// Selects the expert weight layout used by the model loader before it binds
    /// FC1 and FC2 to a prefill or decode runner.
    pub fn weight_layout(&self) -> FlashInferMoeLayout {
        match self.kind {
            BackendKind::Trtllm => FlashInferMoeLayout::BlockMajor,
            BackendKind::Cutlass => FlashInferMoeLayout::UpGate,
        }
    }

    /// Gets the native workspace size shared by callers with the same device and
    /// shape. The first sizing call can initialize device-specific native state
    /// before graph capture.
    ///
    /// # Safety
    /// The shape and stream must satisfy [Self::prefill_workspace]'s contract.
    unsafe fn vendor_workspace_bytes(
        &self,
        shape: FlashInferMoeShape,
        stream: *mut c_void,
    ) -> io::Result<usize> {
        // Hold the cache lock through sizing so concurrent planners share the query.
        let mut sizes = self.workspace_sizes.lock().map_err(|_| {
            io::Error::other("FlashInfer MoE workspace cache lock poisoned")
        })?;
        if let Some(&bytes) = sizes.get(&shape) {
            return Ok(bytes);
        }
        let bytes = unsafe { (self.workspace)(&shape, stream) };
        let bytes = usize::try_from(bytes)
            .ok()
            .filter(|&b| b != 0)
            .ok_or_else(|| self.last_error())?;
        sizes.insert(shape, bytes);
        Ok(bytes)
    }

    /// Plans prefill scratch before eager enqueue or graph capture.
    /// Adds alignment padding and, for CUTLASS, room for the IDs and weights
    /// of each token's selected experts. The caller allocates and retains the storage.
    ///
    /// # Safety
    /// The calling thread must have the context for `shape.device` current, and
    /// `stream` must be a live CUDA stream in that context. The shape must have a
    /// positive token count and the expert geometry supported by this bridge
    /// (256 experts, top-8 routing, hidden width 2048, intermediate width 512).
    pub unsafe fn prefill_workspace(
        &self,
        shape: FlashInferMoeShape,
        stream: *mut c_void,
    ) -> io::Result<FlashInferMoeWorkspace> {
        let vendor_bytes = unsafe { self.vendor_workspace_bytes(shape, stream)? };
        Self::workspace_plan(shape, vendor_bytes, self.kind == BackendKind::Cutlass)
    }

    fn workspace_plan(
        shape: FlashInferMoeShape,
        vendor_bytes: usize,
        pre_routed: bool,
    ) -> io::Result<FlashInferMoeWorkspace> {
        let round = |bytes: usize| {
            bytes
                .checked_add(ALIGNMENT - 1)
                .map(|b| b & !(ALIGNMENT - 1))
        };
        let overflow = || io::Error::other("FlashInfer MoE workspace size overflow");
        let route_offset = round(vendor_bytes).ok_or_else(overflow)?;
        let route_plane_bytes = if pre_routed {
            round(
                (shape.tokens as usize)
                    .checked_mul(shape.top_k as usize * size_of::<i32>())
                    .ok_or_else(overflow)?,
            )
            .ok_or_else(overflow)?
        } else {
            0
        };
        let allocation_bytes = route_offset
            .checked_add(2 * route_plane_bytes)
            .and_then(|n| n.checked_add(ALIGNMENT - 1))
            .ok_or_else(overflow)?;
        Ok(FlashInferMoeWorkspace {
            vendor_bytes,
            route_offset,
            route_plane_bytes,
            allocation_bytes,
        })
    }

    /// Submits routing and routed expert execution on Tau's stream during eager
    /// prefill, graph warm-up or capture. TRT-LLM routes from logits. CUTLASS
    /// reads the IDs and weights written by Tau's router earlier on the same stream.
    ///
    /// # Safety
    /// The shape and stream must meet [Self::prefill_workspace]'s contract, and
    /// `plan` must come from that method for this backend and shape. Input and output
    /// are contiguous BF16 token-by-hidden views. Logits are contiguous BF16
    /// token-by-expert rows. FC1 and FC2 use [Self::weight_layout]. All device
    /// ranges must be disjoint and remain valid through stream completion,
    /// including any graph replays that reference them. Scratch must be writable
    /// and provide at least [FlashInferMoeWorkspace::allocation_bytes] bytes.
    pub unsafe fn enqueue_prefill(
        &self,
        shape: FlashInferMoeShape,
        stream: *mut c_void,
        [input, logits, fc1, fc2]: [u64; 4],
        output: u64,
        scratch: u64,
        plan: FlashInferMoeWorkspace,
    ) -> io::Result<()> {
        let status = match &self.launch {
            Launch::Trtllm { prefill, .. } => unsafe {
                prefill(
                    &shape,
                    stream,
                    input as *mut _,
                    logits as *mut _,
                    fc1 as *mut _,
                    fc2 as *mut _,
                    output as *mut _,
                    scratch.next_multiple_of(ALIGNMENT as u64) as *mut _,
                    i64::try_from(plan.vendor_bytes).map_err(io::Error::other)?,
                    std::ptr::null_mut(),
                )
            },
            Launch::Cutlass {
                prefill: launch, ..
            } => {
                return unsafe {
                    self.enqueue_pre_routed(
                        *launch,
                        shape,
                        stream,
                        [input, logits, fc1, fc2],
                        output,
                        scratch,
                        plan,
                    )
                };
            }
        };
        match status {
            0 => Ok(()),
            _ => Err(self.last_error()),
        }
    }

    /// Uses Tau's top-k routing and then calls the paired vendor projections.
    /// Both calls use the caller's stream and disjoint regions of retained scratch.
    #[allow(clippy::too_many_arguments)]
    unsafe fn enqueue_pre_routed(
        &self,
        launch: LaunchRouted,
        shape: FlashInferMoeShape,
        stream: *mut c_void,
        [input, logits, fc1, fc2]: [u64; 4],
        output: u64,
        scratch: u64,
        plan: FlashInferMoeWorkspace,
    ) -> io::Result<()> {
        let workspace = scratch.next_multiple_of(ALIGNMENT as u64);
        let ids = workspace + plan.route_offset as u64;
        let weights = ids + plan.route_plane_bytes as u64;
        let bytes = i64::try_from(plan.vendor_bytes).map_err(io::Error::other)?;
        let routing = unsafe {
            cuda_ffi::tau_launch_moe_routing_split(
                logits as *const _,
                ids as *mut _,
                weights as *mut _,
                shape.tokens,
                stream,
            )
        };
        if routing != 0 {
            return Err(io::Error::other(format!(
                "FlashInfer {} routing launch failed ({routing})",
                self.kind.name(),
            )));
        }
        let status = unsafe {
            launch(
                &shape,
                stream,
                input as *mut _,
                ids as *mut _,
                weights as *mut _,
                fc1 as *mut _,
                fc2 as *mut _,
                output as *mut _,
                workspace as *mut _,
                bytes,
            )
        };
        match status {
            0 => Ok(()),
            _ => Err(self.last_error()),
        }
    }

    /// Selects the launch and workspace functions for single-token decode.
    fn decode_launch(&self) -> io::Result<(LaunchRouted, Workspace)> {
        match &self.launch {
            Launch::Cutlass { decode, .. } => decode
                .as_ref()
                .copied()
                .map(|launch| (launch, self.workspace))
                .map_err(|error| {
                    io::Error::other(format!(
                        "CUTLASS decode bundle SM{} lacks fused preparation. Rebuild with \
                         build_cutlass_moe.sh or select --native-moe-decode. {error}",
                        self.arch
                    ))
                }),
            Launch::Trtllm { decode, .. } => {
                decode.as_ref().copied().map_err(|error| {
                    io::Error::other(format!(
                        "TRT-LLM decode bundle SM{}: {error}",
                        self.arch
                    ))
                })
            }
        }
    }

    /// Plans the single-token vendor workspace and Tau's route planes before
    /// warm-up or capture. TRT-LLM sizes the pre-routed workspace separately.
    ///
    /// # Safety
    /// The device, stream and expert geometry must satisfy
    /// [Self::prefill_workspace]'s contract. The shape must describe one token.
    pub unsafe fn decode_workspace(
        &self,
        shape: FlashInferMoeShape,
        stream: *mut c_void,
    ) -> io::Result<FlashInferMoeWorkspace> {
        if shape.tokens != 1 {
            return Err(io::Error::other(
                "FlashInfer MoE decode requires exactly one token",
            ));
        }
        let (_, query) = self.decode_launch()?;
        let bytes = match self.kind {
            BackendKind::Cutlass => unsafe {
                self.vendor_workspace_bytes(shape, stream)?
            },
            BackendKind::Trtllm => {
                let bytes = unsafe { query(&shape, stream) };
                usize::try_from(bytes).map_err(|_| self.last_error())?
            }
        };
        Self::workspace_plan(shape, bytes, true)
    }

    /// Queues Tau's router selection, the paired projections and vendor routed
    /// finalization. The vendor workspace holds FC1's activation for FC2.
    ///
    /// # Safety
    /// The pointers must satisfy [Self::enqueue_prefill]'s storage contract,
    /// and the plan must come from [Self::decode_workspace] for this shape
    /// and bundle.
    pub unsafe fn enqueue_decode(
        &self,
        shape: FlashInferMoeShape,
        stream: *mut c_void,
        inputs: [u64; 4],
        output: u64,
        scratch: u64,
        plan: FlashInferMoeWorkspace,
    ) -> io::Result<()> {
        let (launch, _) = self.decode_launch()?;
        unsafe {
            self.enqueue_pre_routed(
                launch, shape, stream, inputs, output, scratch, plan,
            )
        }
    }
}

/// Checks the image's architecture and requested graph mode both at load time
/// and when model preflight reuses the process-wide backend.
fn check_capabilities(
    image_arch: u32,
    graph_modes: u32,
    arch: u32,
    graph_mode: u32,
    mode_name: &str,
) -> Result<(), String> {
    if image_arch != arch {
        return Err(format!(
            "image is for SM{image_arch} and the active GPU is SM{arch}"
        ));
    }
    if graph_modes & graph_mode == 0 {
        return Err(format!("image does not support --cuda-graph {mode_name}"));
    }
    Ok(())
}
