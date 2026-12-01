//! Runtime boundary for the architecture-specific FlashInfer BF16 context bundle.

use libloading::Library;
use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::sync::Mutex;

const ATTENTION_LIBRARY_OVERRIDE: &str = "TAU_FLASHINFER_ATTENTION_LIBRARY";
const ATTENTION_LIBRARY_NAME: &str = "libtau_flashinfer_attention.so";

type Initialize = unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int;
type Workspace = unsafe extern "C" fn(c_int, c_int, c_int) -> usize;
type Launch = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *mut c_void,
) -> c_int;
type PagedWorkspace = unsafe extern "C" fn(c_int, c_int, *mut usize) -> c_int;
type PagedLaunch = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_int,
    *mut c_void,
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    *mut c_void,
) -> c_int;
type Error = unsafe extern "C" fn() -> *const c_char;

/// Owns an installed library and its C ABI for the lifetime of all prepared
/// programs. The architecture cache retains each successfully loaded bundle.
#[derive(Debug)]
struct LibraryApi {
    _library: Library,
    initialize: Initialize,
    workspace: Workspace,
    launch: Launch,
    paged_launch: Option<PagedLaunch>,
    paged_workspace: Option<PagedWorkspace>,
    error: Error,
    directory: CString,
}

/// Binds a loaded context image to the model's CUDA context. Layers retain this
/// handle in their prepared span plans, including through graph replay.
#[derive(Clone, Copy, Debug)]
pub struct FlashInferAttention {
    api: &'static LibraryApi,
    image: usize,
}

impl LibraryApi {
    fn load(arch: u32) -> Result<Self, String> {
        let (path, _) = super::library_path(
            ATTENTION_LIBRARY_OVERRIDE,
            &format!("flashinfer-attention-sm{arch}"),
            ATTENTION_LIBRARY_NAME,
        )?;
        let path = path.canonicalize().map_err(|error| {
            format!("resolve FlashInfer attention {}: {error}", path.display())
        })?;
        let directory = CString::new(path.parent().unwrap().as_os_str().as_bytes())
            .map_err(|error| error.to_string())?;
        // SAFETY: Only the installed or user-selected attention bundle is loaded.
        let library = unsafe { Library::new(&path) }.map_err(|error| {
            format!("load FlashInfer attention {}: {error}", path.display())
        })?;
        fn symbol<T: Copy>(library: &Library, name: &[u8]) -> Result<T, String> {
            // SAFETY: Callers use the symbol's versioned ABI and copy its function pointer.
            unsafe { library.get::<T>(name) }
                .map(|function| *function)
                .map_err(|error| error.to_string())
        }
        let abi: unsafe extern "C" fn() -> u32 =
            symbol(&library, b"tau_flashinfer_attention_abi\0")?;
        let architecture: unsafe extern "C" fn() -> u32 =
            symbol(&library, b"tau_flashinfer_attention_arch\0")?;
        // SAFETY: These metadata symbols take no arguments.
        if unsafe { abi() != 1 || architecture() != arch } {
            return Err(format!(
                "incompatible FlashInfer attention ABI or SM{arch} at {}",
                path.display()
            ));
        }
        Ok(Self {
            initialize: symbol(&library, b"tau_flashinfer_attention_init\0")?,
            workspace: symbol(&library, b"tau_flashinfer_attention_workspace\0")?,
            launch: symbol(&library, b"tau_flashinfer_attention_launch\0")?,
            error: symbol(&library, b"tau_flashinfer_attention_error\0")?,
            paged_launch: symbol(&library, b"tau_flashinfer_attention_paged\0").ok(),
            paged_workspace: symbol(
                &library,
                b"tau_flashinfer_attention_paged_workspace\0",
            )
            .ok(),
            directory,
            _library: library,
        })
    }

    fn status(&self, code: c_int) -> io::Result<()> {
        match code {
            0 => Ok(()),
            code if code > 0 => Err(io::Error::other(format!(
                "FlashInfer attention CUDA error {code}"
            ))),
            _ => {
                // SAFETY: The error accessor returns a live thread-local C string.
                let detail =
                    unsafe { CStr::from_ptr((self.error)()) }.to_string_lossy();
                Err(io::Error::other(format!("FlashInfer attention: {detail}")))
            }
        }
    }
}

impl FlashInferAttention {
    /// Physical page length shared by the retained paged context backends.
    pub const PAGED_PAGE_TOKENS: usize = 64;

    /// Maximum query rows bound by one paged context launch.
    pub const PAGED_MAX_QUERY_TOKENS: usize = 2048;

    /// Requires the paged entry point before an attention layer reserves any cache.
    pub fn required_for_paged(arch: u32) -> io::Result<Self> {
        let backend = Self::required_for(arch)?;
        if backend.api.paged_launch.is_none() || backend.api.paged_workspace.is_none() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "--fused-prefill-attention=true requires the SM{arch} FlashInfer paged attention entry point; rebuild the attention bundle or select --fused-prefill-attention=false"
                ),
            ));
        }
        Ok(backend)
    }

    /// Loads the required architecture-matched image before graph preparation.
    /// The caller binds its CUDA context before initialization. Loaded code stays
    /// resident for the process lifetime so captured launches retain their image.
    pub fn required_for(arch: u32) -> io::Result<Self> {
        static BACKENDS: Mutex<BTreeMap<u32, &'static LibraryApi>> =
            Mutex::new(BTreeMap::new());
        let requirement = |reason: &str| {
            io::Error::other(format!(
                "--fused-prefill-attention=true requires a compatible SM{arch} FlashInfer attention bundle: {reason}; install the matching bundle or select --fused-prefill-attention=false"
            ))
        };
        if arch < 80 {
            return Err(requirement(
                "BF16 attention requires compute capability 8.0 or newer",
            ));
        }
        let api = {
            use std::collections::btree_map::Entry;
            let mut backends = BACKENDS
                .lock()
                .map_err(|_| requirement("bundle cache is poisoned"))?;
            match backends.entry(arch) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    let api =
                        LibraryApi::load(arch).map_err(|error| requirement(&error))?;
                    *entry.insert(Box::leak(Box::new(api)))
                }
            }
        };
        let mut image = std::ptr::null_mut();
        // SAFETY: The path and writable handle slot remain live for initialization.
        api.status(unsafe { (api.initialize)(api.directory.as_ptr(), &mut image) })
            .map_err(|error| requirement(&error.to_string()))?;
        Ok(Self {
            api,
            image: image as usize,
        })
    }

    /// Sizes the retained workspace for the architecture's paged context.
    pub fn paged_workspace_bytes(
        self,
        rows: c_int,
        query_heads: c_int,
    ) -> io::Result<usize> {
        let query = self.api.paged_workspace.ok_or_else(|| {
            io::Error::other("missing paged attention workspace query")
        })?;
        let mut bytes = 0;
        // SAFETY: The mutable size slot and active CUDA context outlive the query.
        self.api
            .status(unsafe { query(rows, query_heads, &mut bytes) })?;
        Ok(bytes)
    }

    /// Runs the batch-one paged context with its prepared span metadata.
    ///
    /// # Safety
    /// Q is token-major BF16, KV uses retained D256 HND pages, and metadata is
    /// the matching device plan. Workspace covers `paged_workspace_bytes` and
    /// may be null when that query returns zero. All views survive the stream.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_paged(
        self,
        query: *const c_void,
        key: *const c_void,
        value: *const c_void,
        metadata: *const c_int,
        output: *mut c_void,
        workspace: *mut c_void,
        rows: c_int,
        live: c_int,
        query_heads: c_int,
        kv_heads: c_int,
        stream: *mut c_void,
    ) -> io::Result<()> {
        let launch = self
            .api
            .paged_launch
            .ok_or_else(|| io::Error::other("missing paged attention export"))?;
        // SAFETY: Device pointers and their lengths belong to the prepared plan.
        self.api.status(unsafe {
            launch(
                self.image as *mut c_void,
                query,
                key,
                value,
                metadata,
                output,
                workspace,
                rows,
                live,
                query_heads,
                kv_heads,
                stream,
            )
        })
    }

    /// Sizes the plan-owned operand staging area for an eligible prefill span.
    pub fn workspace_bytes(self, heads: c_int, rows: c_int, live: c_int) -> usize {
        // SAFETY: The versioned shape query accepts only integer arguments.
        unsafe { (self.api.workspace)(heads, rows, live) }
    }

    /// Enqueues dense causal attention with a token-major BF16 result.
    ///
    /// # Safety
    /// Supply aligned BF16 Q/K/V views with contiguous D256 token rows and the
    /// given head strides. Output and workspace are disjoint and remain valid
    /// with the inputs through stream completion and graph teardown. Workspace
    /// holds at least the bytes returned by the matching shape query. The stream
    /// belongs to the CUDA context this handle was initialized in.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        self,
        query: *const c_void,
        key: *const c_void,
        value: *const c_void,
        output: *mut c_void,
        workspace: *mut c_void,
        heads: c_int,
        rows: c_int,
        live: c_int,
        strides: [c_int; 3],
        stream: *mut c_void,
    ) -> io::Result<()> {
        // SAFETY: The prepared program owns and validates the supplied views.
        self.api.status(unsafe {
            (self.api.launch)(
                self.image as *mut c_void,
                query,
                key,
                value,
                output,
                workspace,
                heads,
                rows,
                live,
                strides[0],
                strides[1],
                strides[2],
                stream,
            )
        })
    }
}
