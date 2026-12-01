//! Runtime boundary for FlashInfer's architecture-specific decode bundles.

use libloading::Library;
use std::collections::{BTreeMap, btree_map::Entry};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::sync::Mutex;

type Initialize = unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int;
type Launch = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const u32,
    *const u32,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    *mut c_void,
) -> c_int;

/// Owns the versioned launcher entry points for all prepared decode programs
/// that use this architecture and head-group specialization.
#[derive(Debug)]
struct LibraryApi {
    _library: Library,
    directory: CString,
    initialize: Initialize,
    launch: Launch,
    error: unsafe extern "C" fn() -> *const c_char,
}

/// Records the FlashInfer image bound to a model's CUDA context. Prepared
/// attention operations retain this handle through eager execution and replay.
#[derive(Clone, Copy, Debug)]
pub struct FlashInferGeneration {
    api: &'static LibraryApi,
    image: usize,
    multiprocessors: c_int,
    paged_cache: bool,
}

impl LibraryApi {
    fn load(arch: u32, group: usize) -> Result<Self, String> {
        let filename = format!("libtau_flashinfer_generation_g{group}.so");
        let (path, _) = super::library_path(
            "TAU_FLASHINFER_GENERATION_LIBRARY",
            &format!("flashinfer-generation-sm{arch}"),
            &filename,
        )?;
        let path = path.canonicalize().map_err(|error| {
            format!("resolve FlashInfer generation {}: {error}", path.display())
        })?;
        let directory = CString::new(path.parent().unwrap().as_os_str().as_bytes())
            .map_err(|error| error.to_string())?;
        // SAFETY: Only installed or explicitly selected backend libraries are loaded.
        let library = unsafe { Library::new(&path) }.map_err(|error| {
            format!("load FlashInfer generation {}: {error}", path.display())
        })?;
        fn symbol<T: Copy>(library: &Library, name: &[u8]) -> Result<T, String> {
            // SAFETY: The symbol names and signatures are defined by the bundle ABI.
            unsafe { library.get::<T>(name) }
                .map(|function| *function)
                .map_err(|error| error.to_string())
        }
        let abi: unsafe extern "C" fn() -> u32 =
            symbol(&library, b"tau_generation_abi\0")?;
        let architecture: unsafe extern "C" fn() -> u32 =
            symbol(&library, b"tau_generation_arch\0")?;
        let head_group: unsafe extern "C" fn() -> u32 =
            symbol(&library, b"tau_generation_head_group\0")?;
        // SAFETY: These metadata functions take no arguments.
        if unsafe {
            abi() != 1 || architecture() != arch || head_group() as usize != group
        } {
            return Err(format!(
                "incompatible decode ABI, architecture or head group at {}",
                path.display()
            ));
        }
        Ok(Self {
            directory,
            initialize: symbol(&library, b"tau_generation_init\0")?,
            launch: symbol(&library, b"tau_generation_decode\0")?,
            error: symbol(&library, b"tau_generation_error\0")?,
            _library: library,
        })
    }

    fn status(&self, code: c_int) -> io::Result<()> {
        match code {
            0 => Ok(()),
            code if code > 0 => Err(io::Error::other(format!(
                "FlashInfer generation CUDA status {code}"
            ))),
            _ => {
                // SAFETY: The error accessor returns a live thread-local string.
                let error = unsafe { CStr::from_ptr((self.error)()) }.to_string_lossy();
                Err(io::Error::other(format!("FlashInfer generation: {error}")))
            }
        }
    }
}

impl FlashInferGeneration {
    /// BF16 decode binds identity pages in the otherwise linear KV allocation.
    pub const PAGE_TOKENS: usize = 64;

    /// Maximum logical context supported by the pinned batch-one launcher.
    pub const MAX_CONTEXT: usize = 262_144;

    /// Bytes reserved for partial results across all resident CTAs.
    pub const SCRATCH_BYTES: usize = 2 * 1024 * 1024;

    /// Resolves the backend before runtime cache or graph preparation. The
    /// caller binds the model's CUDA context before initializing the image.
    pub fn required(
        arch: u32,
        head_dim: usize,
        heads: usize,
        kv_heads: usize,
        multiprocessors: c_int,
    ) -> io::Result<Self> {
        static BACKENDS: Mutex<BTreeMap<(u32, usize), &'static LibraryApi>> =
            Mutex::new(BTreeMap::new());
        let group = heads.checked_div(kv_heads).unwrap_or(0);
        let requirement = |reason: &str| {
            io::Error::other(format!(
                "default FlashInfer decode attention on SM{arch} requires a matching bundle: {reason}; install the bundle or explicitly select --native-decode-attention"
            ))
        };
        if arch < 80
            || head_dim != 256
            || !matches!(kv_heads, 1..=4)
            || !matches!(group, 4 | 6 | 8)
            || heads != group * kv_heads
            || !(1..=256).contains(&multiprocessors)
        {
            return Err(requirement(&format!(
                "unsupported geometry D{head_dim} {heads} query/{kv_heads} KV heads, {multiprocessors} multiprocessors"
            )));
        }
        let api = {
            let mut backends = BACKENDS
                .lock()
                .map_err(|_| requirement("bundle cache is poisoned"))?;
            match backends.entry((arch, group)) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    let api = LibraryApi::load(arch, group)
                        .map_err(|error| requirement(&error))?;
                    *entry.insert(Box::leak(Box::new(api)))
                }
            }
        };
        let mut image = std::ptr::null_mut();
        // SAFETY: The installed directory and writable handle slot stay live.
        api.status(unsafe { (api.initialize)(api.directory.as_ptr(), &mut image) })
            .map_err(|error| requirement(&error.to_string()))?;
        Ok(Self {
            api,
            image: image as usize,
            multiprocessors,
            paged_cache: matches!(arch, 100 | 103),
        })
    }

    /// Indicates that this image consumes page-major cache storage directly.
    pub fn requires_paged_cache(self) -> bool {
        self.paged_cache
    }

    /// Counts native synchronization slots retained by one prepared layer.
    pub fn counter_words(self, kv_heads: usize) -> usize {
        if self.paged_cache { 256 } else { kv_heads }
    }

    /// Launches one full-attention decode operation on the prepared stream.
    ///
    /// # Safety
    /// The batch-one BF16 query/output and linear KV views must match the
    /// loaded head geometry and cache layout. Page IDs, live length, zero-initialized counters,
    /// scratch and operands must stay valid and retained through execution.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        self,
        query: *const c_void,
        key: *const c_void,
        value: *const c_void,
        pages: *const u32,
        live: *const u32,
        output: *mut c_void,
        semaphores: *mut c_void,
        scratch: *mut c_void,
        heads: c_int,
        kv_heads: c_int,
        capacity: c_int,
        stream: *mut c_void,
    ) -> io::Result<()> {
        // SAFETY: The prepared program validates and retains all views.
        self.api.status(unsafe {
            (self.api.launch)(
                self.image as *mut c_void,
                query,
                key,
                value,
                pages,
                live,
                output,
                semaphores,
                scratch,
                heads,
                kv_heads,
                capacity,
                self.multiprocessors,
                stream,
            )
        })
    }
}
