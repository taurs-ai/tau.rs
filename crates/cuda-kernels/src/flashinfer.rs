//! Runtime boundary for the optional FlashInfer prefill backends.

use crate::{LaunchError, cuda_ffi};
use libloading::Library;
use std::ffi::{OsStr, c_int, c_void};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
mod attention;
mod generation;
mod moe;
pub use attention::FlashInferAttention;
pub use generation::FlashInferGeneration;
pub use moe::{
    FlashInferMoe, FlashInferMoeLayout, FlashInferMoeShape, FlashInferMoeWorkspace,
};

// The native adapter reserves tensor maps for at most this many SMs.
const MAX_WORKSPACE_SMS: u32 = 256;

// All prefill adapters resolve their architecture-specific binaries under one
// deployment root. Individual paths select measured bundles for experiments.
fn library_path(
    override_var: &str,
    bundle: &str,
    filename: &str,
) -> Result<(PathBuf, bool), String> {
    if let Some(path) = std::env::var_os(override_var) {
        return Ok((PathBuf::from(path), true));
    }
    if let Some(root) = std::env::var_os("TAU_FLASHINFER_BUNDLE_DIR") {
        return Ok((PathBuf::from(root).join(bundle).join(filename), true));
    }
    Ok((
        std::env::current_exe()
            .map_err(|error| format!("resolve default FlashInfer bundle: {error}"))?
            .with_file_name(bundle)
            .join(filename),
        false,
    ))
}

pub(super) type GdnSpanLaunch = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    f32,
    *mut c_void,
    c_int,
    c_int,
    c_int,
) -> c_int;

/// Retains the loaded code and its versioned prefill entry points. Prepared
/// prefill captures a reference to this process-wide backend so the host
/// launcher stays valid through graph capture and replay.
#[derive(Debug)]
pub struct FlashInferGdn {
    _library: Library,
    launch: GdnSpanLaunch,
    max_tokens: usize,
    arch: c_int,
    value_heads: c_int,
    required_sms: c_int,
    extra_tensor_maps: c_int,
}

impl FlashInferGdn {
    /// Largest live batch the Tau variable-length adapter can bind.
    pub const MAX_TOKENS: usize = 2048;

    /// Loads the installed or explicitly supplied bundle once and checks the
    /// device and head geometry before a CUDA prefill plan can bind the image.
    pub fn configured_for(
        arch: c_int,
        value_heads: usize,
        multiprocessors: usize,
    ) -> io::Result<&'static Self> {
        static BACKEND: OnceLock<Result<FlashInferGdn, String>> = OnceLock::new();
        let backend = BACKEND
            .get_or_init(|| {
                let library = if value_heads == 48 {
                    "libtau_flashinfer_gdn_48.so"
                } else {
                    "libtau_flashinfer_gdn.so"
                };
                let (path, _) = library_path(
                    "TAU_FLASHINFER_LIBRARY",
                    &format!("flashinfer-sm{arch}"),
                    library,
                )?;
                Self::load(path.as_os_str()).map_err(|error| {
                    format!(
                        "FlashInfer GDN for SM{arch}/{value_heads} value heads: {error}"
                    )
                })
            })
            .as_ref()
            .map_err(|error| io::Error::other(error.clone()))?;
        backend.check_profile(arch, value_heads, multiprocessors)?;
        Ok(backend)
    }

    fn load(path: &OsStr) -> Result<Self, String> {
        let label = Path::new(path).display();
        // SAFETY: The process loads a trusted, installed or user-selected bundle.
        let library = unsafe { Library::new(path) }
            .map_err(|error| format!("load FlashInfer GDN backend {label}: {error}"))?;
        let query = |symbol: &[u8], name: &str| -> Result<u32, String> {
            // SAFETY: Bundle metadata functions have the versioned, argument-free ABI.
            let function =
                unsafe { library.get::<unsafe extern "C" fn() -> u32>(symbol) }
                    .map_err(|error| {
                        format!("query FlashInfer GDN {name} for {label}: {error}")
                    })?;
            Ok(unsafe { function() })
        };
        let abi = query(b"tau_flashinfer_gdn_abi_version\0", "ABI")?;
        if !matches!(abi, 2 | 3) {
            return Err(format!(
                "incompatible FlashInfer GDN ABI for {label}, expected variable-length ABI 2 or 3"
            ));
        }
        let arch = query(b"tau_flashinfer_gdn_arch\0", "architecture")? as c_int;
        let value_heads =
            query(b"tau_flashinfer_gdn_value_heads\0", "value heads")? as c_int;
        let max_tokens =
            query(b"tau_flashinfer_gdn_max_tokens\0", "maximum span")? as usize;
        if !(2..=Self::MAX_TOKENS).contains(&max_tokens) {
            return Err(format!(
                "invalid FlashInfer GDN maximum span {max_tokens} for {label}"
            ));
        }
        let required_sms = if matches!(arch, 100 | 103) {
            let sms = query(b"tau_flashinfer_gdn_sm_count\0", "SM count")? as c_int;
            if !(value_heads..=MAX_WORKSPACE_SMS as c_int).contains(&sms) || sms == 0 {
                return Err(format!(
                    "invalid FlashInfer GDN SM count {sms} for {label}"
                ));
            }
            sms
        } else {
            0
        };
        // SAFETY: Both supported ABI versions use this active-length signature.
        let launch = *unsafe {
            library.get::<GdnSpanLaunch>(b"tau_flashinfer_gdn_launch_prefill\0")
        }
        .map_err(|error| {
            format!(
                "resolve FlashInfer GDN variable-length launch for {label}: {error}"
            )
        })?;
        Ok(Self {
            _library: library,
            launch,
            max_tokens,
            arch,
            value_heads,
            required_sms,
            extra_tensor_maps: i32::from(abi == 3 && arch == 120) * 2,
        })
    }

    /// Checks that the selected device can use this bundle and adapter layout.
    fn check_profile(
        &self,
        arch: c_int,
        value_heads: usize,
        multiprocessors: usize,
    ) -> io::Result<()> {
        if self.arch != arch || self.value_heads() != value_heads {
            return Err(io::Error::other(format!(
                "configured FlashInfer GDN bundle targets SM{} with {} value heads; model requires SM{arch} with {value_heads} value heads",
                self.arch,
                self.value_heads(),
            )));
        }
        if let Some(required) = self.required_sm_count()
            && multiprocessors != required
        {
            return Err(io::Error::other(format!(
                "configured FlashInfer GDN bundle requires {required} SMs; device has {multiprocessors}"
            )));
        }
        if !(value_heads..=MAX_WORKSPACE_SMS as usize).contains(&multiprocessors) {
            return Err(io::Error::other(format!(
                "FlashInfer GDN tensor-map workspace supports {value_heads}–{MAX_WORKSPACE_SMS} SMs; device has {multiprocessors}"
            )));
        }
        if self.scratch_words(self.max_tokens).is_none() {
            return Err(io::Error::other(format!(
                "Tau has no variable-length FlashInfer GDN adapter for SM{arch} with {value_heads} value heads"
            )));
        }
        Ok(())
    }

    /// Number of value heads in the operand and state views accepted by this bundle.
    pub fn value_heads(&self) -> usize {
        self.value_heads as usize
    }

    /// CUDA architecture encoded as the major and minor capability digits.
    pub fn architecture(&self) -> c_int {
        self.arch
    }

    /// SM count baked into the persistent Blackwell image, if required.
    pub fn required_sm_count(&self) -> Option<usize> {
        (self.required_sms != 0).then_some(self.required_sms as usize)
    }

    /// Indicates whether the loaded variable-length entry accepts the real length.
    pub fn supports_tokens(&self, tokens: usize) -> bool {
        (2..=self.max_tokens).contains(&tokens)
    }

    /// Checks the request or configured limit against the loaded image.
    pub fn for_span(&self, tokens: usize) -> io::Result<&Self> {
        if self.supports_tokens(tokens) {
            return Ok(self);
        }
        Err(io::Error::other(format!(
            "configured FlashInfer GDN bundle for SM{} supports 2–{} tokens; requested {tokens}-token prefill span",
            self.arch, self.max_tokens,
        )))
    }

    /// FP32 words of stream-owned storage for direct operands, state and readout.
    pub fn scratch_words(&self, tokens: usize) -> Option<usize> {
        if !self.supports_tokens(tokens) {
            return None;
        }
        // SAFETY: The loader validates the architecture and head geometry.
        let bytes = unsafe {
            cuda_ffi::tau_flashinfer_gdn_workspace_bytes(
                self.value_heads,
                tokens as c_int,
                self.arch,
                self.extra_tensor_maps,
            )
        };
        (bytes != 0).then_some(bytes.div_ceil(4))
    }

    /// Enqueues direct preparation, the imported recurrence, and state publication.
    ///
    /// # Safety
    /// Use a supported chunk length T on the bundle's architecture and value-head count H.
    /// Raw BF16 input is token-major with (32 + H) * 128 channels per token.
    /// BF16 history and weights store four contiguous taps per channel.
    /// Alpha and beta are contiguous [T,H] FP32 and BF16 respectively.
    /// State is FP32 [H,128,128] in K,V order. Readout is FP32 [T,H,128].
    /// State, readout and scratch are 32-byte aligned. Only initial
    /// and final state may alias each other. All operands and scratch stay live
    /// until the supplied CUDA stream completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_prefill(
        &self,
        tokens: usize,
        input: *const c_void,
        history: *const c_void,
        weight: *const c_void,
        alpha: *const f32,
        beta: *const c_void,
        initial: *const f32,
        output: *mut f32,
        final_state: *mut f32,
        scratch: *mut c_void,
        token_stride: i64,
        round_normalized: bool,
        stream: *mut c_void,
    ) -> Result<(), LaunchError> {
        if !self.supports_tokens(tokens) {
            return Err(LaunchError {
                kernel: "flashinfer_gdn_prefill",
                code: 801,
            });
        }
        // SAFETY: The prepared program owns the validated buffers and stream.
        let code = unsafe {
            cuda_ffi::tau_launch_gdn_flashinfer_span(
                self.launch,
                input,
                history,
                weight,
                alpha,
                beta,
                initial,
                output,
                final_state,
                scratch,
                token_stride,
                i32::from(round_normalized),
                stream,
                self.arch,
                self.value_heads,
                tokens as c_int,
                self.required_sms,
                self.extra_tensor_maps,
            )
        };
        if code == 0 {
            Ok(())
        } else {
            Err(LaunchError {
                kernel: "flashinfer_gdn_prefill",
                code,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_a_missing_backend_with_its_path() {
        let path = OsStr::new("/tau-test-missing/libtau_flashinfer_gdn.so");
        let error = FlashInferGdn::load(path).expect_err("missing library");
        assert!(error.contains("/tau-test-missing/libtau_flashinfer_gdn.so"));
    }

    #[test]
    fn workspace_profiles_cover_real_lengths_and_reject_unsupported_geometry() {
        // Pure workspace queries use the compiled adapter table without GPU calls.
        let bytes = |heads, tokens, arch| unsafe {
            cuda_ffi::tau_flashinfer_gdn_workspace_bytes(heads, tokens, arch, 0)
        };
        for arch in [90, 100, 103, 120] {
            for heads in [32, 48] {
                if arch == 120 && heads == 48 {
                    assert_eq!(bytes(heads, 2, arch), 0);
                    continue;
                }
                let small = bytes(heads, 256, arch);
                let large = bytes(heads, 2048, arch);
                assert!(small > 0 && large > small);
                assert_eq!(bytes(heads, 2, arch), small);
                assert_eq!(bytes(heads, 257, arch), large);
                for tokens in [0, 1, 2049] {
                    assert_eq!(bytes(heads, tokens, arch), 0);
                }
            }
        }
        assert_eq!(bytes(64, 2, 90), 0);
        assert_eq!(bytes(32, 2, 80), 0);
    }

    #[test]
    #[ignore = "requires the current and preceding SM120 FlashInfer bundles"]
    fn selects_variable_length_bundle_and_rejects_legacy_abi() {
        let bundle = std::env::var_os("TAU_TEST_FLASHINFER_LIBRARY").unwrap();
        let previous = std::env::var_os("TAU_TEST_FLASHINFER_FIXED_LIBRARY").unwrap();
        let candidate = FlashInferGdn::load(&bundle).unwrap();
        assert!(FlashInferGdn::load(&previous).is_err());
        for tokens in [2, 256, 257, 1036, 2048] {
            assert!(candidate.for_span(tokens).is_ok());
        }
        assert!(candidate.for_span(1).is_err());
        assert!(candidate.for_span(2049).is_err());
        assert!(candidate.check_profile(120, 32, 36).is_ok());
        assert!(candidate.check_profile(90, 32, 36).is_err());
        assert!(candidate.check_profile(120, 48, 36).is_err());
    }
}
