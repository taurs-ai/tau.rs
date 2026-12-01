//! Allocation-free BF16 decode launchers; callers own all buffers and ordering.
use crate::{LaunchError, cuda_ffi};
use core::ffi::c_void;

/// Physical order of the separate key and value buffers for one request.
/// The last axis is contiguous. The fused decode preparation kernel writes the
/// next token in the order used by the selected attention kernel.
#[derive(Clone, Copy, Debug)]
#[repr(i32)]
pub enum DecodeKvLayout {
    /// K and V are `[KV head, token slot, head element]`. A token's head vector
    /// occupies adjacent addresses, so neighboring GPU lanes can load or store
    /// it together. XQA uses page IDs and strides to read this storage directly,
    /// avoiding a layout conversion during each decode step.
    Linear,
    /// K is `[KV head, head element, token slot]`. V keeps the linear order.
    /// For a given head element, consecutive tokens are adjacent in K. The
    /// native grouped QK matrix-vector multiply can read this order directly,
    /// avoiding a copy of the prefix. Appending one key uses strided stores
    /// because its head elements are separated by the reserved token capacity.
    TransposedKey,
    /// K and V are `[page, KV head, token within page, head element]`. Each page
    /// holds 64 tokens, with a contiguous tile per head for TRT-LLM generation
    /// to load using the GPU's Tensor Memory Accelerator. Prefill hands off the
    /// prefix once to separate decode pages. Later appends write directly to the
    /// appropriate page.
    Paged,
}

impl From<bool> for DecodeKvLayout {
    fn from(transposed: bool) -> Self {
        if transposed {
            Self::TransposedKey
        } else {
            Self::Linear
        }
    }
}

/// Queries how many FP32 scores the selected fused kernel can hold in dynamic
/// shared memory. The caller binds its CUDA context before cold planning.
pub fn fused_attention_context_limit(observed: bool) -> Result<usize, LaunchError> {
    let mut slots = 0;
    // SAFETY: The output points to an initialized i32 for the synchronous call.
    check(unsafe {
        cuda_ffi::tau_fused_attention_context_limit(i32::from(observed), &mut slots)
    })?;
    Ok(slots as usize)
}

/// Queries the split-attention launch bound on the calling thread's CUDA
/// device. The caller binds its context before planning.
pub fn decode_attention_max_splits(bf16_products: bool) -> Result<usize, LaunchError> {
    let mut splits = 0;
    // SAFETY: The output points to an initialized i32 for this synchronous call.
    check(unsafe {
        cuda_ffi::tau_decode_attention_max_splits(i32::from(bf16_products), &mut splits)
    })?;
    Ok(splits as usize)
}

/// Enqueues prepared attention preserving eager BF16 score/probability storage.
/// Native FP8 model decode uses this to retain its existing quantizer inputs;
/// ordinary tuned BF16 attention retains its separate implementation.
///
/// # Safety
/// Q/output cover disjoint BF16 [heads,dim], K/V [kv_heads,capacity,dim]; K may
/// be transposed. Metadata contains [token,position], position < capacity.
/// heads is divisible by kv_heads and 0<dim<=256. Capacity fits the current
/// device's `fused_attention_context_limit(false)`. All buffers
/// belong to the stream device and survive execution, serialized by the owner.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_attention_bf16_storage(
    query: *const c_void,
    key: *const c_void,
    value: *const c_void,
    output: *mut c_void,
    metadata: *const u32,
    heads: i32,
    kv_heads: i32,
    dim: i32,
    capacity: i32,
    transposed: i32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: Caller provides the documented checked buffer/metadata contract.
    check(unsafe {
        cuda_ffi::tau_launch_attention_bf16_storage(
            query, key, value, output, metadata, heads, kv_heads, dim, capacity,
            transposed, stream,
        )
    })
}

/// Converts the native launch status into the shared error type; zero is success.
fn check(code: i32) -> Result<(), LaunchError> {
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "prepared decode",
        })
    }
}

/// Writes an embedding, residual sum, packed query, gated context or KV append.
/// The kind selects one indexing rule in a shared kernel; token and KV position
/// are read from device metadata so the same launch can be captured once.
///
/// # Safety
/// All buffers are BF16 on stream's device, disjoint except read-only inputs.
/// Metadata is two U32 values [token,position], with token < vocabulary and
/// position < capacity. kind=0: input [vocabulary,width], output [width].
/// kind=1: inputs/output [elements]. kind=2: input [heads,2*width], output
/// [heads,width]. kind=3: input [heads,width], rhs [heads,2*width]. kind=5:
/// input/output [n], rhs [1], applying a BF16-rounded scalar sigmoid. kind=4:
/// input [heads,width], output [heads,capacity,width], optionally transposed K.
/// All products/strides must fit allocation bounds. Inputs stay immutable.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_decode_elementwise(
    kind: i32,
    input: *const c_void,
    rhs: *const c_void,
    output: *mut c_void,
    metadata: *const u32,
    elements: i32,
    width: i32,
    capacity: i32,
    transposed: i32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: Caller upholds the documented storage/metadata contract.
    check(unsafe {
        cuda_ffi::tau_launch_decode_elementwise(
            kind, input, rhs, output, metadata, elements, width, capacity, transposed,
            stream,
        )
    })
}

/// Rotates one token's leading head dimensions using retained position metadata.
/// Reads the corresponding sine/cosine row and preserves the unrotated dimensions.
///
/// # Safety
/// Input/output are disjoint BF16 [heads,dim]. cos/sin are BF16 [positions,R/2].
/// Metadata [token,position] has position < positions. 0<R<=dim and R is even.
/// All dimensions and allocations must cover every access on stream's device.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_decode_rope(
    input: *const c_void,
    cos: *const c_void,
    sin: *const c_void,
    output: *mut c_void,
    metadata: *const u32,
    elements: i32,
    dim: i32,
    rotary_dim: i32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: Caller upholds the documented storage/metadata contract.
    check(unsafe {
        cuda_ffi::tau_launch_decode_rope(
            input, cos, sin, output, metadata, elements, dim, rotary_dim, stream,
        )
    })
}

/// Extracts Q, normalizes Q/K, rotates their leading dimensions and appends KV.
/// Normalization is FP32 with a BF16 boundary before the existing BF16 RoPE math.
///
/// # Safety
/// All tensors are BF16 on stream's device and retained through execution.
/// Inputs query_gate [heads,2*dim], key/value [kv_heads,dim], weights [dim], and
/// cos/sin [positions,rotary_dim/2] are immutable. Writable query [heads,dim] and
/// K/V caches are disjoint from inputs and each other. Both caches follow
/// [`DecodeKvLayout`] and hold `capacity` token slots per KV head. Paged storage
/// requires a capacity divisible by 64. The U32 metadata starts with
/// [token,position], with position below both capacity and positions.
/// Head counts and capacity are positive, and `heads` is divisible by `kv_heads`.
/// The head dimension is 1–256. The rotary dimension is positive, even and at
/// most the head dimension.
/// Epsilons are finite and positive. Every access fits its allocation and all
/// buffer use is serialized on the owning private stream.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_decode_attention_prepare(
    query_gate: *const c_void,
    key: *const c_void,
    value: *const c_void,
    query_weight: *const c_void,
    key_weight: *const c_void,
    cos: *const c_void,
    sin: *const c_void,
    query_output: *mut c_void,
    cached_key: *mut c_void,
    cached_value: *mut c_void,
    metadata: *const u32,
    heads: i32,
    kv_heads: i32,
    dim: i32,
    capacity: i32,
    rotary_dim: i32,
    layout: DecodeKvLayout,
    fp32_rope: i32,
    query_epsilon: f32,
    key_epsilon: f32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: Caller upholds the documented ownership and shape contracts.
    check(unsafe {
        cuda_ffi::tau_launch_decode_attention_prepare(
            query_gate,
            key,
            value,
            query_weight,
            key_weight,
            cos,
            sin,
            query_output,
            cached_key,
            cached_value,
            metadata,
            heads,
            kv_heads,
            dim,
            capacity,
            rotary_dim,
            layout as i32,
            fp32_rope,
            query_epsilon,
            key_epsilon,
            stream,
        )
    })
}

/// Computes grouped attention, reading only live KV slots through device position.
/// Query heads share KV heads directly. The native launcher computes selected
/// tiles with FP32 softmax/context scratch, then combines their normalized results
/// when capacity spans multiple tiles. Unused tiles contribute zero after reset.
///
/// # Safety
/// Q/output are disjoint BF16 [heads,dim], K/V [kv_heads,capacity,dim], K may
/// have transposed storage. Metadata is [token,position], position < capacity.
/// heads>0 is divisible by kv_heads>0 and 0<dim<=256. The split count must fit
/// `decode_attention_max_splits` on the current device. Buffers
/// cover all shapes on stream's device and remain alive through execution.
/// block_size is 32, 64, 128 or 256 context tokens; CUDA blocks use 256 threads.
/// Workspace is private mutable FP32 [heads,ceil(capacity/block_size),dim+2], disjoint
/// from inputs/output and fully written before each use on the same stream.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_decode_attention(
    query: *const c_void,
    key: *const c_void,
    value: *const c_void,
    output: *mut c_void,
    metadata: *const u32,
    workspace: *mut f32,
    heads: i32,
    kv_heads: i32,
    dim: i32,
    capacity: i32,
    transposed: i32,
    block_size: i32,
    bf16_products: i32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: Caller upholds the documented storage/metadata contract.
    check(unsafe {
        cuda_ffi::tau_launch_decode_attention(
            query,
            key,
            value,
            output,
            metadata,
            workspace,
            heads,
            kv_heads,
            dim,
            capacity,
            transposed,
            block_size,
            bf16_products,
            stream,
        )
    })
}

/// BF16-storage decode executions used by measured serving and validation.
/// The model resolves qualified profiles before recording; observations are explicit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum DecodeAttentionExecution {
    /// Observe the existing single-block fused computation without replacing it.
    ObservedFused = 0,
    /// Run QK, whole-prefix softmax and PV as three arithmetic-matched launches.
    ThreePass = 1,
    /// Three stages with the eight existing PV partial sums distributed across
    /// threads, followed by the same balanced merge and scalar tail.
    PartialThreePass = 2,
}

/// Device-address packet for retained decode stages and optional observations.
/// It owns no allocation. Prepared builders retain its tensor buffers and pass a
/// temporary packet to launch_attention_storage, which copies addresses
/// into kernel arguments before returning; graphs never retain this host packet.
///
/// scaled_scores/probabilities are BF16 [heads,capacity], required for both
/// controls. Optional raw QK and pre-storage context expose actual FP32 results;
/// statistics stores [maximum,denominator,reciprocal] per head. Ordinary staged
/// execution leaves diagnostics null and reserves only the two BF16 stages.
#[repr(C)]
pub struct DecodeAttentionStorage {
    pub scaled_scores: *mut c_void,
    pub probabilities: *mut c_void,
    pub qk_f32: *mut f32,
    pub qk_bf16: *mut c_void,
    pub statistics: *mut f32,
    pub context_f32: *mut f32,
}

impl DecodeAttentionStorage {
    /// Binds required stage buffers with observations disabled. Callers may fill
    /// diagnostic pointers before enqueue, retaining every referenced allocation.
    pub const fn workspace(scores: *mut c_void, probabilities: *mut c_void) -> Self {
        Self {
            scaled_scores: scores,
            probabilities,
            qk_f32: core::ptr::null_mut(),
            qk_bf16: core::ptr::null_mut(),
            statistics: core::ptr::null_mut(),
            context_f32: core::ptr::null_mut(),
        }
    }
}

/// Queues an explicitly selected execution into retained output/stage storage.
/// The fused control captures its real intermediate results; the three-pass
/// control preserves those rounds while separating stages for later tuning.
///
/// # Safety
/// Q/output are disjoint BF16 [heads,dim]; K/V are BF16 [kv_heads,capacity,dim]
/// with optionally transposed K. Metadata is U32 [token,position], position is
/// below capacity. Required stages are private BF16 [heads,capacity]. Optional
/// qk_f32/qk_bf16 cover [heads,capacity], statistics FP32 [heads,3], context_f32
/// FP32 [heads,dim]. All mutable buffers are mutually disjoint and disjoint from
/// inputs. Geometry obeys the fused launch contract. Owners serialize all access
/// on stream and retain buffers through completion/capture/replay.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_attention_storage(
    query: *const c_void,
    key: *const c_void,
    value: *const c_void,
    output: *mut c_void,
    metadata: *const u32,
    storage: &DecodeAttentionStorage,
    heads: i32,
    kv_heads: i32,
    dim: i32,
    capacity: i32,
    transposed: i32,
    mode: DecodeAttentionExecution,
    profile: &DecodeAttentionProfile,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: The caller validates all tensor layouts and private-buffer lifetimes.
    let code = unsafe {
        cuda_ffi::tau_launch_attention_storage(
            query,
            key,
            value,
            output,
            metadata,
            storage,
            heads,
            kv_heads,
            dim,
            capacity,
            transposed,
            mode as i32,
            profile,
            stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "BF16-storage decode attention",
        })
    }
}

/// Exact launch geometry for arithmetic-matched decode attention stages.
/// Zero keeps the original full-context/full-feature ownership. Positive tiles
/// increase independent block ownership without changing dot/softmax/PV order.
/// Prepared builders retain this once; captured replay performs no policy lookup.
/// new/FromStr validate development requests, while Display records the exact
/// context/feature tiles in qualification and tuning evidence.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodeAttentionProfile {
    context_tile: i32,
    feature_tile: i32,
}

impl DecodeAttentionProfile {
    /// Keeps the mechanical three-pass ownership for correctness controls.
    pub const fn serial() -> Self {
        Self {
            context_tile: 0,
            feature_tile: 0,
        }
    }
    /// Validates explicit tiles; zero denotes full-capacity/full-width control.
    pub fn new(context_tile: i32, feature_tile: i32) -> Result<Self, &'static str> {
        let valid = |n: i32, limit| {
            n == 0 || (n >= 32 && n <= limit && (n as u32).is_power_of_two())
        };
        if !valid(context_tile, 8192) || !valid(feature_tile, 256) {
            return Err("attention tiles must be zero or bounded powers of two >=32");
        }
        Ok(Self {
            context_tile,
            feature_tile,
        })
    }

    /// Context tokens assigned to one QK block, or the full capacity for zero.
    pub fn context_tile(self) -> i32 {
        self.context_tile
    }

    /// Output features assigned to one PV block, or the full width for zero.
    pub fn feature_tile(self) -> i32 {
        self.feature_tile
    }
}

impl std::str::FromStr for DecodeAttentionProfile {
    type Err = &'static str;
    /// Parses the exact development form `context_tile,feature_tile`.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let (a, b) = value
            .split_once(',')
            .ok_or("expected context,feature tiles")?;
        Self::new(
            a.parse().map_err(|_| "invalid context tile")?,
            b.parse().map_err(|_| "invalid feature tile")?,
        )
    }
}

impl std::fmt::Display for DecodeAttentionProfile {
    /// Keeps effective native launch geometry legible in benchmark receipts.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{},{}", self.context_tile, self.feature_tile)
    }
}

impl DecodeAttentionProfile {
    /// Supplies measured starting tiles for explicit tuning on a new GPU. This
    /// preference is separate from automatic hardware qualification/fallback.
    pub fn tuning_default(kv_heads: usize, dim: usize, capacity: usize) -> Self {
        Self {
            context_tile: 64,
            feature_tile: if kv_heads == 4 && dim == 256 && capacity == 8192 {
                32
            } else {
                64
            },
        }
    }

    /// Returns locally measured SM120 defaults for the two qualified 16-head
    /// model geometries. Other hardware, shapes or capacities have no measured profile.
    /// This pure lookup runs during preparation; no tuning/readback enters replay.
    pub fn measured(
        capability: (i32, i32),
        heads: usize,
        kv_heads: usize,
        dim: usize,
        capacity: usize,
    ) -> Option<Self> {
        if capability != (12, 0)
            || heads != 16
            || !matches!(kv_heads, 2 | 4)
            || dim != 256
            || !matches!(capacity, 256 | 512 | 1024 | 2048 | 4096 | 8192)
        {
            return None;
        }
        Some(Self::tuning_default(kv_heads, dim, capacity))
    }
}

#[cfg(test)]
mod tests {
    /// Confirms the qualified geometry and rejects unmeasured profile lookups.
    #[test]
    fn measured_attention_policy_is_narrow_and_profiles_are_validated() {
        use super::DecodeAttentionProfile as P;
        for kv in [2, 4] {
            for cap in [256, 512, 1024, 2048, 4096, 8192] {
                let p = P::measured((12, 0), 16, kv, 256, cap).unwrap();
                assert_eq!(p.context_tile(), 64);
                assert_eq!(
                    p.feature_tile(),
                    if kv == 4 && cap == 8192 { 32 } else { 64 }
                );
            }
        }
        for gpu in [(9, 0), (10, 0), (10, 3), (12, 1)] {
            assert!(P::measured(gpu, 16, 4, 256, 8192).is_none());
        }
        for (heads, kv, dim, cap) in [
            (8, 4, 256, 8192),
            (16, 1, 256, 8192),
            (16, 4, 128, 8192),
            (16, 4, 256, 257),
        ] {
            assert!(P::measured((12, 0), heads, kv, dim, cap).is_none());
        }
        for invalid in ["-1,32", "31,32", "64,0,32", "64,512", "16384,64"] {
            assert!(invalid.parse::<P>().is_err());
        }
        assert_eq!(std::mem::size_of::<P>(), 8);
    }

    /// The native packet is six pointer-sized fields in this exact order.
    /// Keep this ABI check independent of CUDA availability and model artifacts.
    #[test]
    fn attention_storage_packet_matches_native_layout() {
        use super::DecodeAttentionStorage as Packet;
        let pointer = core::mem::size_of::<*mut core::ffi::c_void>();
        assert_eq!(core::mem::size_of::<Packet>(), 6 * pointer);
        assert_eq!(core::mem::offset_of!(Packet, probabilities), pointer);
        assert_eq!(core::mem::offset_of!(Packet, qk_f32), 2 * pointer);
        assert_eq!(core::mem::offset_of!(Packet, qk_bf16), 3 * pointer);
        assert_eq!(core::mem::offset_of!(Packet, statistics), 4 * pointer);
        assert_eq!(core::mem::offset_of!(Packet, context_f32), 5 * pointer);
    }
}
