//! Setup kernels writing existing prepared-prefill buffers without allocation.

use crate::{LaunchError, cuda_ffi};
use core::ffi::c_void;

/// Retains the value-cache map for one complete BF16 grouped PV chunk.
/// The prepared attention program owns the mapped value view and its output.
/// Each replay reads current cache and probability contents at fixed addresses.
pub struct PreparedPrefillPvTma {
    rows: i32,
    live: i32,
    capacity: i32,
    map: Box<[u8; 128]>,
}

impl PreparedPrefillPvTma {
    /// Encodes the live portion of the retained cache before graph capture.
    ///
    /// # Safety
    /// `value` points to the first BF16 element of a view with four KV heads
    /// and 256 features on the current context, at a 16-byte aligned address.
    /// Head stride is `capacity * 256` elements. Rows are a positive multiple
    /// of 64 and the live length fits a full K64 tile. The mapped storage must remain
    /// stable and live until the stream finishes its last use.
    pub unsafe fn prepare(
        value: *const c_void,
        rows: i32,
        live: i32,
        capacity: i32,
    ) -> Result<Option<Self>, LaunchError> {
        let mut map = Box::new([0; 128]);
        // SAFETY: The caller retains and validates the value-cache allocation.
        let code = unsafe {
            cuda_ffi::tau_prepare_prefill_pv_tma(
                value,
                live,
                capacity,
                map.as_mut_ptr().cast(),
            )
        };
        match code {
            0 => Ok(Some(Self {
                rows,
                live,
                capacity,
                map,
            })),
            -1 => Ok(None),
            code => Err(LaunchError {
                code,
                kernel: "BF16 prefill PV tensor-map preparation",
            }),
        }
    }

    /// Enqueues one PV chunk into the caller's reserved output without setup.
    ///
    /// # Safety
    /// `value` is the same retained view used to bind the map. Probability
    /// has 16 packed BF16 matrices of `rows` by `live` with a 16-byte aligned base.
    /// Output is a separate allocation for 16 packed BF16 matrices of
    /// `rows` by 256. Its base must be aligned to four bytes. The owning program
    /// keeps each buffer alive through all work on `stream`.
    pub unsafe fn launch(
        &self,
        probability: *const c_void,
        value: *const c_void,
        output: *mut c_void,
        stream: *mut c_void,
    ) -> Result<(), LaunchError> {
        // SAFETY: The caller owns the validated views and the reserved output.
        let code = unsafe {
            cuda_ffi::tau_launch_prefill_pv_tma(
                probability,
                value,
                output,
                self.rows,
                self.live,
                self.capacity,
                self.map.as_ptr().cast(),
                stream,
            )
        };
        if code == 0 {
            Ok(())
        } else {
            Err(LaunchError {
                code,
                kernel: "BF16 prefill PV",
            })
        }
    }
}

/// Writes the causal mask shared by every attention layer of a prompt chunk.
///
/// # Safety
/// Output is disjoint BF16 [rows,columns]; position is U32 [2], with the first
/// token's absolute position in word 1. Positive dimensions/product fit i32.
/// Storage belongs to stream's device and remains live until work completes.
pub unsafe fn launch_prefill_mask(
    output: *mut c_void,
    position: *const u32,
    rows: i32,
    columns: i32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: The caller validates the declared tensor/stream contract.
    let code = unsafe {
        cuda_ffi::tau_launch_prefill_mask(output, position, rows, columns, stream)
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "prepared prefill causal mask",
        })
    }
}

/// Rotates normalized BF16 query/key rows using FP32 coefficients, writing packed
/// head-major BF16 rows directly. FP8-model prefill replaces its separate layout,
/// widening, partial rotation, narrowing and non-rotary concatenation with this.
///
/// # Safety
/// Input is BF16 [1,heads,rows,dim], contiguous along features, with the declared
/// positive head/token strides. FP32 tables are packed [rows,rotary/2]. Output
/// is disjoint packed BF16 of the same shape. Dimensions/strides fit i32, rotary
/// is positive/even and at most dim, and every allocation outlives stream work.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_prefill_rotary(
    input: *const c_void,
    cosine: *const f32,
    sine: *const f32,
    output: *mut c_void,
    rows: i32,
    heads: i32,
    dim: i32,
    rotary: i32,
    head_stride: i32,
    token_stride: i32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: The tensor bridge validates all declared layouts and lifetimes.
    let code = unsafe {
        cuda_ffi::tau_launch_prefill_rotary(
            input,
            cosine,
            sine,
            output,
            rows,
            heads,
            dim,
            rotary,
            head_stride,
            token_stride,
            stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "BF16-storage prefill rotary",
        })
    }
}

/// Publishes normalized BF16 rows in their consuming layout after partial RoPE.
/// Query can write directly into packed QK inputs. Keys can write into the live
/// slots of the retained normal or transposed cache.
///
/// # Safety
/// Input and output are disjoint [1, heads, rows, dim] BF16 views with the
/// supplied positive strides. Input features are contiguous. Both packed
/// coefficient tables are [rows, rotary / 2] in FP32 when `fp32_coefficients`
/// is set and BF16 otherwise. All views must outlive work on the supplied stream.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_prefill_rotary_bf16_layout(
    input: *const c_void,
    cosine: *const c_void,
    sine: *const c_void,
    output: *mut c_void,
    rows: i32,
    heads: i32,
    dim: i32,
    rotary: i32,
    input_strides: [i32; 2],
    output_strides: [i32; 3],
    fp32_coefficients: bool,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: The registrar validated these views and owns their stream lifetime.
    let code = unsafe {
        cuda_ffi::tau_launch_prefill_rotary_bf16_layout(
            input,
            cosine,
            sine,
            output,
            rows,
            heads,
            dim,
            rotary,
            input_strides[0],
            input_strides[1],
            output_strides[0],
            output_strides[1],
            output_strides[2],
            i32::from(fp32_coefficients),
            stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "BF16 prefill rotary layout",
        })
    }
}

/// Appends the value projection directly into the writable retained slots.
///
/// # Safety
/// Input is packed BF16 [1, rows, heads, dim]. Output is disjoint BF16
/// [1, heads, rows, dim] with a validated head stride, token stride dim,
/// and contiguous features. Both buffers outlive work on the supplied stream.
pub unsafe fn launch_append_prefill_value(
    input: *const c_void,
    output: *mut c_void,
    rows: i32,
    heads: i32,
    dim: i32,
    output_head_stride: i32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: The registrar validated these views and owns their stream lifetime.
    let code = unsafe {
        cuda_ffi::tau_launch_append_prefill_value(
            input,
            output,
            rows,
            heads,
            dim,
            output_head_stride,
            stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "BF16 prefill value append",
        })
    }
}

/// Gates head-major attention output directly into token-major projection rows.
/// The supplied precision selects either FP32 or the ordinary BF16 arithmetic.
///
/// # Safety
/// Context is packed BF16 [1,heads,rows,dim] or [1,rows,heads,dim] when
/// `token_major` is enabled. Packed Q/gate is BF16
/// [1,rows,heads,2*dim]. Output is disjoint BF16 [1,rows,heads*dim]. Positive
/// dimensions/product fit i32, and buffers belong to stream and outlive its work.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_prefill_attention_gate(
    context: *const c_void,
    packed: *const c_void,
    output: *mut c_void,
    rows: i32,
    heads: i32,
    dim: i32,
    fp32_gate: bool,
    token_major: bool,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: The tensor bridge checks both packed layouts and the output extent.
    let code = unsafe {
        cuda_ffi::tau_launch_prefill_attention_gate(
            context,
            packed,
            output,
            rows,
            heads,
            dim,
            i32::from(fp32_gate),
            i32::from(token_major),
            stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "prefill attention output gate",
        })
    }
}

/// Fuses BF16 score scaling/masking, FP32 softmax and BF16 probability storage.
/// FP8-model prefill keeps its GEMMs and full-prefix normalization boundaries;
/// only intermediate layout/conversion buffers and launches are removed.
///
/// # Safety
/// Scores and output are identical or disjoint packed BF16 [1,heads,rows,columns].
/// The disjoint head-shared mask is BF16 [1,1,rows,columns]. Dimensions and
/// element count fit positive i32, and all buffers outlive stream work.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_prefill_attention_probabilities(
    scores: *const c_void,
    mask: *const c_void,
    output: *mut c_void,
    rows: i32,
    heads: i32,
    columns: i32,
    scale: u16,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: The tensor bridge validates packed layouts and the scalar policy.
    let code = unsafe {
        cuda_ffi::tau_launch_prefill_attention_probabilities(
            scores, mask, output, rows, heads, columns, scale, stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "prefill attention probabilities",
        })
    }
}

/// Enqueues causal BF16 attention into the prepared dense prefill context slot.
/// Each input has contiguous tokens within a head and may retain a larger head
/// stride than its live token count. The live cache ends at the final query.
///
/// # Safety
/// Q is BF16 [1, heads, rows, 256] and K/V are BF16 [1, 4, live, 256].
/// Head strides are measured in elements, with aligned inputs and strides.
/// Output is packed and writable. Scratch holds `workers * live * score_rows`
/// BF16 values. `score_rows` is 48 when sharing is requested with 16 query
/// heads, and 32 otherwise. Both writable ranges are disjoint from the inputs
/// and from each other.
/// The caller retains all views until the stream completes, on a device with
/// BF16 Tensor Cores.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_fused_prefill_attention_bf16(
    query: *const c_void,
    key: *const c_void,
    value: *const c_void,
    output: *mut c_void,
    scratch: *mut c_void,
    rows: i32,
    live: i32,
    heads: i32,
    head_strides: [i32; 3],
    workers: i32,
    shared_prefill_tile: bool,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    let [query_stride, key_stride, value_stride] = head_strides;
    // SAFETY: The prepared caller owns the validated stream and tensor views.
    let code = unsafe {
        cuda_ffi::tau_launch_fused_prefill_attention_bf16(
            query,
            key,
            value,
            output,
            scratch,
            rows,
            live,
            heads,
            query_stride,
            key_stride,
            value_stride,
            workers,
            i32::from(shared_prefill_tile),
            stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "fused BF16 prefill attention",
        })
    }
}

/// Writes token-major queries and appends new BF16 K/V directly to HND pages.
///
/// # Safety
/// The D256 projection views for the selected head counts, scale vectors, rotary tables,
/// and disjoint output buffers must be valid on `stream` through completion.
/// The two cache buffers must cover every page intersecting the appended rows.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_paged_prefill_prepare(
    qg: *const c_void,
    key: *const c_void,
    value: *const c_void,
    query_weight: *const c_void,
    key_weight: *const c_void,
    cos: *const c_void,
    sin: *const c_void,
    query: *mut c_void,
    cache_key: *mut c_void,
    cache_value: *mut c_void,
    rows: i32,
    offset: i32,
    rotary: i32,
    query_epsilon: f32,
    key_epsilon: f32,
    fp32_rope: i32,
    query_heads: i32,
    kv_heads: i32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: The caller owns the validated device views and stream lifetime.
    let code = unsafe {
        cuda_ffi::tau_launch_paged_prefill_prepare(
            qg,
            key,
            value,
            query_weight,
            key_weight,
            cos,
            sin,
            query,
            cache_key,
            cache_value,
            rows,
            offset,
            rotary,
            query_epsilon,
            key_epsilon,
            fp32_rope,
            query_heads,
            kv_heads,
            stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "paged prefill preparation",
        })
    }
}

/// Moves the live prefix into two retained head-major BF16 decode buffers.
///
/// # Safety
/// All four pointers are distinct, 16-byte-aligned D256 allocations with the selected KV heads.
/// Inputs use identity-mapped HND pages and cover `live` tokens. The linear
/// outputs each contain `capacity` token slots.
/// The stream orders conversion before readers of the linear buffers.
pub unsafe fn launch_paged_prefill_to_linear_kv(
    paged_key: *const c_void,
    paged_value: *const c_void,
    linear_key: *mut c_void,
    linear_value: *mut c_void,
    live: i32,
    capacity: i32,
    kv_heads: i32,
    stream: *mut c_void,
) -> Result<(), LaunchError> {
    // SAFETY: The caller retains and validates the page and decode buffers.
    let code = unsafe {
        cuda_ffi::tau_launch_paged_prefill_to_linear_kv(
            paged_key,
            paged_value,
            linear_key,
            linear_value,
            live,
            capacity,
            kv_heads,
            stream,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(LaunchError {
            code,
            kernel: "paged prefill KV handoff",
        })
    }
}
