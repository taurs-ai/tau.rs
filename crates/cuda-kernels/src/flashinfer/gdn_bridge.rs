//! Host-side launcher for one architecture and value-head geometry of a GDN image.
//!
//! The vendor build recipe compiles this boundary alongside the exported image.

use std::ffi::{c_int, c_void};
use std::mem::{align_of, offset_of, size_of};
use std::ptr;

const CUDA_DEVICE: c_int = 2;
const TVM_NONE: c_int = 0;
const TVM_INT: c_int = 1;
const TVM_FLOAT: c_int = 3;
const TVM_OPAQUE_POINTER: c_int = 4;
const TVM_TENSOR_POINTER: c_int = 7;
const INVALID_INPUT: c_int = 1;
const UNEXPECTED_RETURN: c_int = 2;
const BLACKWELL: bool = cfg!(any(flashinfer_sm = "100", flashinfer_sm = "103"));
const MAP_ALIGNMENT: usize = 128;
const RTX: bool = cfg!(flashinfer_sm = "120");
const MAP_BYTES: c_int = if BLACKWELL { 4 * 128 } else if RTX { 3 * 128 } else { 128 };
#[cfg(any(flashinfer_sm = "100", flashinfer_sm = "103"))]
const BUILD_SMS: c_int =
    match c_int::from_str_radix(env!("TAU_FLASHINFER_BUILD_SMS"), 10) {
        Ok(sms) if sms >= VALUE_HEADS as c_int && sms <= 256 => sms,
        _ => panic!("unsupported SM count for the FlashInfer image"),
    };
#[cfg(not(any(flashinfer_sm = "100", flashinfer_sm = "103")))]
const BUILD_SMS: c_int = 0;
const MAX_SPAN: c_int = 2048;
const KEY_HEADS: i64 = 16;
const WIDTH: i64 = 128;
const VALUE_HEADS: i64 = if cfg!(flashinfer_wide) { 48 } else { 32 };

/// Describes the scalar type of a borrowed tensor for the packed C ABI.
#[repr(C)]
struct TensorDtype {
    code: u8,
    bits: u8,
    lanes: u16,
}

/// Holds an operand view during the launch. The caller owns its CUDA storage.
/// The packed helper reads the shape and strides synchronously and only uses
/// the CUDA allocation after the host call returns.
#[repr(C)]
struct TensorView {
    data: *mut c_void,
    device_type: c_int,
    device_id: c_int,
    ndim: c_int,
    dtype: TensorDtype,
    shape: *const i64,
    strides: *const i64,
    byte_offset: u64,
}

impl TensorView {
    fn new<const N: usize>(
        data: *mut c_void,
        device_id: c_int,
        code: u8,
        bits: u8,
        shape: &[i64; N],
        strides: &[i64; N],
    ) -> Self {
        Self {
            data,
            device_type: CUDA_DEVICE,
            device_id,
            ndim: N as c_int,
            dtype: TensorDtype {
                code,
                bits,
                lanes: 1,
            },
            shape: shape.as_ptr(),
            strides: strides.as_ptr(),
            byte_offset: 0,
        }
    }
}

/// Holds the value selected by the adjacent packed argument type index.
#[repr(C)]
#[derive(Clone, Copy)]
union PackedValue {
    integer: i64,
    float: f64,
    pointer: *const c_void,
}

/// Holds one temporary launch argument or the packed helper's return value.
/// Rust owns these entries and the tensor view metadata until the call returns.
#[repr(C)]
#[derive(Clone, Copy)]
struct PackedArgument {
    type_index: c_int,
    zero_padding: u32,
    value: PackedValue,
}

impl PackedArgument {
    const NONE: Self = Self {
        type_index: TVM_NONE,
        zero_padding: 0,
        value: PackedValue { integer: 0 },
    };

    fn tensor(view: &TensorView) -> Self {
        Self {
            type_index: TVM_TENSOR_POINTER,
            zero_padding: 0,
            value: PackedValue {
                pointer: ptr::from_ref(view).cast(),
            },
        }
    }

    fn integer(integer: i64) -> Self {
        Self {
            type_index: TVM_INT,
            zero_padding: 0,
            value: PackedValue { integer },
        }
    }

    fn float(float: f64) -> Self {
        Self {
            type_index: TVM_FLOAT,
            zero_padding: 0,
            value: PackedValue { float },
        }
    }

    fn opaque(pointer: *const c_void) -> Self {
        Self {
            type_index: TVM_OPAQUE_POINTER,
            zero_padding: 0,
            value: PackedValue { pointer },
        }
    }
}

// Check the Linux CUDA/TVM ABI against the same constants as abi_check.c.
const _: () = {
    assert!(size_of::<TensorDtype>() == 4);
    assert!(size_of::<TensorView>() == 48);
    assert!(align_of::<TensorView>() == 8);
    assert!(offset_of!(TensorView, device_type) == 8);
    assert!(offset_of!(TensorView, ndim) == 16);
    assert!(offset_of!(TensorView, dtype) == 20);
    assert!(offset_of!(TensorView, shape) == 24);
    assert!(offset_of!(TensorView, strides) == 32);
    assert!(offset_of!(TensorView, byte_offset) == 40);
    assert!(size_of::<PackedArgument>() == 16);
    assert!(align_of::<PackedArgument>() == 8);
    assert!(offset_of!(PackedArgument, value) == 8);
};

#[cfg_attr(all(flashinfer_sm = "90", not(flashinfer_sm90_wide_image)), link(name = "flashinfer_sm90_gdn"))]
#[cfg_attr(flashinfer_sm90_wide_image, link(name = "flashinfer_sm90_gdn_48"))]
#[cfg_attr(all(flashinfer_sm = "100", not(flashinfer_wide)), link(name = "flashinfer_sm100_gdn"))]
#[cfg_attr(all(flashinfer_sm = "100", flashinfer_wide), link(name = "flashinfer_sm100_gdn_48"))]
#[cfg_attr(
    all(flashinfer_sm = "103", not(flashinfer_wide)),
    link(name = "flashinfer_sm103_gdn")
)]
#[cfg_attr(
    all(flashinfer_sm = "103", flashinfer_wide),
    link(name = "flashinfer_sm103_gdn_48")
)]
#[cfg_attr(
    not(any(flashinfer_sm = "90", flashinfer_sm = "100", flashinfer_sm = "103")),
    link(name = "flashinfer_sm120_gdn")
)]
unsafe extern "C" {
    #[cfg_attr(flashinfer_sm = "90", link_name = "__tvm_ffi_flashinfer_sm90_gdn")]
    #[cfg_attr(flashinfer_sm = "100", link_name = "__tvm_ffi_flashinfer_sm100_gdn")]
    #[cfg_attr(flashinfer_sm = "103", link_name = "__tvm_ffi_flashinfer_sm103_gdn")]
    #[cfg_attr(
        not(any(flashinfer_sm = "90", flashinfer_sm = "100", flashinfer_sm = "103")),
        link_name = "__tvm_ffi_flashinfer_sm120_gdn"
    )]
    fn launch_image(
        self_handle: *mut c_void,
        args: *const PackedArgument,
        count: c_int,
        result: *mut PackedArgument,
    ) -> c_int;
}

fn is_aligned(pointer: *mut c_void, bytes: usize) -> bool {
    !pointer.is_null() && pointer.addr().is_multiple_of(bytes)
}

/// Enqueues a real-length BF16 prefill span on the caller's CUDA stream.
///
/// # Safety
/// All views must be live CUDA allocations on `device_id`. Q/K contain
/// `[tokens,16,128]` BF16, V/output contain `[tokens,H,128]` BF16, and
/// alpha/beta contain `[tokens,H]` FP32. Initial/final V,K states are
/// disjoint FP32 buffers of shape `[1,H,128,128]`. Lengths contain
/// `[0,tokens]`, using I32 for SM100/SM103 and I64 for SM90/SM120.
/// The tensor-map workspace and stream follow the exported image contract.
/// The caller retains every allocation until its stream completes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tau_flashinfer_gdn_launch_prefill(
    q: *mut c_void,
    k: *mut c_void,
    v: *mut c_void,
    output: *mut c_void,
    alpha: *mut c_void,
    beta: *mut c_void,
    final_state: *mut c_void,
    initial_state: *mut c_void,
    tensormaps: *mut c_void,
    cu_seqlens: *mut c_void,
    scale: f32,
    stream: *mut c_void,
    device_id: c_int,
    workspace_bytes: c_int,
    tokens: c_int,
) -> c_int {
    if !(2..=MAX_SPAN).contains(&tokens) {
        return INVALID_INPUT;
    }
    launch_prefill(
        i64::from(tokens),
        q,
        k,
        v,
        output,
        alpha,
        beta,
        final_state,
        initial_state,
        tensormaps,
        cu_seqlens,
        scale,
        stream,
        device_id,
        workspace_bytes,
    )
}

// All descriptor extents are determined by the active span.
#[allow(clippy::too_many_arguments)]
fn launch_prefill(
    tokens: i64,
    q: *mut c_void,
    k: *mut c_void,
    v: *mut c_void,
    output: *mut c_void,
    alpha: *mut c_void,
    beta: *mut c_void,
    final_state: *mut c_void,
    initial_state: *mut c_void,
    tensormaps: *mut c_void,
    cu_seqlens: *mut c_void,
    scale: f32,
    stream: *mut c_void,
    device_id: c_int,
    workspace_bytes: c_int,
) -> c_int {
    let aligned = [q, k, v, output, alpha, beta, final_state, initial_state]
        .iter()
        .all(|&pointer| is_aligned(pointer, 16));
    if !aligned
        || !is_aligned(tensormaps, MAP_ALIGNMENT)
        || !is_aligned(cu_seqlens, 8)
        || final_state == initial_state
        || device_id < 0
        || workspace_bytes < MAP_BYTES * VALUE_HEADS as c_int
        || workspace_bytes > MAP_BYTES * 256
        || workspace_bytes % MAP_BYTES != 0
        || (BLACKWELL && workspace_bytes != MAP_BYTES * BUILD_SMS)
        || !scale.is_finite()
        || (BLACKWELL && scale == 0.0)
    {
        return INVALID_INPUT;
    }

    let (shape_q, strides_q, shape_k, strides_k, shape_vo, strides_vo) = if BLACKWELL {
        (
            [tokens, KEY_HEADS, WIDTH],
            [KEY_HEADS * WIDTH, WIDTH, 1],
            [tokens, KEY_HEADS, WIDTH],
            [KEY_HEADS * WIDTH, WIDTH, 1],
            [tokens, VALUE_HEADS, WIDTH],
            [VALUE_HEADS * WIDTH, WIDTH, 1],
        )
    } else {
        (
            [tokens, WIDTH, KEY_HEADS],
            [KEY_HEADS * WIDTH, 1, WIDTH],
            [WIDTH, tokens, KEY_HEADS],
            [1, KEY_HEADS * WIDTH, WIDTH],
            [WIDTH, tokens, VALUE_HEADS],
            [1, VALUE_HEADS * WIDTH, WIDTH],
        )
    };
    let shape_state = [1, VALUE_HEADS, WIDTH, WIDTH];
    let strides_state = [VALUE_HEADS * WIDTH * WIDTH, WIDTH * WIDTH, WIDTH, 1];
    let shape_maps = [i64::from(if RTX { workspace_bytes / 3 } else { workspace_bytes })];
    let q = TensorView::new(q, device_id, 4, 16, &shape_q, &strides_q);
    let k = TensorView::new(k, device_id, 4, 16, &shape_k, &strides_k);
    let v = TensorView::new(v, device_id, 4, 16, &shape_vo, &strides_vo);
    let o = TensorView::new(output, device_id, 4, 16, &shape_vo, &strides_vo);
    let final_state =
        TensorView::new(final_state, device_id, 2, 32, &shape_state, &strides_state);
    let initial_state = TensorView::new(
        initial_state,
        device_id,
        2,
        32,
        &shape_state,
        &strides_state,
    );
    let map_dtype = if BLACKWELL { 0 } else { 1 };
    let length_bits = if BLACKWELL { 32 } else { 64 };
    let maps = TensorView::new(tensormaps, device_id, map_dtype, 8, &shape_maps, &[1]);
    let lengths = TensorView::new(cu_seqlens, device_id, 0, length_bits, &[2], &[1]);

    if BLACKWELL {
        let gate_shape = [tokens, VALUE_HEADS];
        let gate_strides = [VALUE_HEADS, 1];
        let alpha =
            TensorView::new(alpha, device_id, 2, 32, &gate_shape, &gate_strides);
        let beta = TensorView::new(beta, device_id, 2, 32, &gate_shape, &gate_strides);
        // The Blackwell kernel consumes token-major operands, packed V,K
        // state, I32 sequence lengths and no indices or checkpoints.
        return call_image(&[
            PackedArgument::tensor(&q),
            PackedArgument::tensor(&k),
            PackedArgument::tensor(&v),
            PackedArgument::tensor(&alpha),
            PackedArgument::tensor(&beta),
            PackedArgument::tensor(&o),
            PackedArgument::tensor(&lengths),
            PackedArgument::tensor(&initial_state),
            PackedArgument::tensor(&final_state),
            PackedArgument::NONE,
            PackedArgument::NONE,
            PackedArgument::NONE,
            PackedArgument::NONE,
            PackedArgument::NONE,
            PackedArgument::NONE,
            PackedArgument::integer(0),
            PackedArgument::float(f64::from(scale)),
            PackedArgument::tensor(&maps),
            PackedArgument::opaque(stream),
        ]);
    }

    let gate_shape = [tokens * VALUE_HEADS];
    let alpha = TensorView::new(alpha, device_id, 2, 32, &gate_shape, &[1]);
    let beta = TensorView::new(beta, device_id, 2, 32, &gate_shape, &[1]);
    // Optional state indices and checkpoint operands are absent. For this
    // artifact, one sequence contributes one CTA per value head and no checkpoints.
    // SM120 stores two tail-load maps and one output map per SM. The caller
    // provides their combined storage under ABI 3.
    let shape_load_maps = [i64::from(workspace_bytes / 3) * 2];
    let load_maps_ptr = tensormaps.cast::<u8>().wrapping_add(workspace_bytes as usize / 3);
    let load_maps = TensorView::new(load_maps_ptr.cast(), device_id, map_dtype, 8, &shape_load_maps, &[1]);
    let base = [
        PackedArgument::tensor(&q),
        PackedArgument::tensor(&k),
        PackedArgument::tensor(&v),
        PackedArgument::tensor(&o),
        PackedArgument::tensor(&alpha),
        PackedArgument::tensor(&beta),
        PackedArgument::tensor(&final_state),
        PackedArgument::tensor(&initial_state),
        PackedArgument::NONE,
        PackedArgument::NONE,
        PackedArgument::NONE,
        PackedArgument::tensor(&maps),
    ];
    let tail = [
        PackedArgument::tensor(&lengths),
        PackedArgument::float(f64::from(scale)),
        PackedArgument::integer(KEY_HEADS),
        PackedArgument::integer(KEY_HEADS),
        PackedArgument::integer(VALUE_HEADS),
        PackedArgument::integer(VALUE_HEADS),
        PackedArgument::integer(1),
        PackedArgument::integer(1),
        PackedArgument::integer(0),
        PackedArgument::NONE,
        PackedArgument::NONE,
        PackedArgument::NONE,
        PackedArgument::integer(VALUE_HEADS),
        PackedArgument::opaque(stream),
    ];
    if RTX {
        let mut args = [PackedArgument::NONE; 27];
        args[..base.len()].copy_from_slice(&base);
        args[base.len()] = PackedArgument::tensor(&load_maps);
        args[base.len() + 1..].copy_from_slice(&tail);
        call_image(&args)
    } else {
        let mut args = [PackedArgument::NONE; 26];
        args[..base.len()].copy_from_slice(&base);
        args[base.len()..].copy_from_slice(&tail);
        call_image(&args)
    }
}

// The image consumes packed descriptors synchronously. Device storage
// remains owned by the caller until all GPU work on the stream completes.
fn call_image(args: &[PackedArgument]) -> c_int {
    let mut result = PackedArgument::NONE;
    // The packed launcher consumes the host descriptors during this call and
    // enqueues GPU work against the caller-owned device buffers.
    let status = unsafe {
        launch_image(
            ptr::null_mut(),
            args.as_ptr(),
            args.len() as c_int,
            &mut result,
        )
    };
    if status == 0 && result.type_index != TVM_NONE {
        return UNEXPECTED_RETURN;
    }
    status
}

/// Identifies the variable-length BF16 and FP32 recurrent-state ABI.
#[unsafe(no_mangle)]
pub extern "C" fn tau_flashinfer_gdn_abi_version() -> u32 {
    3
}

/// Reports the maximum live length of the variable-length entry point.
#[unsafe(no_mangle)]
pub extern "C" fn tau_flashinfer_gdn_max_tokens() -> u32 {
    MAX_SPAN as u32
}

/// Identifies the device architecture that can load the compiled image.
#[unsafe(no_mangle)]
pub extern "C" fn tau_flashinfer_gdn_arch() -> u32 {
    if cfg!(flashinfer_sm = "100") {
        100
    } else if BLACKWELL {
        103
    } else if cfg!(flashinfer_sm = "90") {
        90
    } else {
        120
    }
}

/// Identifies the value-head layout the packed launcher accepts.
#[unsafe(no_mangle)]
pub extern "C" fn tau_flashinfer_gdn_value_heads() -> u32 {
    VALUE_HEADS as u32
}

/// Identifies the fixed SM count of the Blackwell persistent scheduler.
#[cfg(any(flashinfer_sm = "100", flashinfer_sm = "103"))]
#[unsafe(no_mangle)]
pub extern "C" fn tau_flashinfer_gdn_sm_count() -> u32 {
    BUILD_SMS as u32
}
