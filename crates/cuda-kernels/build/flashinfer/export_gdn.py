"""Export the upstream FlashInfer GDN images and verify their TVM C ABI."""

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import cuda.bindings.driver as cuda_driver
import cutlass
from cutlass import cute
import flashinfer
from flashinfer.gdn_prefill import chunk_gated_delta_rule
from flashinfer.gdn_kernels.blackwell import gdn_prefill as blackwell
from flashinfer.gdn_kernels.delta_rule_dsl import delta_rule_sm90 as sm90
from flashinfer.gdn_kernels.delta_rule_dsl import delta_rule_sm120 as sm120
from flashinfer.utils import _get_cache_buf, get_device_sm_count
import torch
import tvm_ffi


TOKENS = 256
KEY_HEADS = 16
WIDTH = 128
SCALE = WIDTH ** -0.5
SPANS = (2, 3, 63, 64, 65, 127, 128, 129, 140, 191, 192, 193, 255, 256, 257,
         511, 512, 513, 1024, 1036, 1536, 2047, 2048)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, report):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def exact(a, b):
    return torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


def get_inputs(device, value_heads, tokens=TOKENS, length_dtype=torch.int64):
    # Use nontrivial state and gates so the same populated-state path is
    # exercised before exporting the compiled function. No fixture input or
    # host conversion is part of the timed experiment.
    generator = torch.Generator(device=device).manual_seed(1931)

    def random(shape, dtype, scale):
        return (torch.randn(shape, device=device, generator=generator) * scale).to(dtype)

    q = random((tokens, KEY_HEADS, WIDTH), torch.bfloat16, SCALE)
    k = random((tokens, KEY_HEADS, WIDTH), torch.bfloat16, SCALE)
    v = random((tokens, value_heads, WIDTH), torch.bfloat16, 0.125)
    initial = random((1, value_heads, WIDTH, WIDTH), torch.float32, 0.0625)
    alpha = torch.full((tokens, value_heads), 0.985, device=device, dtype=torch.float32)
    beta = torch.full_like(alpha, 0.2)
    lengths = torch.tensor([0, tokens], device=device, dtype=length_dtype)
    return q, k, v, initial, alpha, beta, lengths


def packed_args(q, k, v, out, alpha, beta, state, initial, workspace, lengths, stream):
    # The host argument views come from delta_rule_prefill_dsl. Keep the
    # shapes, strides, constants and explicit stream across the AOT boundary.
    tokens, value_heads, _ = v.shape
    if torch.cuda.get_device_capability(q.device) == (12, 0):
        maps, load_maps = workspace.split([workspace.numel() // 3, workspace.numel() * 2 // 3])
        map_args = (maps, load_maps)
    else:
        map_args = (workspace,)
    return (
        q.as_strided((tokens, WIDTH, KEY_HEADS), (KEY_HEADS * WIDTH, 1, WIDTH)),
        k.as_strided((WIDTH, tokens, KEY_HEADS), (1, KEY_HEADS * WIDTH, WIDTH)),
        v.as_strided((WIDTH, tokens, value_heads), (1, value_heads * WIDTH, WIDTH)),
        out.as_strided((WIDTH, tokens, value_heads), (1, value_heads * WIDTH, WIDTH)),
        alpha.reshape(-1), beta.reshape(-1), state, initial,
        None, None, None, *map_args, lengths, SCALE,
        KEY_HEADS, KEY_HEADS, value_heads, value_heads, 1, 1, 0, None, None, None, value_heads,
        cuda_driver.CUstream(stream.cuda_stream),
    )


def reference_case(device, value_heads, tokens=TOKENS, length_dtype=torch.int64):
    q, k, v, initial, alpha, beta, lengths = get_inputs(device, value_heads, tokens, length_dtype)
    out = torch.empty_like(v)
    state = torch.empty_like(initial)
    chunk_gated_delta_rule(
        q, k, v, alpha, beta, scale=SCALE, initial_state=initial,
        output_final_state=True, cu_seqlens=lengths, use_qk_l2norm_in_kernel=False,
        output=out, output_state=state, use_cp=False, backend="flashinfer",
    )
    assert torch.isfinite(out).all() and torch.isfinite(state).all()
    return (q, k, v, initial, alpha, beta, lengths), out, state


def export_image(compiled, output, name, entry_name, receipt_prefix=""):
    """Link the compiled device image and its pinned runtime libraries."""
    obj = output / f"{name}.o"
    shared = output / f"lib{name}.so"
    compiled.export_to_c(str(obj), function_name=entry_name)
    compiled_artifacts = []
    if isinstance(compiled.__cubin__, bytes):
        cubin = output / f"{name}.cubin"
        cubin.write_bytes(compiled.__cubin__)
        compiled_artifacts.append(cubin)
    elif isinstance(compiled.__cubin__, str) and Path(compiled.__cubin__).is_file():
        cubin = output / f"{name}.cubin"
        shutil.copyfile(compiled.__cubin__, cubin)
        compiled_artifacts.append(cubin)
    runtimes = [Path(lib).resolve() for lib in cute.runtime.find_runtime_libraries(enable_tvm_ffi=True)]
    assert any(lib.name.startswith("libtvm_ffi.so") for lib in runtimes), runtimes
    command = ["gcc", "-shared", "-Wl,-z,defs", "-o", str(shared), str(obj)]
    command.append("-Wl,-rpath,$ORIGIN")
    for runtime in runtimes:
        shutil.copy2(runtime, output / runtime.name)
    command.extend(str(output / lib.name) for lib in runtimes)
    write_json(output / f"{receipt_prefix}link-command.json", command)
    subprocess.run(command, check=True)
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", str(shared)], text=True)
    (output / f"{receipt_prefix}symbols.txt").write_text(symbols, encoding="utf-8")
    assert any(line.split()[-1] == f"__tvm_ffi_{entry_name}" for line in symbols.splitlines())

    return shared, (obj, shared, *compiled_artifacts), runtimes


def dsl_kernel(implementation):
    return implementation._get_prefill_kernel(
        True, True, True, False, cutlass.BFloat16,
        initial_state_dtype=torch.float32, state_dtype=torch.float32,
        checkpoint_state_dtype=torch.float32, use_state_indices=False,
        cu_seqlens_dtype=torch.int64, state_indices_dtype=None,
        checkpoint_cu_starts_dtype=None, state_inner_strides=None,
        init_state_inner_strides=None,
    )


def compile_sm90(heads):
    """Emit the pinned Hopper image with symbolic lengths and a fixed head grid."""
    tensor = cute.runtime.make_fake_tensor
    tokens = cute.sym_int64(symbol="tokens")
    gates = cute.sym_int64(symbol="gate_elements")
    n, d = KEY_HEADS, WIDTH
    bf16, f32, i32 = cutlass.BFloat16, cutlass.Float32, cutlass.Int32
    q = tensor(bf16, (tokens, d, n), (n*d, 1, d), assumed_align=16)
    k = tensor(bf16, (d, tokens, n), (1, n*d, d), assumed_align=16)
    v = tensor(bf16, (d, tokens, heads), (1, heads*d, d), assumed_align=16)
    gate = tensor(f32, (gates,), (1,), assumed_align=16)
    state = tensor(f32, (1, heads, d, d), (heads*d*d, d*d, d, 1), assumed_align=16)
    workspace = tensor(cutlass.Uint8, (cute.sym_int64(),), (1,), assumed_align=128)
    lengths = tensor(cutlass.Int64, (2,), (1,), assumed_align=8)
    return cute.compile[sm90._SM90_COMPILE_OPTIONS](
        dsl_kernel(sm90), q, k, v, v, gate, gate, state, state, None, None, None,
        workspace, lengths, f32(SCALE), i32(n), i32(n), i32(heads), i32(heads),
        i32(1), i32(1), i32(0), None, None, None, heads, cute.runtime.make_fake_stream(),
    )


def compile_blackwell(heads, sm_count):
    """Reuse the upstream compile closure with synthetic, host-side descriptors."""
    compiled_images = []

    def retain(_module, _name, compile_image, *, extra_key_files):
        assert extra_key_files
        compiled_images.append(compile_image())
        return lambda *args: None

    class Descriptor:
        """Record the layout marks before exposing fake global-memory operands."""

        def __init__(self, value, assumed_align):
            self.dtype = {torch.bfloat16: cutlass.BFloat16, torch.float32: cutlass.Float32,
                          torch.int32: cutlass.Int32, torch.int8: cutlass.Int8}[value.dtype]
            self.shape = list(value.shape)
            self.strides = tuple(value.stride())
            self.assumed_align = assumed_align

        def mark_layout_dynamic(self):
            return self

        def mark_compact_shape_dynamic(self, mode, stride_order, divisibility):
            assert stride_order == tuple(range(len(self.shape)))
            self.shape[mode] = cute.sym_int64(divisibility=divisibility)
            return self

        def build(self):
            return cute.runtime.make_fake_tensor(self.dtype, tuple(self.shape), self.strides,
                                                 assumed_align=self.assumed_align)

    class OfflineCompile:
        """Preserve the upstream compiler options and replace CUDA views with descriptors."""

        def __getitem__(self, options):
            def compile_with_fake_tensors(*args):
                return compile_image[options](*(arg.build() if isinstance(arg, Descriptor) else arg for arg in args))
            return compile_with_fake_tensors

    from flashinfer.gdn_kernels.device_target import GdnDeviceTarget
    arch = os.environ['CUTE_DSL_ARCH']
    target = GdnDeviceTarget(0, arch, 10, int(arch[-2]), sm_count, True)

    def compile_options(_device, *options):
        return (cute.GPUArch(arch), *options)

    compile_image = cute.compile
    q, k, v, initial, alpha, beta, lengths = get_inputs("cpu", heads, length_dtype=torch.int32)
    with (patch.object(blackwell, "get_num_sm", return_value=sm_count),
          patch.object(blackwell, "gdn_device_target", return_value=target),
          patch.object(blackwell, "gdn_compile_options", compile_options),
          patch.object(blackwell, "build_and_load_cute_dsl_kernel", retain),
          patch.object(blackwell, "from_dlpack", Descriptor),
          patch.object(blackwell.cute, "compile", OfflineCompile()),
          patch.object(blackwell.torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=0)),
          patch.object(blackwell.cuda, "CUstream", side_effect=lambda _: cute.runtime.make_fake_stream())):
        blackwell.chunk_gated_delta_rule_sm100(
            q, k, v, alpha, beta, torch.empty_like(v), lengths, initial,
            torch.empty_like(initial), SCALE,
        )
    assert len(compiled_images) == 1
    return compiled_images[0]


def compile_only(output, arch, sm_count):
    name = f"flashinfer_sm{arch}_gdn"
    artifacts = {}
    for heads in (32, 48):
        compiled = compile_sm90(heads) if arch == 90 else compile_blackwell(heads, sm_count)
        image = name + ("_48" if heads == 48 else "")
        _, files, runtimes = export_image(compiled, output, image, name, receipt_prefix=f"{image}-")
        artifacts.update({path.name: sha256(path) for path in (*files, *runtimes)})
    write_json(output / "image-compiled.json", {
        "passed": True, "verification": "compile-only", "arch": arch,
        "sm_count": sm_count, "value_heads": [32, 48], "max_tokens": 2048,
        "upstream_version": "0.7.6", "cutlass_dsl_version": "4.8.0",
        "compiler_backend": os.environ["CUTE_DSL_COMPILER_BACKEND"],
        "target": os.environ["CUTE_DSL_ARCH"], "artifacts_sha256": artifacts,
    })


def verify_replay(launch, tensors, expected_out, expected_state, arguments, stream):
    """Check complete writes, canaries and poisoned replay on both outputs."""
    output_size = expected_out.numel()
    buffer = torch.full((output_size + 128,), -13, dtype=expected_out.dtype, device=expected_out.device)
    out = buffer[:output_size].view_as(expected_out)
    canary = buffer[output_size:]
    state_size = expected_state.numel()
    state_buffer = torch.full((state_size + 128,), -17, dtype=expected_state.dtype, device=expected_state.device)
    state = state_buffer[:state_size].view_as(expected_state)
    state_canary = state_buffer[state_size:]
    call_args = arguments(tensors, out, state)
    launch(*call_args)
    stream.synchronize()
    assert exact(expected_out, out) and exact(expected_state, state)
    assert (canary == -13).all() and (state_canary == -17).all(), "GDN wrote beyond an output"
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        launch(*call_args)
    out.fill_(float("nan"))
    state.fill_(float("nan"))
    graph.replay()
    stream.synchronize()
    assert exact(expected_out, out) and exact(expected_state, state)
    assert (canary == -13).all() and (state_canary == -17).all(), "GDN replay wrote beyond an output"


def export_blackwell(output, device, stream, sm_count, package, arch):
    """Export each static value-head geometry from the upstream Blackwell compile."""
    images = []
    for heads in (32, 48):
        compiled_images = []

        def retain_compiled(_module, _name, compile_image, *, extra_key_files):
            # Reuse the exact upstream compile closure. Retain the function
            # object for AOT output even when the upstream on-disk cache exists.
            assert extra_key_files
            compiled = compile_image()
            compiled_images.append(compiled)
            return compiled

        with patch.object(blackwell, "build_and_load_cute_dsl_kernel", retain_compiled):
            cases = [reference_case(device, heads, tokens, torch.int32) for tokens in SPANS]
        stream.synchronize()
        assert len(compiled_images) == 1, "expected one dynamic-token Blackwell image per head layout"
        name = f"flashinfer_sm{arch}_gdn" + ("_48" if heads == 48 else "")
        entry = f"flashinfer_sm{arch}_gdn"
        shared, artifacts, runtimes = export_image(
            compiled_images[0], output, name, entry, receipt_prefix=f"{name}-",
        )
        module = tvm_ffi.load_module(shared)
        launch = getattr(module, entry)
        workspace_size = blackwell.GatedDeltaNetChunkedKernel.get_workspace_size(
            sm_count, 1, KEY_HEADS, heads, True,
        )
        assert workspace_size == sm_count * 4 * 128
        workspace = torch.empty(workspace_size, device=device, dtype=torch.int8)

        def arguments(tensors, out, state):
            q, k, v, initial, alpha, beta, lengths = tensors
            return (
                q, k, v, alpha, beta, out, lengths, initial, state,
                None, None, None, None, None, None, 0, SCALE, workspace,
                cuda_driver.CUstream(stream.cuda_stream),
            )

        for tensors, expected_out, expected_state in cases:
            verify_replay(launch, tensors, expected_out, expected_state, arguments, stream)
        images.append({
            "value_heads": heads,
            "workspace_bytes": workspace_size,
            "object": f"{name}.o",
            "library": shared.name,
            "c_symbol": f"__tvm_ffi_{entry}",
            "sha256": {path.name: sha256(path) for path in artifacts},
        })
    blackwell_dir = package / "gdn_kernels/blackwell"
    include = Path(tvm_ffi.__file__).resolve().parent / "include"
    write_json(output / "complete.json", {
        "passed": True,
        "arch": arch,
        "sm_count": sm_count,
        "upstream_version": "0.7.6",
        "cutlass_dsl_version": "4.8.0",
        "compiler_backend": os.environ["CUTE_DSL_COMPILER_BACKEND"],
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "backend": "flashinfer",
        "context_parallel": False,
        "contiguous_fp32_state_layout": "V,K",
        "geometries": [[tokens, KEY_HEADS, heads, WIDTH] for heads in (32, 48) for tokens in SPANS],
        "exact_eager_and_graph_vs_upstream": True,
        "images": images,
        "source_sha256": {path.name: sha256(path) for path in (
            blackwell_dir / "gdn_prefill.py",
            blackwell_dir / "gated_delta_net_chunked.py",
            blackwell_dir / "gated_delta_net_tile_scheduler.py",
        )},
        "ffi_header_sha256": {str(path): sha256(path) for path in (
            include / "tvm/ffi/c_api.h", include / "dlpack/dlpack.h",
        )},
        "runtime_sha256": {str(path): sha256(path) for path in runtimes},
    })


def verify_linked_launchers(output, device, stream, sm_count, arch, compile_only=False):
    """Exercise each Rust launcher against its independently checked TVM image."""
    blackwell_image = arch in (100, 103)
    map_bytes_per_sm = 512 if blackwell_image else 384 if arch == 120 else 128
    map_bytes = sm_count * map_bytes_per_sm
    length_dtype = torch.int32 if blackwell_image else torch.int64
    entry = f"flashinfer_sm{arch}_gdn"
    checks = []
    for heads in ((32,) if arch == 120 else (32, 48)):
        suffix = "_48" if heads == 48 else ""
        image_suffix = suffix if blackwell_image or (compile_only and arch == 90) else ""
        image = tvm_ffi.load_module(output / f"lib{entry}{image_suffix}.so")
        image_launch = getattr(image, entry)
        library = output / f"libtau_flashinfer_gdn{suffix}.so"
        launcher = ctypes.CDLL(str(library))
        assert launcher.tau_flashinfer_gdn_abi_version() == 3
        assert launcher.tau_flashinfer_gdn_max_tokens() == 2048
        assert launcher.tau_flashinfer_gdn_arch() == arch
        assert launcher.tau_flashinfer_gdn_value_heads() == heads
        if blackwell_image:
            assert launcher.tau_flashinfer_gdn_sm_count() == sm_count
        else:
            # The SM90 and SM120 launchers size tensor maps from the live GPU.
            required_sms = getattr(launcher, "tau_flashinfer_gdn_sm_count", None)
            assert required_sms is None or required_sms() == 0
        workspace = torch.empty(map_bytes, device=device, dtype=torch.int8)
        # Scope the Rust check to the same 128-byte pointer alignment Tau's
        # native adapter guarantees. Four maps per SM do not require 512-byte
        # pointer alignment for the first descriptor.
        storage = torch.empty(workspace.numel() + 128, device=device, dtype=torch.int8)
        offset = 128 if storage.data_ptr() % 512 == 0 else 0
        candidate_workspace = storage.narrow(0, offset, workspace.numel())
        assert candidate_workspace.data_ptr() % 128 == 0
        assert candidate_workspace.data_ptr() % 512 != 0
        for tokens in SPANS:
            symbol = "tau_flashinfer_gdn_launch_prefill"
            tensors = get_inputs(device, heads, tokens, length_dtype)
            q, k, v, initial, alpha, beta, lengths = tensors
            expected_out, expected_state = torch.empty_like(v), torch.empty_like(initial)
            if blackwell_image:
                image_launch(
                    q, k, v, alpha, beta, expected_out, lengths, initial, expected_state,
                    None, None, None, None, None, None, 0, SCALE, workspace,
                    cuda_driver.CUstream(stream.cuda_stream),
                )
            else:
                image_launch(*packed_args(q, k, v, expected_out, alpha, beta, expected_state,
                                         initial, workspace, lengths, stream))
            if compile_only:
                _, upstream_out, upstream_state = reference_case(device, heads, tokens, length_dtype)
                assert exact(upstream_out, expected_out) and exact(upstream_state, expected_state)
            launch = getattr(launcher, symbol)
            launch.argtypes = [ctypes.c_void_p] * 10 + [
                ctypes.c_float, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            launch.restype = ctypes.c_int

            def arguments(tensors, output_view, state):
                q, k, v, initial, alpha, beta, lengths = tensors
                operands = (q, k, v, output_view, alpha, beta, state, initial,
                            candidate_workspace, lengths)
                return (
                    *(view.data_ptr() for view in operands), SCALE, stream.cuda_stream,
                    device.index, candidate_workspace.numel(), tokens,
                )

            def checked_launch(*args):
                code = launch(*args)
                assert code == 0, (symbol, heads, code)

            verify_replay(checked_launch, tensors, expected_out, expected_state, arguments, stream)
            if not blackwell_image and tokens == 2:
                valid = arguments(tensors, expected_out, expected_state)
                for invalid in (0, 1, 2049):
                    assert launch(*valid[:-1], invalid) != 0, (symbol, heads, invalid)
                for bad_workspace, bad_size in ((valid[8] + 1, map_bytes), (valid[8], 0),
                                                (valid[8], 257 * map_bytes_per_sm)):
                    invalid = (*valid[:8], bad_workspace, *valid[9:13], bad_size, tokens)
                    assert launch(*invalid) != 0, (symbol, heads, bad_workspace, bad_size)
            checks.append({
                "tokens": tokens, "value_heads": heads, "exact": True,
                "workspace_alignment_mod512": candidate_workspace.data_ptr() % 512,
            })
    write_json(output / "launchers-verified.json", {"arch": arch, "sm_count": sm_count, "cases": checks})


def main():
    if not __debug__:
        raise RuntimeError("FlashInfer export verification requires Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen-package", type=Path, required=True)
    parser.add_argument("--arch", choices=("90", "100", "103", "120"), required=True)
    parser.add_argument("--verify-launchers", action="store_true")
    parser.add_argument("--verify-compiled", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--sm-count", type=int)
    args = parser.parse_args()
    package = args.frozen_package.resolve()
    assert Path(flashinfer.__file__).resolve().parent == package, flashinfer.__file__
    assert importlib.metadata.version("flashinfer-python") == "0.7.6"
    assert importlib.metadata.version("nvidia-cutlass-dsl") == "4.8.0"
    arch = int(args.arch)
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    if args.compile_only:
        compile_only(args.output, arch, args.sm_count)
        return
    assert torch.cuda.get_device_capability() == divmod(arch, 10)
    implementation = sm90 if arch == 90 else sm120
    name = f"flashinfer_sm{arch}_gdn"
    symbol = f"__tvm_ffi_{name}"
    value_head_counts = (32, 48) if arch == 90 else (32,)
    device = torch.device("cuda", torch.cuda.current_device())
    sm_count = get_device_sm_count(device)
    stream = torch.cuda.Stream(device=device)
    if args.verify_compiled:
        with torch.cuda.stream(stream):
            verify_linked_launchers(args.output, device, stream, sm_count, arch, compile_only=True)
        return
    if arch in (100, 103):
        with torch.cuda.stream(stream):
            if args.verify_launchers:
                verify_linked_launchers(args.output, device, stream, sm_count, arch)
            else:
                export_blackwell(args.output, device, stream, sm_count, package, arch)
        return
    if args.verify_launchers:
        with torch.cuda.stream(stream):
            verify_linked_launchers(args.output, device, stream, sm_count, arch)
        return

    with torch.cuda.stream(stream):
        kernel = dsl_kernel(implementation)
        compiled = None

        def retain_compile(implementation, *args, compile_options):
            # The upstream cache returns a callable TVM function. The exporter
            # also needs the compiler object to write the standalone image.
            nonlocal compiled
            assert compiled is None
            compiled = cute.compile[compile_options](implementation, *args)
            return compiled

        tested_lengths = SPANS
        with (patch.object(implementation, "cached_compile", retain_compile),
              patch.object(implementation, "get_cached_compile", lambda *_: compiled)):
            cases = [reference_case(device, heads, tokens)
                     for heads in value_head_counts for tokens in tested_lengths]
        stream.synchronize()
        assert compiled is not None, f"the public FlashInfer call missed the frozen SM{arch} route"

        shared, artifacts, runtimes = export_image(compiled, args.output, name, name)

        # This is the same exported C symbol used by the Rust runner. Test
        # the warm launch and graph replay on separate result allocations.
        module = tvm_ffi.load_module(shared)
        exported = getattr(module, name)
        workspace_bytes = sm_count * (384 if arch == 120 else 128)
        workspace = _get_cache_buf("tau_export_tensormaps", workspace_bytes, device)
        def arguments(tensors, out, state):
            q, k, v, initial, alpha, beta, lengths = tensors
            return packed_args(
                q, k, v, out, alpha, beta, state, initial, workspace, lengths, stream,
            )

        for tensors, expected_out, expected_state in cases:
            verify_replay(exported, tensors, expected_out, expected_state, arguments, stream)

    include = Path(tvm_ffi.__file__).resolve().parent / "include"
    headers = [include / "tvm/ffi/c_api.h", include / "dlpack/dlpack.h"]
    source = [Path(implementation.__file__), package / "gdn_prefill.py"]
    write_json(args.output / "complete.json", {
        "passed": True,
        "upstream_version": "0.7.6",
        "cutlass_dsl_version": "4.8.0",
        "compiler_backend": os.environ["CUTE_DSL_COMPILER_BACKEND"],
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "backend": "flashinfer",
        "context_parallel": False,
        "contiguous_fp32_state_layout": "V,K",
        "arch": arch,
        "geometries": [[tokens, KEY_HEADS, heads, WIDTH]
                       for heads in value_head_counts for tokens in tested_lengths],
        "workspace_bytes": workspace_bytes,
        "kernel": type(kernel).__name__,
        "export_name": name,
        "c_symbol": symbol,
        "ffi_arg_count": 27 if arch == 120 else 26,
        "exact_eager_and_graph_vs_upstream": True,
        "source_sha256": {str(path): sha256(path) for path in source},
        "ffi_header_sha256": {str(path): sha256(path) for path in headers},
        "runtime_sha256": {str(path): sha256(path) for path in runtimes},
        "output_sha256": {path.name: sha256(path) for path in [
            *artifacts, *(args.output / lib.name for lib in runtimes),
        ]},
    })


if __name__ == "__main__":
    main()
