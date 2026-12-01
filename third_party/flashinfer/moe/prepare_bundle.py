#!/usr/bin/env python3
"""Prepare the pinned standalone BF16 MoE bundle for an isolated Tau checkout."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
WHEEL = "flashinfer_python-0.7.6-py3-none-any.whl"
WHEEL_URL = "https://files.pythonhosted.org/packages/b9/21/aecb0936639aab5dfbf5e6b15fc9a4c73e89f7b5fbb92b8bf41da68b126a/" + WHEEL
WHEEL_HASH = "09384212478e110c8fa8c3bdf858d964f6182b7ea5d5ad5cd5f93dfba5e2dd6c"
ARTIFACTS = (
    "https://edge.urm.nvidia.com/artifactory/sw-kernelinferencelibrary-public-generic-local/"
)


def download(url, destination, expected):
    if destination.is_file():
        with destination.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == expected:
                return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(destination.suffix + ".partial")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=45) as response, temp.open("wb") as output:
                shutil.copyfileobj(response, output)
            with temp.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected:
                raise RuntimeError(f"SHA256 mismatch for {url}")
            temp.replace(destination)
            return
        except (OSError, RuntimeError):
            temp.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def stage_cubins(output):
    manifest = ROOT / "bf16-cubins.sha256"

    def stage(row):
        digest, path = row.split()
        download(ARTIFACTS + path, output / "cubins" / path, digest)

    with ThreadPoolExecutor(max_workers=6) as pool:
        count = sum(1 for _ in pool.map(stage, manifest.read_text().splitlines()))
    shutil.copy2(manifest, output / manifest.name)
    print(f"Verified {count} BF16 cubins in {output}", flush=True)


def build(args, output):
    import tvm_ffi

    if importlib.metadata.version("apache-tvm-ffi") != "0.1.11":
        raise RuntimeError("the standalone bundle requires apache-tvm-ffi 0.1.11")
    tvm = Path(tvm_ffi.__file__).resolve().parent
    upstream = args.work / "upstream"
    wheel = upstream / WHEEL
    download(WHEEL_URL, wheel, WHEEL_HASH)
    unpacked = upstream / "wheel"
    stamp = upstream / "flashinfer-source-identity"
    identity = f"{WHEEL_HASH} observe_stages={args.observe_stages}"
    if stamp.is_file() and stamp.read_text() != identity:
        raise RuntimeError("select a fresh work directory for different build inputs")
    if not stamp.is_file():
        with ZipFile(wheel) as archive:
            archive.extractall(unpacked)
    if args.observe_stages and not stamp.is_file():
        source = unpacked / "flashinfer/data/csrc/trtllm_fused_moe_kernel_launcher.cu"
        contents = source.read_text()
        start = contents.index("Array<Optional<Tensor>> trtllm_bf16_moe(")
        end = contents.index("Array<Optional<Tensor>> trtllm_fp8_per_tensor_scale_moe(", start)
        original = "/*use_deep_seek_fp8=*/false, gemm1_lora_delta.has_value())"
        observed = contents[start:end]
        if observed.count(original) != 1:
            raise RuntimeError("the pinned BF16 activation return site changed")
        source.write_text(contents[:start] + observed.replace(original,
            "/*use_deep_seek_fp8=*/false, /*return_activation_output=*/true)") + contents[end:])
    stamp.write_text(identity)
    environment = dict(
        os.environ,
        PYTHONPATH=str(unpacked),
        FLASHINFER_WORKSPACE_BASE=str(args.work / "cache"),
        FLASHINFER_CUBIN_DIR=str(args.work / "cubin-build-inputs"),
        FLASHINFER_CUDA_ARCH_LIST=f"10.{args.arch % 10}",
        CUDA_VISIBLE_DEVICES="",
        CUDA_HOME=args.cuda_home,
        MAX_JOBS=os.environ.get("MAX_JOBS", "1"),
    )
    code = """
from pathlib import Path
import shutil
import sys
import flashinfer
import tvm_ffi
from flashinfer.jit.fused_moe import gen_trtllm_gen_fused_moe_sm100_module
assert flashinfer.__version__ == '0.7.6'
spec = gen_trtllm_gen_fused_moe_sm100_module()
tvm_lib = Path(tvm_ffi.__file__).resolve().parent / "lib"
spec.extra_ldflags = (spec.extra_ldflags or []) + [f"-L{tvm_lib}", "-ltvm_ffi", "-Wl,-rpath,'$$ORIGIN'"]
spec.build()
libraries = spec.get_library_paths()
assert len(libraries) == 1
shutil.copy2(libraries[0], Path(sys.argv[1]))
"""
    native = output / "libflashinfer_trtllm_moe.so"
    subprocess.run([sys.executable, "-B", "-c", code, str(native)], env=environment, check=True)
    shutil.copy2(tvm / "lib/libtvm_ffi.so", output)
    subprocess.run([
        "g++", "-std=c++17", "-shared", "-fPIC", "-O2", f"-DTAU_MOE_ARCH={args.arch}",
        f"-DTAU_MOE_GRAPH_MODES={args.graph_mode_mask}",
        f"-I{tvm / 'include'}", str(args.source / "crates/cuda-kernels/src/flashinfer/moe_bridge.cc"),
        f"-L{tvm / 'lib'}", "-Wl,-rpath,$ORIGIN", "-ltvm_ffi", "-ldl", "-lcrypto",
        "-o", str(output / "libtau_flashinfer_moe.so"),
    ], check=True)
    licenses = output / "licenses"
    licenses.mkdir(exist_ok=True)
    for dist in ("flashinfer_python-0.7.6.dist-info",):
        shutil.copytree(unpacked / dist / "licenses", licenses / "flashinfer", dirs_exist_ok=True)
    tvm_metadata = importlib.metadata.distribution("apache-tvm-ffi")
    for location in tvm_metadata.files or ():
        if location.name.upper().startswith(("LICENSE", "NOTICE")):
            target = licenses / "tvm-ffi" / location.name
            target.parent.mkdir(exist_ok=True)
            shutil.copy2(tvm_metadata.locate_file(location), target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", type=int, choices=(100, 103), required=True)
    parser.add_argument("--work", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--source", type=lambda value: Path(value).resolve())
    parser.add_argument("--cuda-home", default="/usr/local/cuda")
    parser.add_argument("--graph-mode-mask", type=int, choices=(2, 4, 6, 7), default=7,
                        help="Select supported experimental modes (none=1, layer=2, full=4)")
    parser.add_argument("--cubins-only", action="store_true")
    parser.add_argument("--observe-stages", action="store_true",
                        help="Build a separate diagnostic image exposing the actual FC1/SwiGLU scratch")
    args = parser.parse_args()
    if not args.cubins_only and args.source is None:
        parser.error("--source is required to build the bridge")
    if args.observe_stages and args.cubins_only:
        parser.error("--observe-stages requires building the diagnostic image")
    if args.observe_stages:
        args.work = args.work / "diagnostic"
    output = args.work / f"bundle-sm{args.arch}"
    output.mkdir(parents=True, exist_ok=True)
    stage_cubins(output)
    if not args.cubins_only:
        build(args, output)


if __name__ == "__main__":
    main()
