#!/usr/bin/env python3
"""Build FlashInfer's BF16 full-attention decoder for the selected CUDA GPU."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tomllib

from build_attention import BUILD, PINS, dependencies, digest, pinned_images, verify_wheel


def build_group(group, arch, wheel, data, cuda, workspace, output, pins, cubin):
    root = BUILD.parents[1] / "src/flashinfer"
    includes = (workspace, data / "include", data / "cutlass/include")
    architecture_suffix = "a" if arch >= 90 else ""
    command = [
        str(cuda / "bin/nvcc"), "-std=c++17", "-O3", "-shared", "-Xcompiler=-fPIC",
        "--expt-relaxed-constexpr", "--expt-extended-lambda",
        f"-arch=sm_{arch}{architecture_suffix}", f"-DTAU_GENERATION_ARCH={arch}",
        f"-DHEAD_GRP_SIZE={group}", *(f"-I{path}" for path in includes),
    ]
    if cubin:
        source = (root / "generation_trtllm.cu",)
    else:
        xqa = data / "csrc/xqa"
        source = (xqa / "mha.cu", root / "generation_xqa.cu")
        command.extend([
            "--use_fast_math", f"-I{xqa}", "-DNDEBUG=1", "-DBEAM_WIDTH=1",
            "-DUSE_INPUT_KV=0", "-DUSE_CUSTOM_BARRIER=1", "-DTOKENS_PER_PAGE=64",
            "-DHEAD_ELEMS=256", "-DINPUT_FP16=0", "-DDTYPE=__nv_bfloat16",
            "-DCACHE_ELEM_ENUM=0", "-DSLIDING_WINDOW=0", "-DLOW_PREC_OUTPUT=0",
            "-DSPEC_DEC=0", "-DMLA_WRAPPER=0", "-DUSE_SM90_MHA=0",
        ])
    headers = {}
    for path in source:
        headers.update(dependencies(command, data, pins, path,
                                    workspace / f"{path.stem}-g{group}.d"))
    image = output / f"libtau_flashinfer_generation_g{group}.so"
    linker = ["-L" + str(cuda / "lib64/stubs"), "-lcuda", "-Xlinker=-z", "-Xlinker=defs"]
    if cubin:
        linker.append("-lcrypto")
    link = [*command, *map(str, source), *linker, "-o", str(image)]
    (workspace / f"build-g{group}.command").write_text(shlex.join(link) + "\n")
    subprocess.run(link, check=True)
    return {
        "artifacts_sha256": {image.name: digest(image)},
        "sources_sha256": {path.name: digest(path) for path in source},
        "headers_sha256": headers,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, type=int)
    parser.add_argument("--wheel-root", required=True, type=Path)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--cuda-root", type=Path, default=Path("/usr/local/cuda"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--groups", nargs="+", type=int, choices=(4, 6, 8), default=[4, 6, 8])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.arch < 80 or args.workers < 1 or len(set(args.groups)) != len(args.groups):
        parser.error("Specify a BF16-capable architecture, positive workers and distinct groups")

    pins = tomllib.loads((PINS / "UPSTREAM.toml").read_text())
    wheel = args.wheel_root.resolve(strict=True)
    verify_wheel(wheel, pins)
    data = (wheel / "data").resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True)
    workspace = output / ".build"
    workspace.mkdir()
    cubins = []
    if args.arch in (100, 103):
        cubins = pinned_images(args.artifacts, workspace, pins["trtllm"],
                               list(pins["generation"].values()), args.arch)
    cuda = args.cuda_root.resolve(strict=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            group: pool.submit(build_group, group, args.arch, wheel, data, cuda,
                               workspace, output, pins, cubins)
            for group in args.groups
        }
        results = {group: job.result() for group, job in jobs.items()}
    artifacts = {key: value for result in results.values()
                 for key, value in result["artifacts_sha256"].items()}
    for cubin in cubins:
        shutil.copyfile(cubin, output / cubin.name)
        artifacts[cubin.name] = digest(output / cubin.name)
    shutil.copyfile(wheel.parent / "flashinfer_python-0.7.6.dist-info/licenses/LICENSE",
                    output / "FLASHINFER-LICENSE")
    receipt = dict(passed=True, verification="compile-only", arch=args.arch,
                   upstream_revision=pins["revision"], groups=results,
                   artifacts_sha256=artifacts)
    partial = output / "bundle.json.part"
    partial.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    partial.replace(output / "bundle.json")


if __name__ == "__main__":
    main()
