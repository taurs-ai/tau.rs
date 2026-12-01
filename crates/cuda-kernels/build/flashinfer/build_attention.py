#!/usr/bin/env python3
"""Build a standalone Tau BF16 context bundle from exact FlashInfer inputs."""

from argparse import ArgumentParser
import ast
from hashlib import file_digest
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tomllib

BUILD = Path(__file__).resolve().parent
PINS = BUILD.parents[3] / "third_party/flashinfer/attention"
SOURCE = BUILD.parents[1] / "src/flashinfer/attention_bridge.cu"
PAGED_FA2 = SOURCE.with_name("attention_paged_fa2.cu")


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def verify_wheel(root, pins):
    metadata = ast.parse((root / "_build_meta.py").read_text())
    fields = {
        node.targets[0].id: node.value.value
        for node in metadata.body if isinstance(node, ast.Assign)
        and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
    }
    if (fields.get("__version__"), fields.get("__git_commit__")) != (
            pins["version"], pins["revision"]):
        raise ValueError("Install the pinned FlashInfer wheel before building")


def pinned_images(artifacts, build, catalog, images, arch):
    if artifacts is None:
        raise ValueError(f"Supply the pinned TRT-LLM FMHA catalog for SM{arch}")
    checksums = artifacts / "checksums.txt"
    verify(checksums, catalog["catalog_sha256"])
    metadata = artifacts / "include/flashInferMetaInfo.h"
    verify(metadata, catalog["metadata_sha256"])
    declaration = "static const TllmGenFmhaKernelMetaInfo sTllmGenFmhaKernelMetaInfos[] = {"
    before, rows = metadata.read_text().split(declaration, 1)
    cubins, selected = [], []
    for image in images:
        cubin = artifacts / (image["symbol"] + ".cubin")
        verify(cubin, image["sha256"])
        row, *rest = (line for line in rows.splitlines() if f'"{image["symbol"]}"' in line)
        if rest or image["sha256"] not in row or not row.strip().startswith("{"):
            raise ValueError("The pinned FMHA image metadata has an unexpected shape")
        cubins.append(cubin)
        selected.append(row)
    end = rows.split("\n};", 1)[1]
    (build / metadata.name).write_text(
        before + declaration + "\n" + "\n".join(selected) + "\n};" + end)
    return cubins


def dependencies(command, data, pins, source, target):
    subprocess.run([*command, "-M", "-MF", str(target), str(source)], check=True)
    included = shlex.split(target.read_text().split(":", 1)[1].replace("\\\n", " "))
    manifest = {name: checksum for checksum, name in
                (line.split(maxsplit=1) for line in (PINS / pins["header_manifest"]).read_text().splitlines())}
    selected = {}
    for name in included:
        path = Path(name).resolve()
        if path.is_relative_to(data):
            key = path.relative_to(data).as_posix()
            if key not in manifest:
                raise ValueError(f"Unpinned FlashInfer build dependency {key}")
            verify(path, manifest[key])
            selected[key] = manifest[key]
    if not selected:
        raise ValueError("No FlashInfer headers verified")
    return selected


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, type=int,
                        help="BF16-capable CUDA compute capability, such as 90 or 120")
    parser.add_argument("--wheel-root", required=True, type=Path,
                        help="Installed FlashInfer package directory containing data/")
    parser.add_argument("--artifacts", type=Path,
                        help="Verified TRT-LLM catalog directory (SM100/SM103)")
    parser.add_argument("--cuda-root", type=Path, default=Path("/usr/local/cuda"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.arch < 80:
        parser.error("BF16 FlashInfer attention requires compute capability 8.0 or newer")

    pins = tomllib.loads((PINS / "UPSTREAM.toml").read_text())
    wheel = args.wheel_root.resolve(strict=True)
    verify_wheel(wheel, pins)
    data = (wheel / "data").resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True)
    workspace = output / ".build"
    workspace.mkdir()
    cubin = None
    if args.arch in (100, 103):
        cubin, = pinned_images(args.artifacts, workspace, pins["trtllm"],
                               [pins["images"][str(args.arch)]], args.arch)
    sources = (SOURCE,) if cubin is not None else (SOURCE, PAGED_FA2)
    cuda = args.cuda_root.resolve(strict=True)
    nvcc = str(cuda / "bin/nvcc")
    includes = (workspace, data / "include", data / "cutlass/include",
                data / "cutlass/tools/util/include")
    arch_suffix = "a" if args.arch in (90, 100, 103, 120) else ""
    command = [nvcc, "-std=c++17", "-O3", "--expt-relaxed-constexpr", "--expt-extended-lambda",
               f"-arch=sm_{args.arch}{arch_suffix}", f"-DTAU_FMHA_ARCH={args.arch}", "-Xcompiler=-fPIC",
               *(f"-I{path}" for path in includes)]
    headers = {}
    for source in sources:
        headers.update(dependencies(command, data, pins, source, workspace / f"{source.stem}.d"))
    image = output / "libtau_flashinfer_attention.so"
    stub = cuda / "lib64/stubs"
    link = [*command, "-shared", *map(str, sources),
            "-L" + str(stub), "-lcuda", "-o", str(image)]
    if cubin:
        link.append("-lcrypto")
    (workspace / "build.command").write_text(shlex.join(link) + "\n")
    subprocess.run(link, check=True)
    artifacts = {image.name: digest(image)}
    if cubin:
        shutil.copyfile(cubin, output / cubin.name)
        artifacts[cubin.name] = digest(output / cubin.name)
    shutil.copyfile(wheel.parent / "flashinfer_python-0.7.6.dist-info/licenses/LICENSE",
                    output / "FLASHINFER-LICENSE")
    receipt = dict(passed=True, verification="compile-only", arch=args.arch,
                   upstream_revision=pins["revision"], source_sha256=digest(SOURCE),
                   sources_sha256={source.name: digest(source) for source in sources},
                   artifacts_sha256=artifacts, headers_sha256=headers)
    partial = output / "bundle.json.part"
    partial.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    partial.replace(output / "bundle.json")


if __name__ == "__main__":
    main()
