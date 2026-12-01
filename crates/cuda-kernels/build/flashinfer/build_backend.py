#!/usr/bin/env python3
"""Build the optional Tau GDN backend from its pinned deployment sources."""

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib

sys.dont_write_bytecode = True

BUILD = Path(__file__).resolve().parent
ROOT = BUILD.parents[3] / "third_party/flashinfer"
BRIDGE = BUILD.parents[1] / "src/flashinfer"


def verify_sources(distribution):
    """Check the installed wheel's pinned GDN inputs before compiling its image."""
    for row in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, relative = row.split(maxsplit=1)
        path = ROOT / relative if relative == "LICENSE" else distribution.locate_file(relative)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"FlashInfer source hash mismatch for {path}")


def copy_notices(target):
    """Retain the notices for the runtime libraries alongside their build artifacts."""
    for name in ("apache-tvm-ffi", "nvidia-cutlass-dsl-libs-cu13"):
        distribution = metadata.distribution(name)
        for entry in distribution.files or ():
            path = Path(entry)
            if path.parts[0].endswith(".dist-info") and "licenses" in path.parts:
                output = target / "licenses" / name / Path(*path.parts[2:])
                output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(distribution.locate_file(path), output)


def build_launchers(target, arch, report):
    """Link Tau's ABI launchers to the images written by the exporter."""
    tvm = Path(metadata.distribution("apache-tvm-ffi").locate_file("tvm_ffi"))
    subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
                    "-I", str(tvm / "include"), "-I", str(tvm / "3rdparty/dlpack/include"),
                    str(BUILD / "abi_check.c")], check=True)
    launchers = {"libtau_flashinfer_gdn.so": []}
    if arch in ("90", "100", "103"):
        launchers["libtau_flashinfer_gdn_48.so"] = ["--cfg", "flashinfer_wide"]
    if arch == "90" and report.get("verification") == "compile-only":
        launchers["libtau_flashinfer_gdn_48.so"] += ["--cfg", "flashinfer_sm90_wide_image"]
    env = dict(os.environ)
    if arch in ("100", "103"):
        assert report["passed"] and report["arch"] == int(arch)
        env["TAU_FLASHINFER_BUILD_SMS"] = str(report["sm_count"])
    for library, extra in launchers.items():
        output = target / library
        subprocess.run(["rustc", "--edition=2024", "--crate-name", "tau_flashinfer_gdn",
                        "--crate-type", "cdylib", "-C", "opt-level=3", "-C", "panic=abort",
                        "--cfg", f'flashinfer_sm="{arch}"', *extra,
                        "-D", "warnings", "-C", "link-arg=-Wl,-rpath,$ORIGIN", "-L", f"native={target}",
                        str(BRIDGE / "gdn_bridge.rs"), "-o", str(output)], check=True, env=env)
        print(output, flush=True)


def static_launcher_checks(target, arch):
    import ctypes

    checks = {}
    for library in sorted(target.glob("libtau_flashinfer_gdn*.so")):
        bridge = ctypes.CDLL(str(library))
        heads = 48 if library.name.endswith("_48.so") else 32
        assert bridge.tau_flashinfer_gdn_abi_version() == 3
        assert getattr(bridge, "tau_flashinfer_gdn_launch_prefill") is not None
        assert bridge.tau_flashinfer_gdn_max_tokens() == 2048
        assert bridge.tau_flashinfer_gdn_arch() == int(arch)
        assert bridge.tau_flashinfer_gdn_value_heads() == heads
        checks[library.name] = hashlib.sha256(library.read_bytes()).hexdigest()
    assert len(checks) == (1 if arch == "120" else 2)
    return checks


def main():
    if not __debug__:
        raise RuntimeError("FlashInfer build verification requires Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arch", choices=("90", "100", "103", "120"), default="120")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compile-only", action="store_true")
    mode.add_argument("--verify-compiled", action="store_true")
    parser.add_argument("--sm-count", type=int)
    args = parser.parse_args()
    if (args.compile_only or args.verify_compiled) and args.arch == "120":
        parser.error("use the on-device SM120 workflow")
    blackwell = args.arch in ("100", "103")
    if args.compile_only and blackwell and not 48 <= (args.sm_count or 0) <= 256:
        parser.error("compile-only Blackwell builds require --sm-count in 48..=256")
    if args.sm_count is not None and not (args.compile_only and blackwell):
        parser.error("--sm-count is only used for compile-only Blackwell builds")
    target = args.output.resolve()
    spec = tomllib.loads((ROOT / "UPSTREAM.toml").read_text())
    distribution = metadata.distribution(spec["python_distribution"])
    expected = {spec["python_distribution"]: spec["version"]}
    expected.update({name: version for name, version in spec["build"].items() if name != "cutlass_compiler_backend"})
    for name, version in expected.items():
        if metadata.version(name) != version:
            raise ValueError(f"Expected {name}=={version}, found {metadata.version(name)}")
    verify_sources(distribution)
    package = Path(distribution.locate_file("flashinfer")).resolve(strict=True)
    if not args.verify_compiled:
        target.mkdir(parents=True, exist_ok=False)
    elif (target / "complete.json").exists() or (target / "launchers-verified.json").exists():
        parser.error("use a fresh copy of the compile-only bundle for device verification")
    with tempfile.TemporaryDirectory(prefix="tau-flashinfer-") as directory:
        stage = Path(directory)
        env = dict(os.environ, PYTHONPATH=str(package.parent),
                   CUTE_DSL_COMPILER_BACKEND=spec["build"]["cutlass_compiler_backend"],
                   CUTE_DSL_KEEP="cubin", FLASHINFER_WORKSPACE_BASE=str(target / "workspace"))
        if blackwell or args.compile_only:
            env["CUTE_DSL_ARCH"] = f"sm_{args.arch}a"
        command = [sys.executable, "-B", str(BUILD / "export_gdn.py"),
                   "--output", str(target), "--arch", args.arch,
                   "--frozen-package", str(package)]
        if args.compile_only:
            compile_args = ["--sm-count", str(args.sm_count)] if blackwell else []
            subprocess.run([*command, "--compile-only", *compile_args], check=True, env=env, cwd=stage)
            report = json.loads((target / "image-compiled.json").read_text())
            build_launchers(target, args.arch, report)
        elif args.verify_compiled:
            report = json.loads((target / "bundle-compiled.json").read_text())
            assert report["verification"] == "compile-only" and report["arch"] == int(args.arch)
            if report["upstream_version"] != spec["version"]:
                raise ValueError(f"Rebuild the GDN bundle from FlashInfer {spec['version']}")
            for name, digest in (report["artifacts_sha256"] | report["launcher_sha256"]).items():
                assert hashlib.sha256((target / name).read_bytes()).hexdigest() == digest, name
            subprocess.run([*command, "--verify-compiled"], check=True, env=env, cwd=stage)
            report["verification"] = "on-device"
            report["exact_eager_and_graph_vs_upstream"] = True
        else:
            subprocess.run(command, check=True, env=env, cwd=stage)
            image_receipt = target / "image-verified.json"
            (target / "complete.json").replace(image_receipt)
            report = json.loads(image_receipt.read_text())
            build_launchers(target, args.arch, report)
            subprocess.run([*command, "--verify-launchers"], check=True, env=env, cwd=stage)

    shutil.copyfile(ROOT / "LICENSE", target / "FLASHINFER-LICENSE")
    copy_notices(target)
    report["launcher_sha256"] = static_launcher_checks(target, args.arch)
    if not args.compile_only:
        report["launcher_verification_sha256"] = hashlib.sha256(
            (target / "launchers-verified.json").read_bytes()
        ).hexdigest()
    receipt = target / ("bundle-compiled.json" if args.compile_only else "complete.json")
    partial = receipt.with_suffix(".partial")
    partial.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    partial.replace(receipt)


if __name__ == "__main__":
    main()
