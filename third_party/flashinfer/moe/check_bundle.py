#!/usr/bin/env python3
"""Check the load boundary and offline cubin integrity without a CUDA launch."""

import argparse
import ctypes
from hashlib import file_digest
import json
from pathlib import Path
import tempfile


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=lambda value: Path(value).resolve())
    parser.add_argument("--arch", type=int, required=True)
    parser.add_argument("--graph-mode-mask", type=int, default=7)
    args = parser.parse_args()
    bridge, vendor, tvm, manifest = [args.bundle / item for item in (
        "libtau_flashinfer_moe.so", "libflashinfer_trtllm_moe.so", "libtvm_ffi.so", "bf16-cubins.sha256",
    )]
    lib = ctypes.CDLL(str(bridge))
    lib.tau_flashinfer_moe_init.argtypes = [ctypes.c_char_p]
    lib.tau_flashinfer_moe_error.restype = ctypes.c_char_p
    assert (lib.tau_flashinfer_moe_abi(), lib.tau_flashinfer_moe_arch(),
            lib.tau_flashinfer_moe_graph_modes()) == (1, args.arch, args.graph_mode_mask)
    entries = [row.split() for row in manifest.read_text().splitlines()]
    assert len(entries) == 252
    with tempfile.TemporaryDirectory(dir=args.bundle.parent, prefix="invalid-bundle-") as directory:
        bogus = Path(directory)
        (bogus / vendor.name).symlink_to(vendor)
        (bogus / tvm.name).symlink_to(tvm)
        (bogus / manifest.name).symlink_to(manifest)
        assert lib.tau_flashinfer_moe_init(str(bogus).encode()) != 0
        missing = lib.tau_flashinfer_moe_error().decode()
        first = entries[0][1]
        assert "missing FlashInfer MoE bundle artifact" in missing and first in missing
        corrupted = bogus / "cubins" / first
        corrupted.parent.mkdir(parents=True)
        corrupted.write_bytes(b"bad cubin")
        assert lib.tau_flashinfer_moe_init(str(bogus).encode()) != 0
        corrupt = lib.tau_flashinfer_moe_error().decode()
        assert "SHA256 mismatch" in corrupt and first in corrupt
    status = lib.tau_flashinfer_moe_init(str(args.bundle).encode())
    assert status == 0, lib.tau_flashinfer_moe_error().decode()
    print(json.dumps(dict(arch=args.arch, abi=1, graph_mode_mask=args.graph_mode_mask,
                          cubins=len(entries), missing_rejected=True, corrupt_rejected=True,
                          host_init=True, sha256={p.name: sha(p) for p in (bridge, vendor, tvm, manifest)}),
                     indent=2))


if __name__ == "__main__":
    main()
