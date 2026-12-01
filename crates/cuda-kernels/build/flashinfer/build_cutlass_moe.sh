#!/usr/bin/env bash
# Build the BF16 MoE bridge and preparation overlay from pinned inputs.
set -euo pipefail

arch=${1:?CUDA architecture 90 or 120}
site=$(realpath "${2:?site-packages with pinned FlashInfer sources, provider and TVM-FFI}")
bundle=$(realpath -m "${3:?fresh output bundle directory}")
build=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
sources=$(cd "$build/../../src/flashinfer" && pwd)
cuda=${CUDA_HOME:-/usr/local/cuda}
tvm="$site/tvm_ffi"

case "$arch" in
    90) provider=sm90a; abi=3; vendor_sha=72f3590cc313839838980a24f16c4a329c2f2938ad72ea822dbd3f2df164b77e ;;
    120) provider=sm120f; abi=2; vendor_sha=a0a40e01d53e99db70bd912e08b62baf58c7f0445cbe5d689425fce13e3c961c ;;
    *) echo "The CUTLASS BF16 MoE bridge requires SM90 or SM120" >&2; exit 2 ;;
esac

vendor="$site/flashinfer_jit_cache/providers/$provider/jit_cache/fused_moe_$arch/fused_moe_$arch.so"
printf '%s  %s\n' "$vendor_sha" "$vendor" | sha256sum -c -
printf '%s  %s\n' 8cb7bdda84545ad7eb5294198bb02fe16930e47e4c3c6de67ab87cad19f6bb7e \
    "$tvm/lib/libtvm_ffi.so" | sha256sum -c -
if [[ -e "$bundle" ]]; then
    echo "Choose a fresh CUTLASS bundle directory: $bundle" >&2
    exit 2
fi
stage=$(mktemp -d "${bundle}.partial.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
cp "$vendor" "$stage/libflashinfer_cutlass_moe_vendor.so"
cp "$tvm/lib/libtvm_ffi.so" "$stage/"
python3 "$build/build_cutlass_decode.py" "$arch" "$site" "$cuda" "$stage"
image_sha=$(sha256sum "$stage/libflashinfer_cutlass_moe.so" | cut -d ' ' -f 1)
bridge=(g++ -std=c++17 -O2 -Werror -fPIC -shared -DTAU_MOE_ARCH="$arch"
    "-DTAU_MOE_IMAGE_HASH=\"$image_sha\"" "-DTAU_MOE_VENDOR_HASH=\"$vendor_sha\""
    -I"$tvm/include" -I"$cuda/include" "$sources/moe_cutlass_bridge.cc"
    -L"$tvm/lib" -L"$cuda/lib64/stubs" -Wl,-rpath,'$ORIGIN'
    -ltvm_ffi -lcuda -ldl -lcrypto -o "$stage/libtau_flashinfer_moe.so")
printf '%q ' "${bridge[@]}" > "$stage/bridge-build.command"
printf '\n' >> "$stage/bridge-build.command"
"${bridge[@]}"
mkdir -p "$stage/licenses/flashinfer" "$stage/licenses/tvm-ffi"
cp -a "$site/flashinfer_python-0.7.6.dist-info/licenses/." "$stage/licenses/flashinfer/"
cp -a "$site/apache_tvm_ffi-0.1.11.dist-info/licenses/." "$stage/licenses/tvm-ffi/"
(cd "$stage" && sha256sum ./*.so > SHA256SUMS)
python3 - "$stage" "$sources" "$arch" "$abi" <<'PY'
from hashlib import file_digest
import json
from pathlib import Path
import sys

stage, sources, arch, abi = sys.argv[1:]
stage = Path(stage)

def digest(path):
    with path.open('rb') as source:
        return file_digest(source, 'sha256').hexdigest()

artifacts = {path.name: digest(path) for path in sorted(stage.glob('*.so'))}
inputs = ('moe_cutlass_bridge.cc', 'tau_cutlass_decode_prepare.cuh')
receipt = dict(passed=True, arch=int(arch), abi=int(abi), upstream_version='0.7.6',
               decode_preparation='fused', artifacts_sha256=artifacts,
               sources_sha256={name: digest(Path(sources) / name) for name in inputs})
(stage / 'bundle.json').write_text(json.dumps(receipt, indent=2) + '\n')
PY
chmod 755 "$stage"
mv -T -- "$stage" "$bundle"
