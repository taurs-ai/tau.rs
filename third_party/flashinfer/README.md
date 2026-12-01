# Precompiled FlashInfer deployment

Tau builds its custom CUDA kernels from the checkout and loads the approved
FlashInfer backends as separate native libraries. Prepare those libraries
before deployment using the pinned FlashInfer 0.7.6 packages and CUDA toolchain.
This directory records the inputs, hashes and license. The serving process
uses the compiled bundles and their runtime libraries.

## Install the bundles

Put the compiled directories for the target GPU under a single installation
root. Replace `ARCH` with `90` for H200, `100` for B200, `103` for B300, or
`120` for RTX. Keep each library with the dependent images, libraries and
notices produced by its build recipe.

| Backend | Path relative to the installation root |
| --- | --- |
| GDN | `flashinfer-smARCH/libtau_flashinfer_gdn.so` |
| GDN, 48 value heads | `flashinfer-smARCH/libtau_flashinfer_gdn_48.so` |
| Prefill attention | `flashinfer-attention-smARCH/libtau_flashinfer_attention.so` |
| Decode attention | `flashinfer-generation-smARCH/libtau_flashinfer_generation_gGROUP.so` |
| MoE | `flashinfer-moe-smARCH/libtau_flashinfer_moe.so` |

```sh
TAU_FLASHINFER_BUNDLE_DIR=/absolute/path/to/flashinfer \
  ./target/release/tau-server --model /path/to/model --device gpu --dtype bf16
```

Tau uses the executable's directory when `TAU_FLASHINFER_BUNDLE_DIR` is
unset. Per-library overrides take precedence for qualification builds. An
explicitly configured root must contain each backend selected by the model.
The 48-value-head GDN bundle is available on H200, B200 and B300.

## Build and verify

Supply an isolated Python environment with the CUDA-enabled build packages
pinned in [UPSTREAM.toml](UPSTREAM.toml). The GDN builder verifies the installed
wheel's files against the package-relative paths in [SHA256SUMS](SHA256SUMS).
Run the builder on the matching device for an on-device qualification.

```bash
/path/to/build-venv/bin/python crates/cuda-kernels/build/flashinfer/build_backend.py \
  --arch 120 --output target/flashinfer-sm120
```

The recipe checks the exported image and Tau's ABI 3 launcher against
upstream FlashInfer through 2,048 tokens in eager and CUDA graph execution.
It writes `complete.json` after both checks finish. Each bundle includes
the compiled image, CuTe DSL runtime, TVM FFI libraries and notices.

Hopper and data-center Blackwell bundles also support offline compilation.
The Blackwell scheduler requires the selected GPU's SM count. This example
uses the 148-SM profile. Use the count from the actual node inventory when
it differs.

```bash
build=crates/cuda-kernels/build/flashinfer/build_backend.py
/path/to/build-venv/bin/python "$build" --arch 90 \
  --compile-only --output target/flashinfer-sm90
/path/to/build-venv/bin/python "$build" --arch 100 \
  --compile-only --sm-count 148 --output target/flashinfer-sm100
/path/to/build-venv/bin/python "$build" --arch 103 \
  --compile-only --sm-count 148 --output target/flashinfer-sm103
```

`bundle-compiled.json` records linked artifacts and their hashes. On the
matching GPU run the same recipe with `--verify-compiled --arch ARCH` and
`--output` pointing to a fresh copy of the bundle. This verifies both head
layouts and records `complete.json` after comparison with pinned upstream.
Generated artifacts live under ignored `target/` storage. Python and
PyTorch are build and qualification tools.

The [attention recipes](attention/README.md) pin the 0.7.6 context and generation
images and record the standalone build inputs. Stage the decode bundle alongside
the prefill bundle for CUDA hybrid dense and MoE models.

## Serve a BF16 GDN model

An explicit `TAU_FLASHINFER_LIBRARY` selects an absolute or
working-directory-relative launcher path. Keep its image and runtime
libraries in the same directory.

| Device | Value heads | Launcher |
| --- | ---: | --- |
| SM90, SM100, SM103, SM120 | 32 | `libtau_flashinfer_gdn.so` |
| SM90, SM100, SM103 | 48 | `libtau_flashinfer_gdn_48.so` |

The ABI 3 launcher takes the active sequence length, supports 2–2,048
tokens and uses FP32 recurrent state with 16 Q/K heads and width 128.
BF16 CUDA GDN defaults to this path and a 2,048-token outer limit.
An incompatible or missing library fails model loading. The variable-length
ABI supersedes `TAU_FLASHINFER_GDN_SHORT_TAIL`. Tau can also load previously
qualified variable-length ABI 2 bundles.

## BF16 MoE deployment

Optimized CUDA Qwen3.5/3.6 BF16 MoE prefill and single-token decode use
the pinned FlashInfer bundle for E256, top-8, H2048 and I512. During
decode, Tau supplies FP32 route weights and expert IDs, schedules the
shared expert alongside the routed branch, and joins the outputs.
CUTLASS decode uses one Tau kernel to build the expert maps, write FC1's
expanded BF16 input, and prepare grouped-GEMM metadata when the selected
tactics use TMA. The CUTLASS prefill launcher uses the provider's prefill
preparation.
The hidden `--native-moe-prefill` and `--native-moe-decode` flags
independently select the native references. Native MoE decode tuning
options require `--native-moe-decode`.

| GPU | Bundle | ABI |
| --- | --- | ---: |
| H200 / SM90 | FlashInfer CUTLASS BF16 with the measured H200 tactics and separate finalization | 3 |
| RTX / SM120 | FlashInfer CUTLASS BF16 | 2 |
| B200 / SM100 and B300 / SM103 | FlashInfer TRT-LLM BF16 with the pre-routed decode entry points | 1 |

For CUTLASS, supply the architecture-specific provider of
`flashinfer-jit-cache==0.7.6+cu130`, the pinned
`flashinfer-python==0.7.6` distribution, TVM-FFI 0.1.11,
CUDA 13 toolkit and driver stubs, and OpenSSL headers. The build also
uses Python 3.11+, GNU patch and binutils. Build with
`bash crates/cuda-kernels/build/flashinfer/build_cutlass_moe.sh ARCH SITE_PACKAGES OUTPUT_DIR`.
The recipe verifies the selected provider, runner sources, and TVM hashes.
It builds a separate BF16 runner image from the pinned sources with Tau's
preparation kernel and links the precompiled provider for FC1 and FC2.
Keep the two native images together with the bridge, runtime and notices.
The SM90 bridge selects the H200 policy once per device
and chooses a measured tactic pair from the live span at launch. For
single-token decode on H200, the pair is FC1 19 and FC2 83.

`TAU_FLASHINFER_MOE_LIBRARY` can select the bridge by explicit path for a
measured deployment. Startup rejects
absent or incompatible bundles. The SM90 ABI requires the H200 policy
and gives an actionable error for earlier incompatible images. Default
CUTLASS decode requires `tau_flashinfer_moe_cutlass_decode_launch`.
An older compatible prefill bundle remains usable with the explicit
`--native-moe-decode` selection.
For SM100 and SM103, build the bridge from the current source to provide
`tau_flashinfer_moe_decode_workspace` and `tau_flashinfer_moe_decode_launch`.
Default decode rejects older bridges without those entry points.
The H200 and RTX 5060 Ti CUTLASS measurements establish their post-load
workspace reserves. The KV pool and context-scaled attention workspaces
are charged separately.

The public source snapshot includes the pinned TRT-LLM recipe and cubin
manifest under `third_party/flashinfer/moe/`. Use the build environment
pinned in [UPSTREAM.toml](UPSTREAM.toml) to build and verify the ABI 1 bundle.

```sh
arch=103 # Use 100 for B200.
work="$PWD/target/flashinfer-trtllm-build"
python3 -B third_party/flashinfer/moe/prepare_bundle.py \
  --arch "$arch" --work "$work" --source "$PWD"
python3 -B third_party/flashinfer/moe/check_bundle.py \
  --arch "$arch" "$work/bundle-sm$arch"
```

Install `bundle-smARCH` as `flashinfer-moe-smARCH` in the bundle root.
