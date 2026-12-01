# FlashInfer BF16 attention subset

[UPSTREAM.toml](UPSTREAM.toml) pins FlashInfer 0.7.6 and the two exact
TRT-LLM P64 persistent paged context cubins.
[HEADERS.sha256](HEADERS.sha256) pins the build-time header dependency
closure. The recipe verifies the vendor catalog and both image identities,
then emits a bridge with one metadata row for its target device.

Supply the original headers and artifacts through their upstream packages.
FlashInfer public headers are covered by the wheel's licenses. The
TRT-LLM parameter header also carries NVIDIA's redistribution notice.
The build uses these headers in place and writes generated files into
`target/`. Published artifacts require the applicable source and binary
distribution terms. Tau owns the bridge and operand staging in
[attention_bridge.cu](../../../crates/cuda-kernels/src/flashinfer/attention_bridge.cu).

| Architecture | Default paged context for dense and MoE | Dense linear reference |
| --- | --- | --- |
| B300 / SM103a | TRT-LLM P64 persistent FMHA | TRT-LLM P64 persistent FMHA |
| B200 / SM100a | TRT-LLM P64 persistent FMHA | TRT-LLM P64 persistent FMHA |
| H200 / SM90a | FlashInfer paged FA2 | FlashInfer FA3 |
| RTX / SM120a and other BF16-capable CUDA targets | FlashInfer paged FA2 | FlashInfer FA2 |

For SM100 and SM103, supply the catalog directory from
`flashinfer-cubin==0.7.6` under `flashinfer_cubin/cubins/<catalog>`,
or stage only the exact cubin, `checksums.txt` and
`include/flashInferMetaInfo.h` from NVIDIA's catalog listed in the pin.
CUDA and the system compiler are build inputs. The paged bridge uses
OpenSSL for its cold cubin checksum check.

```sh
python3 -B crates/cuda-kernels/build/flashinfer/build_attention.py \
  --arch 103 --wheel-root /path/to/site-packages/flashinfer \
  --artifacts /path/to/pinned/trtllm-gen \
  --output target/flashinfer-attention-sm103
```

Use `--arch 100` for B200. For every other target, omit `--artifacts` and
set `--arch` to the selected GPU's compute capability as an integer.
Build on the matching deployment environment
or one with a compatible C and CUDA runtime. Install the generated library
and selected cubin beside one another under `flashinfer-attention-smARCH/`
in the [FlashInfer installation root](../README.md#install-the-bundles).
`TAU_FLASHINFER_ATTENTION_LIBRARY` can select an individual bridge by path.
Python is a build tool.

With `--fused-prefill-attention=true`, eligible BF16 models require the
matching bundle at model load. Dense supports 16 or 24 query heads and four
KV heads at D256. MoE supports 16 query heads and two KV heads at D256.
Both write new K/V directly to retained pages while preparing Q for the
context kernel. First decode copies the live prefix into the separate decode
allocation in the layout selected by the generation backend.
Rebuild older bundles for `tau_flashinfer_attention_paged` and
`tau_flashinfer_attention_paged_workspace`.

Use `--paged-dense-prefill-attention=false` to select the previous dense
linear-cache policy. The four-head shared-tile control remains available
with `--shared-prefill-tile=true` on the 16-query-head dense layout.
Use `--fused-prefill-attention=false` for the grouped reference on either
family.

## Generation

Full-attention decode in CUDA Qwen hybrid dense and MoE models uses FlashInfer
for BF16 model weights. The build supports head dimension 256 with up to four
KV heads and four, six, or eight query heads per KV head. FP8 model weights
require `--native-decode-attention` pending numerical qualification. The same
flag selects the native BF16 reference and enables its decode tile overrides.

| GPU | Generation backend | Decode storage |
| --- | --- | --- |
| B200 and B300 | TRT-LLM GEN, pinned SM100f P64 cubins | Page-major HND |
| RTX, Hopper and other supported BF16 targets | XQA | Identity pages over linear head-major buffers |

The RTX SM120 group-four specialization caps XQA at four splits per KV head
for the validated numerical budget. The other XQA specializations use the
device's SM count. Classification is resolved during model loading. A missing
or incompatible bundle or shape produces a startup error.

```sh
python3 -B crates/cuda-kernels/build/flashinfer/build_generation.py \
  --arch 120 --wheel-root /path/to/site-packages/flashinfer \
  --output target/flashinfer-generation-sm120
```

For B200 and B300 set `--arch 100` or `--arch 103` and supply the catalog
directory with `--artifacts`. Include the two generation cubins named in
[UPSTREAM.toml](UPSTREAM.toml). The builder checks their hashes against the pin
and stages the cubins next to the linked launchers. Install the output directory
under the same deployment root as the context bundle. An explicit
`TAU_FLASHINFER_GENERATION_LIBRARY` selects a single architecture and head-group
library by path. `--groups` limits a build to its model's required head groups.
