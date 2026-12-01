# Changelog

Release notes are listed newest first. Changes under Unreleased have not yet
been published in a tagged release.

## Unreleased

## v0.1.1 — Pending release

### Changed

- Optimized BF16 dense and MoE prefill with variable-length FlashInfer Gated
  DeltaNet, paged full attention, and direct K/V cache writes.
- Added FlashInfer full-attention decode and routed MoE prefill and decode for
  supported CUDA configurations. Tuned Hopper CUTLASS tactics and fused expert
  preparation for decode.
- Vectorized dense prefill SwiGLU, reduced Gated DeltaNet normalization overhead,
  and scheduled independent decode projections and expert branches on two CUDA
  streams.
- Improved numerical consistency by retaining FP32 through selected reductions
  and activations before storing BF16.
- Renamed `--chat-template` to `--chat-template-file`.

### Removed

- Qwen2 checkpoint loading and serving, including the `Qwen2SafetensorsEngine`
  API and its legacy module aliases.

## v0.1.0

### Added

- `tau-server` HTTP server with OpenAI-compatible chat completion endpoints.
- Rust inference runtime with CPU and CUDA execution for supported local models.
- Dense Qwen3.5 / Qwen3.8 and Qwen3.5 / Qwen3.6 MoE text-model serving.
- Configurable MoE prefill and decode CUDA projection settings.
- Server and runtime tests, including their required JSON and numerical fixtures.
