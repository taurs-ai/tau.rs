//! Foreign function interface (FFI) between Rust and the native CUDA launchers.
//!
//! These declarations bind to the CUDA host functions in `src/kernels/*.cu`.
//! The checked wrappers in this crate's kernel-family modules document the
//! complete buffer contracts and convert native statuses to Rust errors.
//!
//! Callers validate buffer shapes, dtypes and devices before passing raw pointers.
//! The model owns allocations and keeps them live until the stream has finished
//! using them. Host preparation functions run before graph capture.
//! Launchers return zero on successful submission. Nonzero statuses report
//! native errors unless the declaration documents a fallback code. Size queries
//! return element counts. A later stream sync can surface execution errors.

use core::ffi::{c_float, c_int, c_void};

unsafe extern "C" {
    /// Binds the retained BF16 value-cache map before prefill graph capture.
    pub(super) fn tau_prepare_prefill_pv_tma(
        value: *const c_void,
        live: c_int,
        capacity: c_int,
        map: *mut c_void,
    ) -> c_int;

    /// Uses the retained map and supplied probability rows on the same stream.
    pub(super) fn tau_launch_prefill_pv_tma(
        probability: *const c_void,
        value: *const c_void,
        output: *mut c_void,
        rows: c_int,
        live: c_int,
        capacity: c_int,
        map: *const c_void,
        stream: *mut c_void,
    ) -> c_int;

    /// Bind tensor maps for a complete-tile FP8 projection before graph capture.
    /// Pass the calibrated preset, the stable aligned E4M3 activation and weight
    /// addresses, and 256 writable host bytes for the maps. The current context
    /// must own both operands. A return of -1 requests the ordinary prefill path.
    pub(super) fn tau_prepare_fp8_tma(
        preset: c_int,
        input: *const c_void,
        weight: *const c_void,
        maps: *mut c_void,
    ) -> c_int;
    /// Queue the prepared FP8 GEMM on the stream that wrote the activation bytes.
    /// Use the same preset and host maps returned by preparation. Supply the two
    /// device scale buffers and a disjoint FP32 or BF16 output. The launch copies
    /// the maps into its arguments and applies the selected K128 scale order.
    pub(super) fn tau_launch_fp8_tma(
        preset: c_int,
        maps: *const c_void,
        input_scale: *const c_float,
        weight_scale: *const c_float,
        output: *mut c_void,
        bf16: c_int,
        combined: c_int,
        stream: *mut c_void,
    ) -> c_int;

    /// Return the FP32 scratch size for compensated GDN block prefill.
    /// Add these words to the readout and final-state storage before launching
    /// the recurrence. This host query requires no CUDA context.
    pub(super) fn tau_gdn_block_workspace_words() -> usize;
    /// Advance a full prompt chunk through the compensated GDN recurrence.
    /// Pass the packed head inputs, initial FP32 state, and either precomputed
    /// decay logs or the projected gate inputs. The aligned FP32 destination
    /// holds all readouts, the final state and the reserved scratch.
    pub(super) fn tau_launch_gdn_block(
        packed: *const f32,
        initial: *const f32,
        logs: *const f32,
        ba: *const c_void,
        bias: *const c_void,
        gain: *const f32,
        stride: c_int,
        bf16_bias: c_int,
        output: *mut f32,
        words: usize,
        stream: *mut c_void,
    ) -> c_int;
    /// Return the private scratch size for the fixed BF16 B64 prefill.
    pub(super) fn tau_bf16_gdn_block_workspace_bytes(
        tokens: c_int,
        heads: c_int,
    ) -> usize;
    /// Return the private scratch size for the selected FlashInfer GDN geometry.
    pub(super) fn tau_flashinfer_gdn_workspace_bytes(
        heads: c_int,
        tokens: c_int,
        arch: c_int,
        extra_tensor_maps: c_int,
    ) -> usize;
    pub(super) fn tau_launch_gdn_flashinfer_span(
        launch: crate::flashinfer::GdnSpanLaunch,
        input: *const c_void,
        history: *const c_void,
        weight: *const c_void,
        alpha: *const f32,
        beta: *const c_void,
        initial: *const f32,
        output: *mut f32,
        final_state: *mut f32,
        scratch: *mut c_void,
        token_stride: i64,
        round_normalized: i32,
        stream: *mut c_void,
        arch: c_int,
        heads: c_int,
        tokens: c_int,
        required_sms: c_int,
        extra_tensor_maps: c_int,
    ) -> i32;
    pub(super) fn tau_launch_bf16_gdn_block(
        packed: *const f32,
        log_decay: *const f32,
        initial: *const f32,
        output: *mut f32,
        scratch: *mut c_void,
        tokens: c_int,
        heads: c_int,
        stream: *mut c_void,
    ) -> c_int;
    /// Enqueue B64 carry using one caller-owned FP32 state buffer.
    pub(super) fn tau_launch_bf16_gdn_block_inplace(
        packed: *const f32,
        log_decay: *const f32,
        state: *mut f32,
        readout: *mut f32,
        scratch: *mut c_void,
        stream: *mut c_void,
    ) -> c_int;
    /// Encode the retained FP32 output-state map before GDN graph capture.
    /// The caller supplies the stable destination on the current context and
    /// storage for 128 host bytes. A return of -1 permits the ordinary path.
    pub(super) fn tau_prepare_gdn_direct_state_map(
        state: *mut f32,
        descriptor: *mut c_void,
    ) -> c_int;
    /// Enqueue a full GDN chunk from raw BF16 projections and convolution
    /// history. The producer writes grouped inputs into the combined bank.
    /// The recurrence retains readout there and publishes FP32 state via the
    /// prepared map into its separate destination.
    pub(super) fn tau_launch_gdn_direct(
        raw: *const c_void,
        history: *const c_void,
        weights: *const c_void,
        ba: *const c_void,
        bias: *const c_void,
        gain: *const f32,
        raw_stride: i64,
        ba_stride: i64,
        bf16_bias: c_int,
        initial: *const f32,
        state: *mut f32,
        state_map: *const c_void,
        output: *mut f32,
        output_words: usize,
        stream: *mut c_void,
    ) -> c_int;
    /// Write the final four pre-convolution rows to the independently
    /// retained history destination in channel-major order.
    pub(super) fn tau_launch_gdn_direct_history(
        raw: *const c_void,
        history: *mut c_void,
        raw_stride: i64,
        stream: *mut c_void,
    ) -> c_int;
    /// Configure the selected vector-prefill kernel's opt-in shared memory.
    /// Call with a resolved profile on the current CUDA context before warmup
    /// or graph capture.
    pub(super) fn tau_prepare_fp8_prefill(profile: c_int) -> c_int;
    /// Prepare recurrence inputs from BF16 prompt projections and convolution
    /// history. Pass packed Q/K/V, projected B/A gates, strides and gate weights.
    /// The kernel filters and normalizes the features, derives the decay and
    /// update gates, and writes one packed FP32 recurrence input per value head.
    pub(super) fn tau_launch_gdn_prefill_projected_gates(
        input: *const c_void,
        history: *const c_void,
        weight: *const c_void,
        ba: *const c_void,
        dt_bias: *const c_void,
        a_log: *const f32,
        output: *mut f32,
        tokens: c_int,
        key_heads: c_int,
        value_heads: c_int,
        token_stride: i64,
        gate_stride: i64,
        round_normalized: c_int,
        bias_bf16: c_int,
        stream: *mut c_void,
    ) -> c_int;
    /// Prepare FP8-model GDN inputs when decay and update gates already exist.
    /// Pass strided BF16 Q/K/V, the prior convolution window, filter weights,
    /// FP32 decay values and BF16 update gates. The kernel filters and normalizes
    /// the features and packs them with the supplied gates into FP32 recurrence input.
    pub(super) fn tau_launch_gdn_prefill_projected(
        input: *const c_void,
        history: *const c_void,
        weight: *const c_void,
        alpha: *const f32,
        beta: *const c_void,
        output: *mut f32,
        tokens: c_int,
        key_heads: c_int,
        value_heads: c_int,
        token_stride: i64,
        round_normalized: c_int,
        stream: *mut c_void,
    ) -> c_int;
    pub(super) fn tau_launch_gdn_prefill_legacy_projected(
        input: *const c_void,
        history: *const c_void,
        weight: *const c_void,
        alpha: *const f32,
        beta: *const c_void,
        output: *mut f32,
        tokens: c_int,
        key_heads: c_int,
        value_heads: c_int,
        token_stride: i64,
        round_normalized: c_int,
        aligned: i32,
        stream: *mut c_void,
    ) -> c_int;
    /// Queue a selected BF16-storage decode attention variant.
    /// Pass the live query, cached K/V, current-position metadata, resolved
    /// profile and retained score/probability buffers. The execution choice
    /// controls whether the stages are fused. The result is a BF16 context row.
    pub(super) fn tau_launch_attention_storage(
        query: *const c_void,
        key: *const c_void,
        value: *const c_void,
        output: *mut c_void,
        metadata: *const u32,
        storage: &crate::DecodeAttentionStorage,
        heads: i32,
        kv_heads: i32,
        dim: i32,
        capacity: i32,
        transposed: i32,
        staged: i32,
        profile: &crate::DecodeAttentionProfile,
        stream: *mut c_void,
    ) -> i32;
    /// Turn the attention Q/K matrix product into probabilities for prompt prefill.
    /// Pass packed BF16 scores, a head-shared causal mask and the BF16 scale bits.
    /// The kernel scales and masks the scores, computes softmax in FP32 and
    /// stores BF16 probabilities for the following multiply with V.
    pub(super) fn tau_launch_prefill_attention_probabilities(
        scores: *const c_void,
        mask: *const c_void,
        output: *mut c_void,
        rows: i32,
        heads: i32,
        columns: i32,
        scale: u16,
        stream: *mut c_void,
    ) -> i32;
    /// Runs causal D256 BF16 attention over the live cache prefix with packed
    /// token rows and separate head strides. The caller retains the buffers
    /// while the block-local score and probability tiles are consumed.
    pub(super) fn tau_launch_fused_prefill_attention_bf16(
        query: *const c_void,
        key: *const c_void,
        value: *const c_void,
        output: *mut c_void,
        scratch: *mut c_void,
        rows: i32,
        live: i32,
        heads: i32,
        query_stride: i32,
        key_stride: i32,
        value_stride: i32,
        workers: i32,
        shared_prefill_tile: i32,
        stream: *mut c_void,
    ) -> i32;
    /// Rotate normalized BF16 query or key features while preparing a prompt chunk.
    /// Pass the input strides, FP32 sine/cosine tables and the rotated width.
    /// The kernel copies the other features and writes packed head-major BF16 rows.
    pub(super) fn tau_launch_prefill_rotary(
        input: *const c_void,
        cosine: *const f32,
        sine: *const f32,
        output: *mut c_void,
        rows: i32,
        heads: i32,
        dim: i32,
        rotary: i32,
        head_stride: i32,
        token_stride: i32,
        stream: *mut c_void,
    ) -> i32;
    /// Rotate normalized rows using BF16 or FP32 tables and write the destination's
    /// physical Q or retained K layout, preserving the non-rotary suffix.
    pub(super) fn tau_launch_prefill_rotary_bf16_layout(
        input: *const c_void,
        cosine: *const c_void,
        sine: *const c_void,
        output: *mut c_void,
        rows: i32,
        heads: i32,
        dim: i32,
        rotary: i32,
        head_stride: i32,
        token_stride: i32,
        output_head_stride: i32,
        output_token_stride: i32,
        output_feature_stride: i32,
        fp32_coefficients: i32,
        stream: *mut c_void,
    ) -> i32;
    /// Copies the live prefill pages into the retained linear K/V slots on
    /// the decode stream before the first decode launch reads the cache.
    pub(super) fn tau_launch_paged_prefill_to_linear_kv(
        paged_key: *const c_void,
        paged_value: *const c_void,
        linear_key: *mut c_void,
        linear_value: *mut c_void,
        live: i32,
        capacity: i32,
        kv_heads: i32,
        stream: *mut c_void,
    ) -> i32;
    pub(super) fn tau_launch_append_prefill_value(
        input: *const c_void,
        output: *mut c_void,
        rows: i32,
        heads: i32,
        dim: i32,
        output_head_stride: i32,
        stream: *mut c_void,
    ) -> i32;
    /// Apply the attention output gate while packing rows for the output projection.
    /// Pass BF16 head-major context, packed BF16 query/gate activations and the
    /// model's gate precision. The result is token-major BF16.
    pub(super) fn tau_launch_prefill_attention_gate(
        context: *const c_void,
        packed: *const c_void,
        output: *mut c_void,
        rows: i32,
        heads: i32,
        dim: i32,
        fp32_gate: i32,
        token_major: i32,
        stream: *mut c_void,
    ) -> i32;
    /// Build the shared BF16 causal mask before a prepared prompt chunk runs.
    /// Pass device metadata with the chunk's starting position and the mask
    /// dimensions. Each row masks keys beyond that token's absolute position.
    pub(super) fn tau_launch_prefill_mask(
        output: *mut core::ffi::c_void,
        position: *const u32,
        rows: i32,
        columns: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    /// Compute one prepared decode attention output with BF16 intermediate storage.
    /// Pass the current query, cached K/V and token-position metadata. The kernel
    /// rounds scores and probabilities to BF16 at the model's storage boundaries
    /// and writes a BF16 context row for the gate and output projection.
    pub(super) fn tau_launch_attention_bf16_storage(
        query: *const c_void,
        key: *const c_void,
        value: *const c_void,
        output: *mut c_void,
        metadata: *const u32,
        heads: c_int,
        kv_heads: c_int,
        dim: c_int,
        capacity: c_int,
        transposed: c_int,
        stream: *mut c_void,
    ) -> c_int;
    /// Queue routed block-FP8 experts for either a prompt chunk or one decode token.
    /// Pass the validated host launch packet with encoded weights, scales and
    /// GPU workspace pointers. The launcher routes, quantizes, projects and
    /// writes the BF16 routed sum for combination with the shared branch.
    pub(crate) fn tau_launch_fp8_moe(
        packet: *const crate::fp8_moe::Fp8MoeLaunch,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    /// Multiply the selected experts' BF16 operands for a decode projection.
    /// Pass device pointer arrays for each expert assignment and a resolved
    /// kernel profile. Each batch writes its FP32 dot products to its own output
    /// pointer. Validation callers may also provide launch receipts.
    pub(super) fn tau_launch_moe_decode_gemm(
        inputs: *const c_void,
        weights: *const c_void,
        outputs: *mut c_void,
        batches: i32,
        columns: i32,
        inner: i32,
        config: &crate::MoeDecodeProfile,
        receipts: *mut i32,
        stream: *mut c_void,
    ) -> i32;

    /// Build a grouped expert work list after prefill routing.
    /// Supply the FP32 routes and scratch sized for the chosen tile height and
    /// capacity. The kernel writes counts, padded offsets, token assignments
    /// and the expert tile list consumed by both grouped projections.
    pub(super) fn tau_launch_moe_prefill_dispatch(
        routes: *const f32,
        meta: *mut i32,
        offsets: *mut i32,
        slots: *mut i32,
        tiles: *mut i32,
        tokens: i32,
        capacity: i32,
        tile_rows: i32,
        stream: *mut c_void,
    ) -> i32;
    /// Compute the routed contribution for a BF16 MoE prompt chunk.
    /// Pass hidden rows, router logits, expert weights, their resolved tile
    /// profiles and dispatch/projection scratch. The launch routes and groups
    /// assignments, then applies the two projections and accumulates each token's sum.
    pub(super) fn tau_launch_moe_prefill(
        input: *const c_void,
        logits: *const c_void,
        gate_up: *const c_void,
        down: *const c_void,
        routes: *mut f32,
        meta: *mut i32,
        offsets: *mut i32,
        slots: *mut i32,
        tiles: *mut i32,
        projected: *mut c_void,
        activated: *mut c_void,
        contributions: *mut f32,
        output: *mut c_void,
        tokens: i32,
        hidden: i32,
        intermediate: i32,
        capacity: i32,
        gate_up_config: *const crate::MoePrefillTile,
        down_config: *const crate::MoePrefillTile,
        receipts: *mut i32,
        stream: *mut c_void,
    ) -> i32;

    /// Combine routed and shared BF16 expert outputs after both branches run.
    /// Pass the activation rows and shared gate weights. The kernel computes
    /// the scalar gate in FP32, weights the shared branch and writes the BF16 sum.
    pub(super) fn tau_launch_moe_shared_combine(
        input: *const c_void,
        weight: *const c_void,
        shared: *const c_void,
        routed: *const c_void,
        output: *mut c_void,
        rows: c_int,
        width: c_int,
        stream: *mut c_void,
    ) -> c_int;
    /// Select and normalize expert routes before prefill dispatch or decode.
    /// Pass BF16 rows of 256 router logits and reserve sixteen FP32 output words
    /// per row for eight encoded expert IDs and their eight normalized weights.
    pub(super) fn tau_launch_moe_routing_split(
        logits: *const core::ffi::c_void,
        expert_ids: *mut i32,
        weights: *mut f32,
        rows: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;

    pub(super) fn tau_launch_moe_routing_fp32(
        logits: *const c_void,
        output: *mut c_float,
        rows: c_int,
        stream: *mut c_void,
    ) -> c_int;
    /// Encode BF16 activation rows for a block-scaled FP8 projection.
    /// Provide E4M3 output storage and FP32 scale storage. The kernel writes one
    /// dynamic scale per row and 128 input channels.
    pub(super) fn tau_launch_fp8_quantize(
        input: *const c_void,
        output: *mut c_void,
        scales: *mut c_float,
        rows: c_int,
        inner: c_int,
        stream: *mut c_void,
    ) -> c_int;
    /// Prepare the FP8 input of the MLP down projection from packed gate/up rows.
    /// Pass the BF16 gate followed by up values in each row. The kernel computes
    /// SwiGLU, rounds the activation through BF16, then writes E4M3 values and
    /// one FP32 scale per 128 activation channels.
    pub(super) fn tau_launch_fp8_quantize_silu(
        input: *const c_void,
        output: *mut c_void,
        scales: *mut c_float,
        rows: c_int,
        inner: c_int,
        stream: *mut c_void,
    ) -> c_int;
    /// Run block-scaled FP8 projection through the resolved ordinary prefill profile.
    /// Pass the encoded operands, FP32 scales and output precision. The kernel
    /// accumulates in FP32 in the requested scale order and writes the selected
    /// output type. A non-null validation receipt records the actual launch.
    pub(super) fn tau_launch_fp8_projection(
        input: *const c_void,
        weight: *const c_void,
        input_scale: *const c_float,
        weight_scale: *const c_float,
        output: *mut c_void,
        output_bf16: c_int,
        rows: c_int,
        columns: c_int,
        inner: c_int,
        combined_scales: c_int,
        prefill_kernel: c_int,
        receipt: *mut u32,
        stream: *mut c_void,
    ) -> c_int;
    /// Project one encoded activation row during cached decode.
    /// Pass the FP8 weights, input and weight scales, and a resolved decode
    /// profile. The kernel reads data in K128 blocks, accumulates in FP32 and
    /// writes the requested FP32 or BF16 output.
    pub(super) fn tau_launch_fp8_decode(
        input: *const c_void,
        weight: *const c_void,
        input_scale: *const c_float,
        weight_scale: *const c_float,
        output: *mut c_void,
        output_bf16: c_int,
        columns: c_int,
        inner: c_int,
        combined_scales: c_int,
        profile: c_int,
        receipt: *mut u32,
        stream: *mut c_void,
    ) -> c_int;
    /// Project BF16 activation rows with BF16 weights using K-ordered MMA.
    /// Pass row-major input [rows, inner], weights [columns, inner] and disjoint
    /// FP32 output [rows, columns]. The caller owns any subsequent rounding.
    pub(super) fn tau_launch_linear_bf16_fp32(
        input: *const c_void,
        weight: *const c_void,
        output: *mut c_float,
        rows: c_int,
        columns: c_int,
        inner: c_int,
        stream: *mut c_void,
    ) -> c_int;
    /// Return the U32 scratch words needed to reduce a vocabulary of this size.
    /// Use the count when reserving greedy decoding buffers before the launch.
    pub(super) fn tau_greedy_argmax_workspace_words(vocabulary: u32) -> usize;
    /// Select the next token from FP32 or BF16 vocabulary logits on the GPU.
    /// Pass scratch sized by the workspace query and two U32 result slots.
    /// The reduction writes the selected token ID and a validity flag.
    pub(super) fn tau_launch_greedy_argmax(
        logits: *const c_void,
        dtype: c_int,
        vocabulary: u32,
        scratch: *mut u32,
        scratch_words: usize,
        result: *mut u32,
        stream: *mut c_void,
    ) -> c_int;
    /// Queue one small BF16 operation used by prepared token decode.
    /// Set `kind` to choose embedding, residual addition, query packing, gating
    /// or KV append and pass the corresponding views and device metadata.
    /// The typed Rust wrapper documents the layouts for each operation.
    pub(super) fn tau_launch_decode_elementwise(
        kind: c_int,
        input: *const c_void,
        rhs: *const c_void,
        output: *mut c_void,
        metadata: *const u32,
        elements: c_int,
        width: c_int,
        capacity: c_int,
        transposed: c_int,
        stream: *mut c_void,
    ) -> c_int;
    /// Rotate a decode token's head features using its device-side position.
    /// Supply the appropriate cosine/sine tables and the rotary width. The
    /// kernel writes the rotated BF16 row, copying features beyond that width.
    pub(super) fn tau_launch_decode_rope(
        input: *const c_void,
        cos: *const c_void,
        sin: *const c_void,
        output: *mut c_void,
        metadata: *const u32,
        elements: c_int,
        dim: c_int,
        rotary_dim: c_int,
        stream: *mut c_void,
    ) -> c_int;
    /// Prepare one token for grouped decode attention before reading its KV cache.
    /// Pass packed query/gate, key and value projections, norm weights, rotary
    /// tables and position metadata. The kernel writes normalized, rotated Q,
    /// and appends the rotated K and new V at the supplied cache position.
    pub(super) fn tau_launch_decode_attention_prepare(
        query_gate: *const c_void,
        key: *const c_void,
        value: *const c_void,
        query_weight: *const c_void,
        key_weight: *const c_void,
        cos: *const c_void,
        sin: *const c_void,
        query_output: *mut c_void,
        cached_key: *mut c_void,
        cached_value: *mut c_void,
        metadata: *const u32,
        heads: c_int,
        kv_heads: c_int,
        dim: c_int,
        capacity: c_int,
        rotary_dim: c_int,
        layout: c_int,
        fp32_rope: c_int,
        query_epsilon: f32,
        key_epsilon: f32,
        stream: *mut c_void,
    ) -> c_int;

    /// Compute grouped attention over the live KV prefix during one decode step.
    /// Pass the prepared query, KV buffers, position, tile size and FP32 scratch
    /// for per-tile results. The launch writes BF16 context and combines tile
    /// results when the live prefix spans multiple tiles.
    pub(super) fn tau_fused_attention_context_limit(
        observed: c_int,
        output: *mut c_int,
    ) -> c_int;
    pub(super) fn tau_decode_attention_max_splits(
        bf16_products: i32,
        output: *mut i32,
    ) -> i32;
    pub(super) fn tau_launch_decode_attention(
        query: *const c_void,
        key: *const c_void,
        value: *const c_void,
        output: *mut c_void,
        metadata: *const u32,
        workspace: *mut f32,
        heads: c_int,
        kv_heads: c_int,
        dim: c_int,
        capacity: c_int,
        transposed: c_int,
        block_size: c_int,
        bf16_products: c_int,
        stream: *mut c_void,
    ) -> c_int;
    /// Filters projected Q/K/V features across a prompt chunk before GDN memory
    /// updates. Each channel has its own learned four-token causal filter, so
    /// the current token reads its three predecessors without mixing channels.
    ///
    /// Pass the strided BF16 input and history plus one filter per channel.
    /// The kernel writes BF16 results in the requested layout after the
    /// selected product and activation rounding. The model publishes the
    /// next raw-token history separately.
    pub(super) fn tau_launch_bf16_gdn_prefill_convolution(
        input: *const c_void,
        history: *const c_void,
        weight: *const c_void,
        output: *mut c_void,
        channels: c_int,
        tokens: c_int,
        input_channel_stride: i64,
        input_token_stride: i64,
        history_channel_stride: i64,
        history_token_stride: i64,
        stream: *mut c_void,
        mode: c_int,
        token_major: c_int,
    ) -> c_int;

    /// Adds a decoder branch back into the residual stream and normalizes that
    /// sum in one GPU kernel. Returns both the sum (`residual_output`) for later
    /// residual connections and its normalized values (`output`) for the next
    /// sublayer. Vectorized paths retain the sum in registers, avoiding another
    /// kernel launch and a separate normalization read of the residual buffer.
    ///
    /// The sum rounds to the selected FP32/BF16 storage dtype before RMSNorm.
    /// Normalization uses FP32 arithmetic and the centered scale `1 + weight`.
    /// `preferred_bytes` limits vectorized accesses to suitably aligned buffers.
    pub(super) fn tau_launch_fused_residual_rms_norm(
        input: *const c_void,
        branch: *const c_void,
        weight: *const c_void,
        residual_output: *mut c_void,
        output: *mut c_void,
        rows: c_int,
        columns: c_int,
        epsilon: c_float,
        dtype: c_int,
        stream: *mut c_void,
        preferred_bytes: c_int,
    ) -> c_int;

    /// Normalizes a retained FP32 decoder residual into BF16 activations.
    /// Passing a BF16 branch and an FP32 residual output fuses an addition
    /// into the normalization. Absent branch and residual pointers select
    /// normalization alone for layer inputs or the final model norm.
    pub(super) fn tau_launch_fp32_residual_rms_norm(
        input: *const c_void,
        branch: *const c_void,
        weight: *const c_void,
        residual_output: *mut c_void,
        output: *mut c_void,
        rows: c_int,
        columns: c_int,
        epsilon: c_float,
        stream: *mut c_void,
        preferred_bytes: c_int,
    ) -> c_int;

    /// Accumulates a BF16 feed-forward branch into a separate FP32 residual
    /// buffer for the next decoder block.
    pub(super) fn tau_launch_fp32_residual_add(
        input: *const c_void,
        branch: *const c_void,
        output: *mut c_void,
        count: c_int,
        stream: *mut c_void,
    ) -> c_int;

    /// Normalizes each activation row by its root-mean-square magnitude and
    /// applies the learned centered scale `x / sqrt(mean(x*x) + eps) * (1 + w)`.
    /// This prepares decoder activations for attention, GDN or MLP computation.
    ///
    /// Input, weight and output use the selected FP32/BF16 storage dtype, with
    /// FP32 normalization arithmetic. `preferred_bytes` limits memory access
    /// width. Alignment and row shape determine the vectorized or scalar path.
    pub(super) fn tau_launch_centered_rms_norm_configured(
        input: *const c_void,
        weight: *const c_void,
        output: *mut c_void,
        rows: c_int,
        columns: c_int,
        epsilon: c_float,
        dtype: c_int,
        stream: *mut c_void,
        preferred_bytes: c_int,
    ) -> c_int;

    /// Prepares Q and writes new K/V into retained pages for BF16 prefill.
    /// The prepared context plan reads those buffers on the same stream.
    pub(super) fn tau_launch_paged_prefill_prepare(
        qg: *const c_void,
        key: *const c_void,
        value: *const c_void,
        query_weight: *const c_void,
        key_weight: *const c_void,
        cos: *const c_void,
        sin: *const c_void,
        query: *mut c_void,
        cache_key: *mut c_void,
        cache_value: *mut c_void,
        rows: i32,
        offset: i32,
        rotary: i32,
        query_epsilon: f32,
        key_epsilon: f32,
        fp32_rope: i32,
        query_heads: i32,
        kv_heads: i32,
        stream: *mut c_void,
    ) -> i32;
    pub(super) fn tau_launch_strided_prefill_q_rms_norm(
        input: *const c_void,
        weight: *const c_void,
        output: *mut c_void,
        rows: c_int,
        epsilon: c_float,
        weight_dtype: c_int,
        stream: *mut c_void,
    ) -> c_int;

    /// Computes the gated activation in a SwiGLU MLP: `SiLU(gate) * up`.
    /// Each packed input row contains the gate projection followed by the up
    /// projection; the output has half as many columns. The down projection runs
    /// afterward in the caller. Selects vector transfers for BF16 storage.
    pub(super) fn tau_launch_silu_and_mul_bf16_prefill(
        input: *const c_void,
        output: *mut c_void,
        rows: c_int,
        columns: c_int,
        vector_width: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub(super) fn tau_launch_silu_and_mul(
        input: *const c_void,
        output: *mut c_void,
        rows: c_int,
        columns: c_int,
        dtype: c_int,
        stream: *mut c_void,
    ) -> c_int;

    /// Computes the routed-expert contribution for one token in a sparse MoE.
    /// Selects eight of 256 experts from router scores, normalizes their routing
    /// weights, and prepares GPU pointer arrays for the selected expert weights.
    /// Tensor-core projections retain FP32 accumulators through weighting, with
    /// a native SiLU kernel between them. A final GPU reduction sums weighted
    /// BF16 expert outputs in FP32 routing-rank order.
    ///
    /// Activations and expert weights are BF16; routing weights and output
    /// accumulation are FP32. The caller provides BF16 and FP32 intermediate
    /// buffers. The model adds the shared-expert contribution separately.
    pub(super) fn tau_launch_fused_bf16_moe_decode(
        input: *const c_void,
        router_logits: *const c_void,
        gate_up_weights: *const c_void,
        down_weights: *const c_void,
        selected_ids: *mut c_void,
        selected_weights: *mut c_void,
        pointer_workspace: *mut c_void,
        gate_up_output: *mut c_void,
        activated_output: *mut c_void,
        expert_output: *mut c_void,
        gate_up_fp32: *mut c_void,
        expert_fp32: *mut c_void,
        output: *mut c_void,
        hidden_size: c_int,
        intermediate_size: c_int,
        num_experts: c_int,
        experts_per_token: c_int,
        gate_up_config: &crate::MoeDecodeProfile,
        down_config: &crate::MoeDecodeProfile,
        receipts: *mut i32,
        stream: *mut c_void,
    ) -> c_int;

    /// Advances Gated DeltaNet by one generated token. Updates the short causal
    /// convolution history, normalizes Q/K, applies learned decay and correction
    /// to the long-term memory matrix, and produces a gated RMS-normalized value
    /// vector for the caller's output projection.
    ///
    /// Pass the decoder's packed `qkvz` and update/decay projections in `ba`.
    /// The kernel updates BF16 convolution history and FP32 state in place.
    /// For 128-by-128 heads, recurrence and norm are separate launches with
    /// `recurrence_output` scratch. Other head sizes fuse the two steps.
    pub(super) fn tau_launch_fused_bf16_gated_delta_net_decode(
        qkvz: *const c_void,
        ba: *const c_void,
        conv_weight: *const c_void,
        dt_bias: *const c_void,
        negative_a: *const c_void,
        norm_weight: *const c_void,
        conv_state: *mut c_void,
        recurrent_state: *mut c_void,
        convolved_qkv: *mut c_void,
        recurrence_output: *mut c_void,
        output: *mut c_void,
        conv_width: c_int,
        conv_kernel_size: c_int,
        num_key_heads: c_int,
        num_value_heads: c_int,
        key_head_dim: c_int,
        value_head_dim: c_int,
        epsilon: c_float,
        norm_bf16: c_int,
        reference_products: c_int,
        reference_reduction: c_int,
        stream: *mut c_void,
    ) -> c_int;

    /// Converts each FP32 recurrence readout through BF16, computes its RMSNorm
    /// in FP32, applies the direct learned norm weight and `SiLU(gate)`, and
    /// writes BF16 activations for the output projection. Pass one head's 128 value
    /// features per row and its corresponding gate.
    pub(super) fn tau_launch_gdn_prefill_norm(
        input: *const f32,
        gate: *const c_void,
        weight: *const c_void,
        output: *mut c_void,
        rows: i32,
        epsilon: f32,
        weight_bf16: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Applies prefill gated norm with Z at its original token stride and writes
    /// a packed BF16 output for the next projection.
    pub(super) fn tau_launch_gdn_prefill_norm_strided_z(
        input: *const f32,
        gate: *const c_void,
        weight: *const c_void,
        output: *mut c_void,
        rows: i32,
        epsilon: f32,
        weight_bf16: i32,
        value_heads: i32,
        gate_token_stride: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Computes four independent strided-Z head rows per block for BF16 prefill.
    pub(super) fn tau_launch_gdn_prefill_norm_strided_z_warp(
        input: *const f32,
        gate: *const c_void,
        weight: *const c_void,
        output: *mut c_void,
        rows: i32,
        epsilon: f32,
        weight_bf16: i32,
        value_heads: i32,
        gate_token_stride: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Normalizes the compact FP32 GDN readout with the strided Z gate and emits
    /// already quantized activations and per-head scales for the output GEMM.
    pub(super) fn tau_launch_gdn_prefill_strided_norm_quant(
        input: *const f32,
        gate: *const c_void,
        weight: *const c_void,
        encoded: *mut u8,
        scales: *mut f32,
        rows: i32,
        epsilon: f32,
        weight_bf16: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Prepares filtered Q/K/V features for recurrence without separate tensor
    /// expansion and normalization passes. Reads strided BF16 convolution output,
    /// maps shared Q/K heads to their value heads, L2-normalizes Q/K, scales Q,
    /// and packs FP32 Q, K, V, decay multiplier (`alpha`) and update gate (`beta`).
    pub(super) fn tau_launch_gdn_prefill_prepare(
        mixed: *const c_void,
        alpha: *const f32,
        beta: *const c_void,
        output: *mut f32,
        tokens: i32,
        key_heads: i32,
        value_heads: i32,
        token_stride: i64,
        channel_stride: i64,
        round_normalized: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Prepare tensor maps for the retained, aligned BF16 prefill operands.
    /// Returns -1 when the toolkit, kernel image or driver cannot use TMA.
    pub(super) fn tau_prepare_gdn_prefill_panel(
        input: *const f32,
        maps: *mut c_void,
    ) -> i32;
    /// Queue ordered FP32 prefill using the prepared maps and caller-owned state.
    pub(super) fn tau_launch_gdn_prefill_panel(
        maps: *const c_void,
        initial: *const f32,
        output: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    /// Processes every token in a prompt chunk, applying decay, memory prediction,
    /// delta correction and query readout to the recurrent FP32 memory matrix.
    /// State-column tiles stay in GPU registers across tokens to avoid repeatedly
    /// reading and writing the entire matrix. Pass the packed inputs and read-only
    /// initial state. The output contains each token's readout and the state used
    /// by the next chunk or decode. Separate state buffers also support capture.
    pub(super) fn tau_launch_gdn_prefill_recurrence_warps(
        input: *const f32,
        initial: *const f32,
        output: *mut f32,
        tokens: c_int,
        heads: c_int,
        warps: c_int,
        stream: *mut c_void,
    ) -> c_int;
    /// Run sequential GDN recurrence over a prompt chunk using the default geometry.
    /// Pass packed FP32 Q/K/V and gates, the initial state and a separate output
    /// slot. The output contains every token's readout followed by the final
    /// state for the next chunk or decode step.
    pub(super) fn tau_launch_gdn_prefill_recurrence(
        input: *const f32,
        initial: *const f32,
        output: *mut f32,
        tokens: i32,
        heads: i32,
        stream: *mut c_void,
    ) -> i32;
}
