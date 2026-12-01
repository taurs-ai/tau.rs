// Prepared dense prefill publishes grouped recurrence inputs and the two
// retained state views directly. This header shares the block recurrence's
// geometry and workspace contract.

constexpr int DirectTokens = 4;
constexpr int DirectElements = DirectTokens * Width;
constexpr int DirectChannels = (2 * InputHeads + Heads) * Width;
constexpr int HistoryChannels = 128;

// Preserve the original FP32 Q/K normalization tree when one warp owns a
// token. Each lane holds its four features before the final warp reduction.
__device__ __forceinline__ float prepare_token_norm(float a, float b, float c, float d) {
    float sum = __fadd_rn(__fadd_rn(__fmul_rn(a, a), __fmul_rn(c, c)),
                         __fadd_rn(__fmul_rn(b, b), __fmul_rn(d, d)));
    for (int offset = 16; offset != 0; offset /= 2)
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, offset));
    return sqrtf(__fadd_rn(__shfl_sync(0xffffffff, sum, 0), 1e-6f));
}

// One CTA filters four adjacent tokens for one grouped Q/K head. Its warps
// also prepare values and projected gates for the two associated value heads.
// The producer publishes the head-major BF16 tiles consumed by coefficients
// and carry from the same retained prefill workspace on the caller's stream.
__global__ void direct_grouped_tile(
    const __nv_bfloat16 *input, const __nv_bfloat16 *history,
    const __nv_bfloat16 *weight, const __nv_bfloat16 *ba, const void *dt_bias,
    const float *a_log, BlockWorkspace *w, long long token_stride,
    long long gate_stride, int bias_bf16) {
#if __CUDA_ARCH__ >= 900
    static_assert(Heads == 2 * InputHeads);
    __shared__ __align__(16) __nv_bfloat16 tile[4 * DirectElements];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int token = blockIdx.x * DirectTokens + warp, key_head = blockIdx.y;
    float q[4], k[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int feature = lane + i * 32;
        q[i] = tau_gdn_prefill::convolve(input, history, weight,
            key_head * Width + feature, token, 1, token_stride, 4, 1);
        k[i] = tau_gdn_prefill::convolve(input, history, weight,
            (InputHeads + key_head) * Width + feature, token, 1, token_stride, 4, 1);
    }
    const float q_norm = prepare_token_norm(q[0], q[1], q[2], q[3]);
    const float k_norm = prepare_token_norm(k[0], k[1], k[2], k[3]);
    auto *q_out = tile + warp * Width;
    auto *k_out = tile + DirectElements + warp * Width;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int feature = lane + i * 32;
        q_out[feature] = __float2bfloat16_rn(__fdiv_rn(q[i], q_norm));
        k_out[feature] = __float2bfloat16_rn(__fdiv_rn(k[i], k_norm));
    }
#pragma unroll
    for (int group = 0; group < 2; ++group) {
        const int head = key_head * 2 + group;
        auto *v_out = tile + (2 + group) * DirectElements + warp * Width;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int feature = lane + i * 32;
            const float v = tau_gdn_prefill::convolve(input, history, weight,
                (2 * InputHeads + head) * Width + feature, token, 1, token_stride, 4, 1);
            v_out[feature] = __float2bfloat16_rn(v);
        }
        if (lane == 0) {
            const auto gate = static_cast<long long>(token) * gate_stride;
            const float a = float(ba[gate + Heads + head]);
            const float bias = bias_bf16
                ? float(static_cast<const __nv_bfloat16 *>(dt_bias)[head])
                : static_cast<const float *>(dt_bias)[head];
            const float b = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-float(ba[gate + head]))));
            w->logs[token * Heads + head] = tau_gdn_prefill::log_decay(a, bias, a_log[head]);
            w->beta[head * Tokens + token] = float(__float2bfloat16_rn(b));
        }
    }

    // Each plane spans 1 KiB of adjacent head-major token rows. One thread
    // publishes the four complete planes after joining the producer warps.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        const int first = blockIdx.x * DirectTokens;
        __nv_bfloat16 *const destination[] = {
            w->query + head_offset(first, key_head),
            w->key + head_offset(first, key_head),
            w->value + head_offset(first, key_head * 2),
            w->value + head_offset(first, key_head * 2 + 1),
        };
#pragma unroll
        for (int plane = 0; plane < 4; ++plane) {
            const auto src = uint32_t(__cvta_generic_to_shared(tile + plane * DirectElements));
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                         :: "l"(destination[plane]), "r"(src),
                            "r"(uint32_t(DirectElements * sizeof(*tile))) : "memory");
        }
        asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group 0;" ::: "memory");
    }
#else
    __trap();
#endif
}

// Publish the last four projected rows in the next convolution's channel-major
// history slot. A CTA groups coalesced input loads into one contiguous store
// while preserving the raw BF16 values across chunk boundaries.
__global__ void publish_raw_history(const uint16_t *input, uint2 *history,
                                    long long token_stride) {
#if __CUDA_ARCH__ >= 900
    const int index = blockIdx.x * HistoryChannels + threadIdx.x;
    const auto *rows = input + (Tokens - 4) * token_stride + index;
    const uint2 packed = make_uint2(
        uint32_t(rows[0]) | (uint32_t(rows[token_stride]) << 16),
        uint32_t(rows[2 * token_stride]) | (uint32_t(rows[3 * token_stride]) << 16));
    __shared__ __align__(16) uint2 tile[HistoryChannels];
    tile[threadIdx.x] = packed;
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        auto *out = history + blockIdx.x * HistoryChannels;
        const auto src = uint32_t(__cvta_generic_to_shared(tile));
        asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                     :: "l"(out), "r"(src), "r"(uint32_t(sizeof(tile))) : "memory");
        asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group 0;" ::: "memory");
    }
#else
    __trap();
#endif
}

// Carry's state stripe is contiguous in shared memory. The map embeds the
// prepared output state's physical strides so each CTA publishes its disjoint
// FP32 stripe directly before the next chunk can consume that state.
__device__ __forceinline__ void publish_state_tensor(
    const float *tile, const void *state_map, int first, int head) {
#if __CUDA_ARCH__ >= 900
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        const auto src = uint32_t(__cvta_generic_to_shared(tile));
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group "
                     "[%0, {%1, %2}], [%3];"
                     :: "l"(state_map), "r"(first), "r"(head * Width), "r"(src) : "memory");
        asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group 0;" ::: "memory");
    }
#else
    __trap();
#endif
}
