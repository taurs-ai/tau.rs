// Complete the causal interaction readout for a single 16-column value stripe.
// The incoming-state contribution in partial was accumulated by the same warp.
__device__ void publish_readout(const BlockWorkspace *w, int bh, int chunk, int head,
                                int first, const __nv_bfloat16 *delta, float *partial,
                                float *output) {
    using namespace nvcuda;
    constexpr int Stripe = 16;
    const int tid = threadIdx.x, row = (tid / 32) * Stripe;
    const int base = (bh * Rows + row) * Rows;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> sum;
    wmma::load_matrix_sync(sum, partial + row * Stripe, Stripe, wmma::mem_row_major);
    for (int k = 0; k < Rows; k += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> hi, lo;
        wmma::load_matrix_sync(a, w->interaction_hi + base + k, Rows);
        wmma::load_matrix_sync(hi, delta + k * Stripe, Stripe);
        wmma::mma_sync(sum, a, hi, sum);
        wmma::load_matrix_sync(lo, delta + (Rows + k) * Stripe, Stripe);
        wmma::mma_sync(sum, a, lo, sum);
        wmma::load_matrix_sync(a, w->interaction_lo + base + k, Rows);
        wmma::mma_sync(sum, a, hi, sum);
    }
    wmma::store_matrix_sync(partial + row * Stripe, sum, Stripe, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < Rows * Stripe; i += blockDim.x) {
        const int token = chunk * Rows + i / Stripe;
        output[(token * Heads + head) * Width + first + i % Stripe] =
            partial[i] * QueryScale;
    }
    __syncthreads();
}

// One CTA owns sixteen value columns of the FP32 K,V state. Every B64 step
// forms an incoming-state-dependent residual and applies the factor to it.
// The readout receives the unweighted correction; decay is applied only to
// the temporary update operand. Both physical state endpoints remain FP32.
template <bool TensorStore>
__device__ __forceinline__ void run_block_carry(
    const float *initial, float *output, BlockWorkspace *w, int heads, const void *map) {
    using namespace nvcuda;
    constexpr int VTile = 16, Warps = 4, BlockThreads = 32 * Warps;
    constexpr int StageAlignment = TensorStore ? 128 : 32;
    const int tid = threadIdx.x, warp = tid / 32;
    const int head = blockIdx.y, first = blockIdx.x * VTile;
    __shared__ __align__(StageAlignment) float stage[Width * VTile];
    __shared__ __align__(32) float residual[Rows * VTile];
    __shared__ __align__(32) __nv_bfloat16 hi[Width * VTile], lo[Width * VTile];
    __shared__ __align__(32) __half r_hi[Rows * VTile], r_lo[Rows * VTile];
    using Acc = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
    using BFLeft =
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major>;
    using BFRight =
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major>;
    __shared__ __align__(32) float partial[Rows * VTile];
    Acc state[Width / (16 * Warps)];
    for (int i = tid; i < Width * VTile; i += BlockThreads)
        stage[i] = initial[(head * Width + i / VTile) * Width + first + i % VTile];
    __syncthreads();
    for (int i = 0; i < Width / (16 * Warps); ++i)
        wmma::load_matrix_sync(state[i], stage + (i * Warps + warp) * 16 * VTile, VTile,
                               wmma::mem_row_major);
    for (int chunk = 0; chunk < Tokens / Rows; ++chunk) {
        const int bh = chunk * heads + head;
        const auto *keys = w->key + head_offset(chunk * Rows, head / 2);
        const auto *factor = w->factor_hi + size_t(bh) * Rows * Rows;
        for (int i = 0; i < Width / (16 * Warps); ++i) {
            const int feature = (i * Warps + warp) * 16;
            wmma::store_matrix_sync(stage + feature * VTile, state[i], VTile,
                                    wmma::mem_row_major);
        }
        __syncthreads();
        for (int i = tid; i < Width * VTile; i += BlockThreads) {
            hi[i] = __float2bfloat16_rn(stage[i]);
            lo[i] = __float2bfloat16_rn(stage[i] - __bfloat162float(hi[i]));
        }
        __syncthreads();
        Acc read_prefix;
        wmma::fill_fragment(read_prefix, 0.f);
        const int tile_row = warp * 16;
        Acc prediction;
        wmma::fill_fragment(prediction, 0.f);
        for (int f = 0; f < Width; f += 16) {
            BFLeft key;
            BFRight memory;
            wmma::load_matrix_sync(key, keys + tile_row * Width + f, Width);
            wmma::load_matrix_sync(memory, hi + f * VTile, VTile);
            BFLeft query;
            const auto *q = w->query + head_offset(chunk * Rows, head / 2);
            wmma::load_matrix_sync(query, q + tile_row * Width + f, Width);
            wmma::mma_sync(read_prefix, query, memory, read_prefix);
            wmma::mma_sync(prediction, key, memory, prediction);
            wmma::load_matrix_sync(memory, lo + f * VTile, VTile);
            wmma::mma_sync(read_prefix, query, memory, read_prefix);
            wmma::mma_sync(prediction, key, memory, prediction);
        }
        wmma::store_matrix_sync(residual + tile_row * VTile, prediction, VTile,
                                wmma::mem_row_major);
        wmma::store_matrix_sync(partial + tile_row * VTile, read_prefix, VTile,
                                wmma::mem_row_major);
        __syncthreads();
        for (int i = tid; i < Rows * VTile; i += BlockThreads) {
            const int row = i / VTile, col = first + i % VTile;
            const auto pos = head_offset(chunk * Rows + row, head) + col;
            const float v = __bfloat162float(w->value[pos]);
            const float value = w->beta[head * Tokens + chunk * Rows + row] *
                                fmaf(-w->prefix[bh * Rows + row], residual[i], v);
            residual[i] = value;
            partial[i] *= w->prefix[bh * Rows + row];
            r_hi[i] = __float2half_rn(value);
            r_lo[i] = __float2half_rn(value - float(r_hi[i]));
        }
        __syncthreads();
        Acc solved;
        wmma::fill_fragment(solved, 0.f);
        // Causal upper tiles are identically zero. The diagonal tile is masked
        // by explicit factor values from the FP32 solve.
        for (int k = 0; k <= tile_row; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> f;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> r;
            wmma::load_matrix_sync(f, factor + tile_row * Rows + k, Rows);
            wmma::load_matrix_sync(r, r_hi + k * VTile, VTile);
            wmma::mma_sync(solved, f, r, solved);
            auto rlow = r;
            wmma::load_matrix_sync(rlow, r_lo + k * VTile, VTile);
            wmma::mma_sync(solved, f, rlow, solved);
            wmma::load_matrix_sync(
                f, w->factor_lo + size_t(bh) * Rows * Rows + tile_row * Rows + k, Rows);
            wmma::mma_sync(solved, f, r, solved);
        }
        wmma::store_matrix_sync(stage + tile_row * VTile, solved, VTile,
                                wmma::mem_row_major);
        __syncthreads();
        for (int i = tid; i < Rows * VTile; i += BlockThreads) {
            const int row = i / VTile;
            const float delta = stage[i];
            reinterpret_cast<__nv_bfloat16 *>(residual)[i] = __float2bfloat16_rn(delta);
            reinterpret_cast<__nv_bfloat16 *>(residual)[Rows * VTile + i] =
                __float2bfloat16_rn(delta - __bfloat162float(__float2bfloat16_rn(delta)));
            const float update = delta * w->suffix[bh * Rows + row];
            hi[i] = __float2bfloat16_rn(update);
            lo[i] = __float2bfloat16_rn(update - __bfloat162float(hi[i]));
        }
        __syncthreads();
        publish_readout(w, bh, chunk, head, first,
                        reinterpret_cast<const __nv_bfloat16 *>(residual), partial, output);
        const float decay = w->prefix[(bh + 1) * Rows - 1];
        for (int i = 0; i < Width / (16 * Warps); ++i) {
            const int feature = (i * Warps + warp) * 16;
            for (int item = 0; item < state[i].num_elements; ++item)
                state[i].x[item] *= decay;
            for (int row = 0; row < Rows; row += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major>
                    key;
                BFRight change;
                wmma::load_matrix_sync(key, keys + row * Width + feature, Width);
                wmma::load_matrix_sync(change, hi + row * VTile, VTile);
                wmma::mma_sync(state[i], key, change, state[i]);
                wmma::load_matrix_sync(change, lo + row * VTile, VTile);
                wmma::mma_sync(state[i], key, change, state[i]);
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < Width / (16 * Warps); ++i) {
        const int f = (i * Warps + warp) * 16;
        wmma::store_matrix_sync(stage + f * VTile, state[i], VTile, wmma::mem_row_major);
    }
    if constexpr (TensorStore) {
#if CUDART_VERSION >= 12050
        publish_state_tensor(stage, map, first, head);
#endif
    } else {
        __syncthreads();
        auto *final = output + size_t(Tokens) * heads * Width;
        for (int i = tid; i < Width * VTile; i += BlockThreads)
            final[(head * Width + i / VTile) * Width + first + i % VTile] = stage[i];
    }
}

// The ordinary block path keeps final state beside readout in its combined bank.
__global__ void block_carry(const float *initial, float *output, BlockWorkspace *w,
                           int heads) {
    run_block_carry<false>(initial, output, w, heads, nullptr);
}

#if CUDART_VERSION >= 12050
// The prepared path maps its independently retained state destination before
// graph capture. The shared recurrence keeps the same FP32 state arithmetic.
__global__ void block_carry_direct(
    const float *initial, float *output, BlockWorkspace *w,
    __grid_constant__ const CUtensorMap map) {
#if __CUDA_ARCH__ >= 900
    run_block_carry<true>(initial, output, w, Heads, &map);
#else
    __trap();
#endif
}
#endif
