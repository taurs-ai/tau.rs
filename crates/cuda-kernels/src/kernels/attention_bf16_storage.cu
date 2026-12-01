// Prepared attention for native FP8 models, whose surrounding activations stay
// BF16. Retain eager score, scaled-score and normalized-probability rounding
// before another FP8 projection can amplify a changed arithmetic policy.
// Existing tuned BF16 attention kernels and their split policies stay separate.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>

// Device addresses for the two retained BF16 stages and optional observations.
// Rust owns all allocations. Launchers copy this packet into kernel parameters;
// graphs retain device addresses, never this host stack object. Raw QK/statistics/
// FP32 context are diagnostic-only; staged execution needs just scores/probability.
struct DecodeAttentionStorage {
    void* scaled_scores;
    void* probabilities;
    float* qk_f32;
    void* qk_bf16;
    float* statistics; // [heads,3]: maximum, denominator, reciprocal
    float* context_f32;
};
static_assert(sizeof(DecodeAttentionStorage) == 6 * sizeof(void*));
// Fixed launch geometry copied by the host dispatcher before graph recording.
// Zero preserves mechanical decomposition; positive tiles partition independent
// QK tokens or PV features. The model resolves defaults before capture/replay.
struct DecodeAttentionProfile {
    int context_tile;
    int feature_tile;
};
static_assert(sizeof(DecodeAttentionProfile) == 2 * sizeof(int));

namespace tau_attention_storage {
using B = __nv_bfloat16;

// Eight lanes cooperate per dot product. One warp normalizes live scores with the
// ordinary FP32 softmax reduction; all warps then consume BF16 probabilities.
// Keeping the whole live context together preserves global probability rounding
// instead of rounding independently normalized tiles before combining them.
template<bool Observe>
__device__ __forceinline__ void attention_body(const B* query, const B* key,
    const B* value, B* output,
    const unsigned* metadata, int heads, int kv_heads, int dim, int capacity,
    int transposed, B scale, DecodeAttentionStorage observation) {
    extern __shared__ float scores[];
    const int head = blockIdx.x;
    const int kv_head = head / (heads / kv_heads);
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int length = metadata[1] + 1;
    // Keep this FP32 reduction tree explicit: a small change near a BF16
    // midpoint can alter the next projection's dynamic FP8 codes. The trained
    // storage-boundary gate checks this independently of whole-model drift.
    const int dot_lane = threadIdx.x % 8;
    for (int token = threadIdx.x / 8; token < length; token += 32) {
        float dot = 0.f;
        for (int d = dot_lane; d < dim; d += 8) {
            const size_t index = transposed
                ? ((size_t)kv_head * dim + d) * capacity + token
                : ((size_t)kv_head * capacity + token) * dim + d;
            dot = __fadd_rn(dot, __fmul_rn(
                __bfloat162float(query[head * dim + d]),
                __bfloat162float(key[index])));
        }
        // The final token tile may leave other eight-lane sets inactive.
        const unsigned active = 0xffu << ((lane / 8) * 8);
        for (int mask = 4; mask > 0; mask >>= 1)
            dot += __shfl_xor_sync(active, dot, mask, 8);
        if (!dot_lane) {
            const B stored_dot = __float2bfloat16_rn(dot);
            const B scaled = stored_dot * scale;
            scores[token] = __bfloat162float(scaled);
            if constexpr (Observe) {
                const size_t index = (size_t)head * capacity + token;
                ((B*)observation.scaled_scores)[index] = scaled;
                if (observation.qk_f32) observation.qk_f32[index] = dot;
                if (observation.qk_bf16)
                    ((B*)observation.qk_bf16)[index] = stored_dot;
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        float maximum = -INFINITY;
        for (int token = lane; token < length; token += 32)
            maximum = fmaxf(maximum, scores[token]);
        for (int mask = 16; mask > 0; mask >>= 1)
            maximum = fmaxf(maximum,
                __shfl_xor_sync(0xffffffff, maximum, mask));
        float denominator = 0.f;
        for (int token = lane; token < length; token += 32) {
            const float value = expf(scores[token] - maximum);
            scores[token] = value;
            denominator += value;
        }
        for (int mask = 16; mask > 0; mask >>= 1)
            denominator += __shfl_xor_sync(0xffffffff, denominator, mask);
        const float inverse = 1.f / denominator;
        if constexpr (Observe) {
            if (!lane && observation.statistics) {
                observation.statistics[head * 3] = maximum;
                observation.statistics[head * 3 + 1] = denominator;
                observation.statistics[head * 3 + 2] = inverse;
            }
        }
        for (int token = lane; token < length; token += 32) {
            const B probability = __float2bfloat16_rn(scores[token] * inverse);
            scores[token] = __bfloat162float(probability);
            if constexpr (Observe)
                ((B*)observation.probabilities)[(size_t)head * capacity + token]
                    = probability;
        }
    }
    __syncthreads();
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        // Independent FP32 partial sums avoid a long serial accumulation and
        // reduce cancellation error before the established BF16 output round.
        float partial[8] = {};
        int token = 0;
        for (; token + 7 < length; token += 8) {
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                partial[j] = __fadd_rn(partial[j], __fmul_rn(scores[token + j],
                    __bfloat162float(value[
                        ((size_t)kv_head * capacity + token + j) * dim + d])));
        }
        float sum = ((partial[0] + partial[1]) + (partial[2] + partial[3]))
            + ((partial[4] + partial[5]) + (partial[6] + partial[7]));
        for (; token < length; ++token)
            sum = __fadd_rn(sum, __fmul_rn(scores[token], __bfloat162float(
                value[((size_t)kv_head * capacity + token) * dim + d])));
        if constexpr (Observe) {
            if (observation.context_f32)
                observation.context_f32[head * dim + d] = sum;
        }
        output[head * dim + d] = __float2bfloat16_rn(sum);
    }
}
// Keep the production entrypoint and launch geometry unchanged. The discarded
// observation branch adds no device stores to the normal fused implementation.
__global__ void attention(const B* query, const B* key, const B* value, B* output,
    const unsigned* metadata, int heads, int kv_heads, int dim, int capacity,
    int transposed, B scale) {
    attention_body<false>(query, key, value, output, metadata, heads, kv_heads,
        dim, capacity, transposed, scale, {});
}

// Read back values produced by the actual fused arithmetic. Tests first prove
// this observed invocation reproduces the retained pre-edit context exactly.
__global__ void attention_observed(const B* query, const B* key, const B* value,
    B* output, const unsigned* metadata, int heads, int kv_heads, int dim,
    int capacity, int transposed, B scale, DecodeAttentionStorage observation) {
    attention_body<true>(query, key, value, output, metadata, heads, kv_heads,
        dim, capacity, transposed, scale, observation);
}
// Stage one retains the fused eight-lane dot tree and both BF16 rounds. One
// block still owns a query head; later tuning can change ownership independently
// after these per-token results have been qualified against frozen observations.
__global__ void query_key_stage(const B* query, const B* key,
    const unsigned* metadata, int heads, int kv_heads, int dim, int capacity,
    int transposed, B scale, int context_tile, DecodeAttentionStorage storage) {
    const int head = blockIdx.x, kv_head = head / (heads / kv_heads);
    const int lane = threadIdx.x % 32, dot_lane = threadIdx.x % 8;
    const int length = metadata[1] + 1;
    const int begin = blockIdx.y * context_tile;
    const int end = min(length, begin + context_tile);
    if (begin >= length) return;
    for (int token = begin + threadIdx.x / 8; token < end; token += 32) {
        float dot = 0.f;
        for (int d = dot_lane; d < dim; d += 8) {
            const size_t index = transposed
                ? ((size_t)kv_head * dim + d) * capacity + token
                : ((size_t)kv_head * capacity + token) * dim + d;
            dot = __fadd_rn(dot, __fmul_rn(__bfloat162float(query[head * dim + d]),
                __bfloat162float(key[index])));
        }
        const unsigned active = 0xffu << ((lane / 8) * 8);
        for (int mask = 4; mask > 0; mask >>= 1)
            dot += __shfl_xor_sync(active, dot, mask, 8);
        if (!dot_lane) {
            const size_t index = (size_t)head * capacity + token;
            const B rounded = __float2bfloat16_rn(dot);
            ((B*)storage.scaled_scores)[index] = rounded * scale;
            if (storage.qk_f32) storage.qk_f32[index] = dot;
            if (storage.qk_bf16) ((B*)storage.qk_bf16)[index] = rounded;
        }
    }
}

// Stage two uses the same whole-prefix lane-strided softmax and XOR tree. Input
// scores already hold the original BF16 scale round. Recompute exponentials for
// the final pass instead of adding a global FP32 temporary; identical inputs and
// expf preserve the values used by the fused kernel's in-place shared scratch.
__global__ void probability_stage(const unsigned* metadata, int capacity,
    DecodeAttentionStorage storage) {
    const int head = blockIdx.x, lane = threadIdx.x;
    const int length = metadata[1] + 1;
    const B* scores = (const B*)storage.scaled_scores + (size_t)head * capacity;
    B* probabilities = (B*)storage.probabilities + (size_t)head * capacity;
    float maximum = -INFINITY;
    for (int token = lane; token < length; token += 32)
        maximum = fmaxf(maximum, __bfloat162float(scores[token]));
    for (int mask = 16; mask > 0; mask >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, mask));
    float denominator = 0.f;
    for (int token = lane; token < length; token += 32)
        denominator += expf(__bfloat162float(scores[token]) - maximum);
    for (int mask = 16; mask > 0; mask >>= 1)
        denominator += __shfl_xor_sync(0xffffffff, denominator, mask);
    const float inverse = 1.f / denominator;
    if (!lane && storage.statistics) {
        storage.statistics[head * 3] = maximum;
        storage.statistics[head * 3 + 1] = denominator;
        storage.statistics[head * 3 + 2] = inverse;
    }
    for (int token = lane; token < length; token += 32)
        probabilities[token] = __float2bfloat16_rn(
            expf(__bfloat162float(scores[token]) - maximum) * inverse);
}

// Stage three retains all eight FP32 partial sums, their balanced merge and the
// scalar tail after that merge. Reading widened BF16 probability is exact: the
// fused kernel similarly widens its BF16 round before retaining FP32 scratch.
__global__ void context_stage(const B* value, B* output, const unsigned* metadata,
    int heads, int kv_heads, int dim, int capacity, int feature_tile,
    DecodeAttentionStorage storage) {
    const int head = blockIdx.x, kv_head = head / (heads / kv_heads);
    const int length = metadata[1] + 1;
    const B* probability = (const B*)storage.probabilities + (size_t)head * capacity;
    const int begin = blockIdx.y * feature_tile;
    const int end = min(dim, begin + feature_tile);
    for (int d = begin + threadIdx.x; d < end; d += blockDim.x) {
        float partial[8] = {};
        int token = 0;
        for (; token + 7 < length; token += 8) {
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                partial[j] = __fadd_rn(partial[j], __fmul_rn(
                    __bfloat162float(probability[token + j]),
                    __bfloat162float(value[
                        ((size_t)kv_head * capacity + token + j) * dim + d])));
        }
        float sum = ((partial[0] + partial[1]) + (partial[2] + partial[3]))
            + ((partial[4] + partial[5]) + (partial[6] + partial[7]));
        for (; token < length; ++token)
            sum = __fadd_rn(sum, __fmul_rn(__bfloat162float(probability[token]),
                __bfloat162float(value[
                    ((size_t)kv_head * capacity + token) * dim + d])));
        if (storage.context_f32) storage.context_f32[head * dim + d] = sum;
        output[head * dim + d] = __float2bfloat16_rn(sum);
    }
}
// Distribute the eight existing PV subsequences across threads. A block owns
// one head/feature tile; each warp bank accumulates its original j+8*n sequence.
// Only the final owner loads the eight shared FP32 partials, performs the frozen
// balanced merge and adds the scalar tail. No reduction order or storage round
// changes, and no extra global workspace is required.
__global__ void context_partial_stage(const B* value, B* output,
    const unsigned* metadata, int heads, int kv_heads, int dim, int capacity,
    int features, DecodeAttentionStorage storage) {
    __shared__ float partials[8 * 128];
    const int head = blockIdx.x, kv_head = head / (heads / kv_heads);
    const int feature = threadIdx.x % features;
    const int bank = threadIdx.x / features;
    const int d = blockIdx.y * features + feature;
    const int length = metadata[1] + 1, full = length / 8 * 8;
    const B* probability = (const B*)storage.probabilities + (size_t)head * capacity;
    float partial = 0.f;
    if (d < dim) {
        for (int token = bank; token < full; token += 8)
            partial = __fadd_rn(partial, __fmul_rn(
                __bfloat162float(probability[token]), __bfloat162float(value[
                    ((size_t)kv_head * capacity + token) * dim + d])));
    }
    partials[bank * features + feature] = partial;
    __syncthreads();
    if (bank == 0 && d < dim) {
        float p[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) p[j] = partials[j * features + feature];
        float sum = ((p[0] + p[1]) + (p[2] + p[3]))
            + ((p[4] + p[5]) + (p[6] + p[7]));
        for (int token = full; token < length; ++token)
            sum = __fadd_rn(sum, __fmul_rn(__bfloat162float(probability[token]),
                __bfloat162float(value[
                    ((size_t)kv_head * capacity + token) * dim + d])));
        if (storage.context_f32) storage.context_f32[head * dim + d] = sum;
        output[head * dim + d] = __float2bfloat16_rn(sum);
    }
}
} // namespace tau_attention_storage

// Each fused kernel uses one FP32 shared score per retained cache slot.
// Query the loaded variant so planning uses the current device's launch limit.
extern "C" int tau_fused_attention_context_limit(int observed, int* output) {
    if (!output || (observed != 0 && observed != 1))
        return (int)cudaErrorInvalidValue;
    using namespace tau_attention_storage;
    cudaFuncAttributes attributes;
    auto status = observed ? cudaFuncGetAttributes(&attributes, attention_observed)
                           : cudaFuncGetAttributes(&attributes, attention);
    if (status != cudaSuccess) return (int)status;
    if (attributes.maxThreadsPerBlock < 256 ||
        attributes.maxDynamicSharedSizeBytes < (int)sizeof(float))
        return (int)cudaErrorInvalidConfiguration;
    *output = attributes.maxDynamicSharedSizeBytes / (int)sizeof(float);
    return (int)cudaSuccess;
}

// The caller validates live positions and shared memory at cold registration.
// Unused KV slots can contain arbitrary NaNs.
extern "C" int tau_launch_attention_bf16_storage(const void* query,
    const void* key, const void* value, void* output, const unsigned* metadata,
    int heads, int kv_heads, int dim, int capacity, int transposed, void* stream) {
    if (!query || !key || !value || !output || !metadata || heads <= 0 ||
        kv_heads <= 0 || heads % kv_heads || dim <= 0 || dim > 256 ||
        capacity <= 0 || (transposed != 0 && transposed != 1))
        return 1;
    using namespace tau_attention_storage;
    const B scale = __float2bfloat16_rn((float)(1. / sqrt((double)dim)));
    attention<<<heads, 256, capacity * sizeof(float), (cudaStream_t)stream>>>(
        (const B*)query, (const B*)key, (const B*)value, (B*)output, metadata,
        heads, kv_heads, dim, capacity, transposed, scale);
    return (int)cudaGetLastError();
}

// Enqueue a cold-resolved staged implementation or explicit fused observation.
// Model policy retains the original fused entrypoint for unqualified geometry.
extern "C" int tau_launch_attention_storage(const void* query,
    const void* key, const void* value, void* output, const unsigned* metadata,
    const DecodeAttentionStorage* storage, int heads, int kv_heads, int dim,
    int capacity, int transposed, int staged, const DecodeAttentionProfile* profile,
    void* stream) {
    if (!query || !key || !value || !output || !metadata || !storage ||
        !storage->scaled_scores || !storage->probabilities || heads <= 0 ||
        kv_heads <= 0 || heads % kv_heads || dim <= 0 || dim > 256 ||
        capacity <= 0 ||
        (transposed != 0 && transposed != 1) ||
        (staged < 0 || staged > 2)) return (int)cudaErrorInvalidValue;
    using namespace tau_attention_storage;
    const B scale = __float2bfloat16_rn((float)(1. / sqrt((double)dim)));
    if (!profile || profile->context_tile < 0 || profile->context_tile > 8192 ||
        (profile->context_tile && (profile->context_tile < 32 ||
        (profile->context_tile & (profile->context_tile - 1)))) ||
        profile->feature_tile < 0 ||
        profile->feature_tile > 256 || (profile->feature_tile != 0 &&
        (profile->feature_tile < 32 || (profile->feature_tile &
            (profile->feature_tile - 1))))) return (int)cudaErrorInvalidValue;
    if (!staged && (profile->context_tile || profile->feature_tile))
        return (int)cudaErrorInvalidValue;
    if (staged) {
        const int tokens = profile->context_tile ? profile->context_tile : capacity;
        const int features = profile->feature_tile ? profile->feature_tile : dim;
        const int threads = profile->feature_tile ? profile->feature_tile : 256;
        if (staged == 2 && (features > 128 || profile->feature_tile == 0))
            return (int)cudaErrorInvalidValue;
        const auto cuda_stream = (cudaStream_t)stream;
        query_key_stage<<<dim3(heads, 1 + (capacity - 1) / tokens), 256,
            0, cuda_stream>>>((const B*)query, (const B*)key, metadata, heads,
                kv_heads, dim, capacity, transposed, scale, tokens, *storage);
        auto status = cudaGetLastError();
        if (status != cudaSuccess) return (int)status;
        probability_stage<<<heads, 32, 0, cuda_stream>>>(metadata, capacity, *storage);
        status = cudaGetLastError();
        if (status != cudaSuccess) return (int)status;
        if (staged == 2) {
            context_partial_stage<<<dim3(heads, (dim + features - 1) / features),
                features * 8, 0, cuda_stream>>>((const B*)value, (B*)output,
                    metadata, heads, kv_heads, dim, capacity, features, *storage);
            return (int)cudaGetLastError();
        }
        context_stage<<<dim3(heads, (dim + features - 1) / features), threads,
            0, cuda_stream>>>((const B*)value, (B*)output, metadata, heads, kv_heads,
                dim, capacity, features, *storage);
        return (int)cudaGetLastError();
    }
    attention_observed<<<heads, 256, capacity * sizeof(float),
        (cudaStream_t)stream>>>((const B*)query, (const B*)key, (const B*)value,
            (B*)output, metadata, heads, kv_heads, dim, capacity, transposed,
            scale, *storage);
    return (int)cudaGetLastError();
}
