// Architecture-matched FA2 for the retained BF16 pages. A separate translation
// unit keeps the FA2 parameter definitions independent of Hopper's dense FA3.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/prefill.cuh>

// The FA2 context uses one KV tile per query tile and needs no merge storage.
extern "C" int tau_flashinfer_attention_paged_workspace(int rows, int query_heads, size_t* bytes) {
    if (!bytes || rows <= 0 || rows > 2048 || (query_heads != 16 && query_heads != 24))
        return cudaErrorInvalidValue;
    *bytes = 0;
    return 0;
}

// The prepared program owns immutable batch-one metadata and cache addresses.
// The plan uses one KV tile per query tile and emits token-major context.
extern "C" int tau_flashinfer_attention_paged(void*, const void* query,
    const void* key, const void* value, const int* metadata, void* output,
    void*, int rows, int live, int query_heads, int kv_heads, void* stream) {
    using Bf = __nv_bfloat16;
    constexpr int width = 256, page = 64, tile_q = 64;
    if (!query || !key || !value || !metadata || !output || rows <= 0 ||
        rows > 2048 || live < rows ||
        !((query_heads == 16 && kv_heads == 2) || ((query_heads == 16 || query_heads == 24) && kv_heads == 4)))
        return cudaErrorInvalidValue;
    const int pages = 1 + (live - 1) / page;
    const int tiles = (rows * (query_heads / kv_heads) + tile_q - 1) / tile_q;
    // [KV indptr, last page length, Q/O indptr, KV token indptr, page IDs,
    // request IDs, query tile IDs, KV tile IDs].
    auto* data = const_cast<int*>(metadata);
    auto cache = flashinfer::paged_kv_t<Bf, int>(kv_heads, page, width, 1,
        flashinfer::QKVLayout::kHND, static_cast<Bf*>(const_cast<void*>(key)),
        static_cast<Bf*>(const_cast<void*>(value)), data + 7, data, data + 2);
    using Params = flashinfer::BatchPrefillPagedParams<Bf, Bf, Bf, int>;
    Params params(static_cast<Bf*>(const_cast<void*>(query)), cache,
        nullptr, data + 3, nullptr, nullptr, static_cast<Bf*>(output),
        nullptr, nullptr, query_heads, query_heads * width, width, -1, 0.f,
        1.f / 16, 1.f, 1.f);
    params.request_indices = data + 7 + pages;
    params.qo_tile_indices = params.request_indices + tiles;
    params.kv_tile_indices = params.qo_tile_indices + tiles;
    params.o_indptr = params.q_indptr;
    params.kv_chunk_size_ptr = data + 6;
    params.padded_batch_size = tiles;
    params.max_total_num_rows = rows;
    return flashinfer::BatchPrefillWithPagedKVCacheDispatched<true, tile_q, width,
        width, flashinfer::PosEncodingMode::kNone, false, flashinfer::MaskMode::kCausal,
        false, flashinfer::DefaultAttention<false, false, false, false>>(params,
        nullptr, nullptr, false, static_cast<cudaStream_t>(stream));
}
