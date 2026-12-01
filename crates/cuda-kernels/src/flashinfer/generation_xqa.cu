// Tau's BF16 batch-one boundary for FlashInfer XQA. Q and O are head-major
// single tokens. A strided page view addresses the existing linear decode KV.
#include <algorithm>
#include <exception>
#include <string>

#include "mha.h"

namespace {
thread_local std::string last_error;
}

extern "C" unsigned tau_generation_abi() { return 1; }
extern "C" unsigned tau_generation_arch() { return TAU_GENERATION_ARCH; }
extern "C" unsigned tau_generation_head_group() { return headGrpSize; }
extern "C" const char* tau_generation_error() { return last_error.c_str(); }

extern "C" int tau_generation_init(const char*, void** image) {
    *image = nullptr;
    return 0;
}

extern "C" int tau_generation_decode(void*, const void* query, const void* key,
    const void* value, const int* page_ids, const unsigned* live, void* output,
    unsigned* counters, void* scratch, int heads, int kv_heads, int capacity,
    int sm_count, void* stream) {
    if (!query || !key || !value || !page_ids || !live || !output ||
        !counters || !scratch || kv_heads < 1 || kv_heads > 4 ||
        heads != kv_heads * int(headGrpSize) || capacity < int(tokensPerPage) ||
        capacity % tokensPerPage || capacity > 262144 || sm_count < 1 || sm_count > 256)
        return cudaErrorInvalidValue;

    // RTX dense numerical qualification selected at most four partials per
    // KV head. XQA derives the split count from the supplied CTA budget.
    if constexpr (TAU_GENERATION_ARCH == 120 && headGrpSize == 4) {
        sm_count = std::min(sm_count, kv_heads * 4);
    }
    try {
        launchMHAFlashInfer(sm_count, kv_heads, 0, 1.f, nullptr,
            static_cast<OutputHead*>(output), static_cast<const InputHead*>(query),
            nullptr, static_cast<GMemCacheHead*>(const_cast<void*>(key)),
            static_cast<GMemCacheHead*>(const_cast<void*>(value)), page_ids, capacity,
            live, 1, 1.f, nullptr, counters, scratch, false,
            tokensPerPage * validElemsPerHead, validElemsPerHead,
            uint64_t(capacity) * validElemsPerHead, static_cast<cudaStream_t>(stream));
        return cudaGetLastError();
    } catch (const std::exception& error) {
        last_error = error.what();
        return -1;
    }
}
