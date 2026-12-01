#pragma once
#include <stddef.h>

// Batch-one paged prefill reserve a contiguous pool of HND pages. Logical page
// indices are also physical page indices, so native decode needs no lookup.
namespace tau_attention_pages {
constexpr int page_tokens = 64;

__device__ __forceinline__ size_t index(int token, int head, int heads, int dim) {
    return ((size_t(token / page_tokens) * heads + head) * page_tokens
        + token % page_tokens) * dim;
}
}
