// Tau-owned preparation and state publication for the optional BF16 GDN
// backend. The versioned host launch callback comes from Tau's Rust loader.
#include <cstdint>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "gdn_prefill_projected.cuh"

namespace {
using Bf = __nv_bfloat16;
constexpr int InputHeads = 16, Width = 128;
using Launch = int (*)(void*, void*, void*, void*, void*, void*, void*, void*, void*, void*,
                      float, void*, int, int, int);
constexpr int MapCapacitySms = 256;
constexpr int AdapterThreads = 256;
constexpr int DataBlocks = 512;
constexpr int TransposeTile = 32;
constexpr int TilesPerDimension = Width / TransposeTile;
constexpr int TilesPerHead = TilesPerDimension * TilesPerDimension;
constexpr float QueryScale = tau_gdn_prefill::ProjectedQueryScale;
constexpr float QueryUnscale = 0x1.6a09e6p+3f;
static_assert(Width == 128);
static_assert(AdapterThreads % TransposeTile == 0);

// The Tau graph program owns this transient region for one recurrence. The
// producer writes the operand views and incoming V,K state. The backend
// writes BF16 readout and outgoing V,K state. Publication converts these
// into Tau's FP32 readout and K,V state on the same stream.
template <int Tokens, int Heads, bool Blackwell>
struct alignas(128) Workspace {
    static_assert(Heads % InputHeads == 0);
    static_assert(Tokens == 256 || Tokens == 2048);
    static constexpr int Capacity = Tokens;
    static constexpr int ValueHeads = Heads;
    static constexpr bool IsBlackwell = Blackwell;
    using SequenceLength = std::conditional_t<Blackwell, int32_t, int64_t>;
    static constexpr int MapBytesPerSm = Blackwell ? 4 * 128 : 128;
    static constexpr int GroupedElements = Tokens * InputHeads * Width;
    static constexpr int ValueElements = Tokens * Heads * Width;
    static constexpr int StateElements = Heads * Width * Width;
    static constexpr int GateElements = Tokens * Heads;
    Bf q[GroupedElements];
    Bf k[GroupedElements];
    Bf v[ValueElements];
    Bf output[ValueElements];
    float alpha[GateElements];
    float beta[GateElements];
    float initial_vk[StateElements];
    float final_vk[StateElements];
    SequenceLength lengths[2];
    alignas(128) uint8_t tensor_maps[MapBytesPerSm * MapCapacitySms];
};

// The existing Tau scratch ABI guarantees 32-byte alignment. Allow headroom
// for the stricter 128-byte tensor-map alignment inside that allocation.
template <int Tokens, int Heads, bool Blackwell>
static Workspace<Tokens, Heads, Blackwell>* align_workspace(void* scratch) {
    const auto address = reinterpret_cast<uintptr_t>(scratch);
    const auto padding = alignof(Workspace<Tokens, Heads, Blackwell>) - 1;
    return reinterpret_cast<Workspace<Tokens, Heads, Blackwell>*>((address + padding) & ~padding);
}

// Every state block moves one square tile between distinct buffers. Shared
// staging gives both sides coalesced accesses across the transpose and avoids
// perturbing any FP32 state bits.
template <int Threads = AdapterThreads>
__device__ __forceinline__ void transpose_state_tile(
    const float* source, float* destination, int block) {
    static_assert(Threads % TransposeTile == 0);
    constexpr int StripRows = Threads / TransposeTile;
    __shared__ float tile[TransposeTile][TransposeTile + 1];
    const int lane = threadIdx.x % TransposeTile;
    const int strip = threadIdx.x / TransposeTile;
    const int matrix = block / TilesPerHead;
    const int tile_x = block % TilesPerDimension * TransposeTile;
    const int tile_y = block % TilesPerHead / TilesPerDimension * TransposeTile;
    const int base = matrix * Width * Width;
    for (int row = strip; row < TransposeTile; row += StripRows) {
        tile[row][lane] = source[base + (tile_y + row) * Width + tile_x + lane];
    }
    __syncthreads();
    for (int row = strip; row < TransposeTile; row += StripRows) {
        destination[base + (tile_x + row) * Width + tile_y + lane] = tile[lane][row];
    }
}

// Filter and normalize projected BF16 inputs in the selected chunk,
// then publish grouped BF16 Q/K, BF16 V and FP32 gates directly. Tail CTAs
// transpose the persistent FP32 state as part of the same input launch.
template <int Tokens, int Heads, bool Blackwell>
__global__ void flashinfer_prepare_gdn_direct(
    const Bf* input, const Bf* history, const Bf* weight, const float* alpha,
    const Bf* beta, const float* initial, Workspace<Tokens, Heads, Blackwell>* workspace,
    long long token_stride, int round_normalized, int active_tokens) {
    const int tokens = active_tokens;
    const int operand_blocks = tokens * InputHeads;
    if (blockIdx.x >= operand_blocks) {
        transpose_state_tile<Width>(initial, workspace->initial_vk,
                                     blockIdx.x - operand_blocks);
        return;
    }

    const int row = threadIdx.x;
    const int token = blockIdx.x % tokens;
    const int key_head = blockIdx.x / tokens;
    float query = tau_gdn_prefill::projected_activation<true>(
        input, history, weight, key_head * Width + row, token, token_stride);
    float key = tau_gdn_prefill::projected_activation<true>(
        input, history, weight, (InputHeads + key_head) * Width + row, token,
        token_stride);
    tau_gdn_prefill::normalize_projected_pair(query, key, round_normalized);

    const int grouped = (token * InputHeads + key_head) * Width + row;
    // Match the two FP32 roundings of the qualified prefill boundary before
    // converting to the backend's unscaled BF16 query.
    const float scaled_query = __fmul_rn(query, QueryScale);
    workspace->q[grouped] = __float2bfloat16_rn(__fmul_rn(scaled_query, QueryUnscale));
    workspace->k[grouped] = __float2bfloat16_rn(key);

    for (int rank = 0; rank < Heads / InputHeads; ++rank) {
        const int head = key_head * (Heads / InputHeads) + rank;
        const int gate = token * Heads + head;
        const float value = tau_gdn_prefill::projected_activation<true>(
            input, history, weight, (2 * InputHeads + head) * Width + row, token,
            token_stride);
        workspace->v[gate * Width + row] = __float2bfloat16_rn(value);
        if (row == 0) {
            workspace->alpha[gate] = alpha[gate];
            workspace->beta[gate] = __bfloat162float(beta[gate]);
        }
    }
    if (blockIdx.x == 0 && row == 0) {
        workspace->lengths[0] = 0;
        workspace->lengths[1] = tokens;
    }
}

// The prepared Tau program expects FP32 readout and K,V state. Publish them
// into its retained output buffers after the copied kernel has completed.
template <int Tokens, int Heads, bool Blackwell>
__global__ void flashinfer_unpack_gdn(
    const Workspace<Tokens, Heads, Blackwell>* workspace, float* output, float* final_state, int active_tokens) {
    if (blockIdx.x >= DataBlocks) {
        transpose_state_tile(workspace->final_vk, final_state, blockIdx.x - DataBlocks);
        return;
    }
    for (int index = blockIdx.x * AdapterThreads + threadIdx.x;
         index < active_tokens * Heads * Width;
         index += DataBlocks * AdapterThreads) {
        output[index] = __bfloat162float(workspace->output[index]);
    }
}

// Verify the library profile against the device before enqueuing any writes.
static cudaError_t resolve_device(int arch, int heads, int& device, int& multiprocessors) {
    int major = 0;
    int minor = 0;
    multiprocessors = 0;
    if (auto error = cudaGetDevice(&device); error != cudaSuccess) {
        return error;
    }
    if (auto error = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
        error != cudaSuccess) {
        return error;
    }
    if (auto error = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
        error != cudaSuccess) {
        return error;
    }
    if (major * 10 + minor == arch) {
        int count = 0;
        if (auto error = cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device);
            error != cudaSuccess) {
            return error;
        }
        if (count >= heads && count <= MapCapacitySms) {
            multiprocessors = count;
        }
    }
    return cudaSuccess;
}

// The producer stages the entire incoming state before in-place publication.
template <int Tokens, int Heads, bool Blackwell>
static int launch_core_and_unpack(
    Launch launch, Workspace<Tokens, Heads, Blackwell>* workspace, float* output, float* final_state, int device,
    int multiprocessors, cudaStream_t stream, int active_tokens, int extra_tensor_maps) {
    const int status = launch(
        workspace->q, workspace->k, workspace->v, workspace->output,
        workspace->alpha, workspace->beta, workspace->final_vk,
        workspace->initial_vk, workspace->tensor_maps, workspace->lengths,
        QueryScale, stream, device, multiprocessors * (Workspace<Tokens, Heads, Blackwell>::MapBytesPerSm + 128 * extra_tensor_maps), active_tokens);
    if (status != 0) {
        return status;
    }
    flashinfer_unpack_gdn<Tokens, Heads, Blackwell>
        <<<DataBlocks + Heads * TilesPerHead, AdapterThreads, 0, stream>>>(
        workspace, output, final_state, active_tokens);
    return cudaPeekAtLastError();
}

// Prepared prefill callers supply token-major BF16 projections, original gate
// tensors and the persistent K,V state. Initial and final state may alias.
template <int Tokens, int Heads, bool Blackwell>
static int launch_direct(
    Launch launch, const void* input, const void* history, const void* weight, const float* alpha,
    const void* beta, const float* initial, float* output, float* final_state,
    void* scratch, long long token_stride, int round_normalized, void* stream, int arch, int required_sms, int active_tokens, int extra_tensor_maps) {
    constexpr int Channels = (InputHeads * 2 + Heads) * Width;
    const auto aligned = [](const void* pointer, size_t alignment) {
        return pointer && reinterpret_cast<uintptr_t>(pointer) % alignment == 0;
    };
    if (active_tokens < 2 || active_tokens > Tokens || !aligned(input, alignof(Bf)) || !aligned(history, alignof(Bf))
        || !aligned(weight, alignof(Bf)) || !aligned(alpha, alignof(float))
        || !aligned(beta, alignof(Bf)) || !aligned(initial, 32)
        || !aligned(output, 32) || !aligned(final_state, 32) || !aligned(scratch, 32)
        || !stream || output == initial || output == final_state
        || token_stride < Channels || token_stride > (INT64_MAX - Channels) / (active_tokens - 1)
        || (round_normalized != 0 && round_normalized != 1)) {
        return cudaErrorInvalidValue;
    }
    int device = 0;
    int multiprocessors = 0;
    if (auto error = resolve_device(arch, Heads, device, multiprocessors);
        error != cudaSuccess) {
        return error;
    }
    if (multiprocessors == 0 || (required_sms != 0 && multiprocessors != required_sms)) {
        return cudaErrorNotSupported;
    }
    auto* workspace = align_workspace<Tokens, Heads, Blackwell>(scratch);
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    flashinfer_prepare_gdn_direct<Tokens, Heads, Blackwell>
        <<<active_tokens * InputHeads + Heads * TilesPerHead, Width, 0, cuda_stream>>>(
            static_cast<const Bf*>(input), static_cast<const Bf*>(history),
            static_cast<const Bf*>(weight), alpha, static_cast<const Bf*>(beta), initial,
            workspace, token_stride, round_normalized, active_tokens);
    if (auto error = cudaPeekAtLastError(); error != cudaSuccess) {
        return error;
    }
    return launch_core_and_unpack(
        launch, workspace, output, final_state, device, multiprocessors, cuda_stream, active_tokens, extra_tensor_maps);
}

// Sizing and enqueue select the same capacity class and ABI layout.
template <int Tokens, typename Select>
static auto select_workspace(int arch, int heads, Select select) {
    if (arch == 100 || arch == 103) {
        if (heads == 32) return select(static_cast<Workspace<Tokens, 32, true>*>(nullptr));
        if (heads == 48) return select(static_cast<Workspace<Tokens, 48, true>*>(nullptr));
    }
    if ((arch == 90 || arch == 120) && heads == 32)
        return select(static_cast<Workspace<Tokens, 32, false>*>(nullptr));
    if (arch == 90 && heads == 48)
        return select(static_cast<Workspace<Tokens, 48, false>*>(nullptr));
    return select(nullptr);
}
} // namespace

extern "C" size_t tau_flashinfer_gdn_workspace_bytes(int heads, int tokens, int arch, int extra_tensor_maps) {
    if (tokens < 2 || tokens > 2048) return 0;
    const auto size = [extra_tensor_maps](auto* workspace) -> size_t {
        // The SM120 ABI 3 launcher uses two extra tail-load maps per SM.
        return sizeof(*workspace) + alignof(std::remove_pointer_t<decltype(workspace)>) - 1
            + extra_tensor_maps * 128 * MapCapacitySms;
    };
    // Unsupported profiles return zero without forming an operand layout.
    const auto size_or_zero = [&](auto workspace) -> size_t {
        if constexpr (std::is_null_pointer_v<decltype(workspace)>) return 0;
        else return size(workspace);
    };
    return tokens <= 256 ? select_workspace<256>(arch, heads, size_or_zero)
                         : select_workspace<2048>(arch, heads, size_or_zero);
}

extern "C" int tau_launch_gdn_flashinfer_span(
    Launch launch, const void* input, const void* history, const void* weight,
    const float* alpha, const void* beta, const float* initial, float* output,
    float* final_state, void* scratch, long long token_stride, int round_normalized,
    void* stream, int arch, int heads, int tokens, int required_sms, int extra_tensor_maps) {
    if (!launch || tokens < 2 || tokens > 2048) return cudaErrorInvalidValue;
    const bool blackwell = arch == 100 || arch == 103;
    if (blackwell != (required_sms > 0)) return cudaErrorInvalidValue;
    const auto enqueue = [&](auto workspace) -> int {
        if constexpr (std::is_null_pointer_v<decltype(workspace)>) {
            return cudaErrorNotSupported;
        } else {
            using Layout = std::remove_pointer_t<decltype(workspace)>;
            return launch_direct<Layout::Capacity, Layout::ValueHeads, Layout::IsBlackwell>(
                launch, input, history, weight, alpha, beta, initial, output, final_state,
                scratch, token_stride, round_normalized, stream, arch, required_sms, tokens, extra_tensor_maps);
        }
    };
    return tokens <= 256 ? select_workspace<256>(arch, heads, enqueue)
                         : select_workspace<2048>(arch, heads, enqueue);
}
