// Tau's BF16 context boundary. The build supplies the pinned upstream
// launcher headers and, on data-center Blackwell, one exact cubin.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>

#if TAU_FMHA_ARCH == 100 || TAU_FMHA_ARCH == 103
#include <flashInferMetaInfo.h>
#include <openssl/sha.h>

#include <fstream>
#include <iterator>
#include <mutex>
#include <unordered_map>
#elif TAU_FMHA_ARCH == 90
#include <flashinfer/attention/hopper/default_params.cuh>
#include <flashinfer/attention/hopper/prefill_sm90.cuh>
#include <flashinfer/attention/hopper/variants.cuh>
#else
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/prefill.cuh>
using flashinfer::DefaultAttention;
#endif

namespace {
constexpr int width = 256;
constexpr int kv_heads = 4;
constexpr int page = 64;
constexpr float scale = 1.f / 16;
constexpr bool paged = TAU_FMHA_ARCH == 100 || TAU_FMHA_ARCH == 103;
constexpr bool stages_operands = paged || TAU_FMHA_ARCH == 90;
using Bf = __nv_bfloat16;
thread_local std::string last_error;

// Identifies the live spans and head strides of Tau's retained BF16 views.
// The host launcher uses the same descriptor to size its capture workspace.
struct Span {
    int heads, rows, live;
    int qs, ks, vs;
};

bool valid(int heads, int rows, int live) {
    return (heads == 16 || heads == 24) && rows >= 512 && rows <= 2048
        && live >= rows && live <= 4096 && rows % page == 0 && live % page == 0;
}

#if TAU_FMHA_ARCH == 90 || TAU_FMHA_ARCH == 100 || TAU_FMHA_ARCH == 103
// Packs the span from Tau's head-major cache into the vendor operand layout.
// The plan retains the backing workspace until the graph is destroyed.
__global__ void stage_context(const uint4* q, const uint4* k, const uint4* v,
    uint4* packed, Span span) {
    constexpr int values = sizeof(uint4) / sizeof(Bf);
    constexpr int vectors = width / values;
    int q_vectors = span.rows * span.heads * vectors;
    int kv_vectors = span.live * kv_heads * vectors;
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (paged) {
        auto* meta = reinterpret_cast<int*>(packed + q_vectors + 2 * kv_vectors);
        int pages = span.live / page;
        if (id < pages) meta[id] = id;
        if (id == 0) {
            meta[pages] = span.live;
            meta[pages + 1] = 0;
            meta[pages + 2] = span.rows;
            meta[pages + 3] = 0;
            meta[pages + 4] = span.live;
        }
    }
    if (id < q_vectors) {
        int head = id / vectors % span.heads;
        int token = id / (span.heads * vectors);
        packed[id] = q[head * (span.qs / values) + token * vectors + id % vectors];
        return;
    }
    int i = id - q_vectors;
    if (i >= 2 * kv_vectors) return;
    bool value = i >= kv_vectors;
    int row = i % kv_vectors / vectors;
    int head, token;
    if constexpr (paged) {
        head = row / page % kv_heads;
        token = row / (page * kv_heads) * page + row % page;
    } else {
        head = row % kv_heads;
        token = row / kv_heads;
    }
    auto* operand = value ? v : k;
    int stride = (value ? span.vs : span.ks) / values;
    packed[id] = operand[head * stride + token * vectors + i % vectors];
}
#endif

#if TAU_FMHA_ARCH == 100 || TAU_FMHA_ARCH == 103
using Meta = tensorrt_llm::kernels::TllmGenFmhaKernelMetaInfo;

#if TAU_FMHA_ARCH == 100
constexpr char symbol[] =
    "fmhaSm100aKernel_QkvBfloat16OBfloat16H256PagedKvCausalP64VarSeqQ128Kv128PersistentContext";
#else
constexpr char symbol[] =
    "fmhaSm103aKernel_QkvBfloat16OBfloat16H256PagedKvCausalP64VarSeqQ128Kv128PersistentContext";
#endif

const Meta& selected_image() {
    for (const auto& image : tensorrt_llm::kernels::sTllmGenFmhaKernelMetaInfos) {
        if (std::strcmp(symbol, image.mFuncName) == 0) return image;
    }
    throw std::runtime_error("the pinned FMHA metadata lacks the configured image");
}

void driver_check(CUresult result) {
    if (result != CUDA_SUCCESS) {
        const char* message = nullptr;
        cuGetErrorString(result, &message);
        throw std::runtime_error(message ? message : "CUDA driver error");
    }
}

// Keeps the already loaded image owned by its CUDA context. Cursors in prepared
// programs use the function handle directly, including during graph capture.
CUfunction load_image(const char* path) {
    static std::mutex lock;
    static std::unordered_map<unsigned long long, CUfunction> functions;
    std::lock_guard<std::mutex> guard(lock);
    CUcontext context;
    driver_check(cuCtxGetCurrent(&context));
    if (!context) throw std::runtime_error("the CUDA context is not bound");
    unsigned long long context_id;
    driver_check(cuCtxGetId(context, &context_id));
    if (auto it = functions.find(context_id); it != functions.end()) return it->second;
    std::ifstream file(std::string(path) + "/" + symbol + ".cubin", std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(file)), {});
    unsigned char digest[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size(), digest);
    constexpr char hex[] = "0123456789abcdef";
    std::string hash;
    for (auto byte : digest) {
        hash += hex[byte >> 4];
        hash += hex[byte & 15];
    }
    const auto& image = selected_image();
    if (hash != image.sha256)
        throw std::runtime_error("missing or mismatched FlashInfer FMHA cubin");
    CUmodule module = nullptr;
    driver_check(cuModuleLoadData(&module, bytes.data()));
    try {
        CUfunction function = nullptr;
        driver_check(cuModuleGetFunction(&function, module, symbol));
        driver_check(cuFuncSetAttribute(function,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, image.mSharedMemBytes));
        functions.emplace(context_id, function);
        return function;
    } catch (...) {
        cuModuleUnload(module);
        throw;
    }
}

// Describes one retained BF16 paged context launch. Dense prefill supplies
// packed workspace views for the explicit legacy context path. The paged
// path points directly at the pages it just appended.
// The prepared program keeps the Q/K/V allocations and metadata live on `stream`.
struct PagedContext {
    const void *query, *key, *value;
    void* output;
    int* indices;
    int* sequence_length;
    int* query_offsets;
    int* kv_offsets;
    int heads, kv_heads, rows, live;
};

int launch_paged(void* image, const PagedContext& context, void* workspace, cudaStream_t stream) {
    const auto& meta = selected_image();
    const int pages = 1 + (context.live - 1) / page;
    TllmGenFmhaRunnerParams p{};
    p.qPtr = const_cast<void*>(context.query);
    p.kPtr = const_cast<void*>(context.key);
    p.vPtr = const_cast<void*>(context.value);
    p.oPtr = context.output;
    p.kvPageIdxPtr = context.indices;
    p.seqLensKvPtr = context.sequence_length;
    p.cumSeqLensQPtr = context.query_offsets;
    p.cumSeqLensKvPtr = context.kv_offsets;
    p.mHeadDimQk = p.mHeadDimV = width;
    p.mNumHeadsQ = context.heads;
    p.mNumHeadsKv = context.kv_heads;
    p.mNumHeadsQPerKv = context.heads / context.kv_heads;
    p.mBatchSize = 1;
    p.mMaxSeqLenQ = p.mSumOfSeqLensQ = context.rows;
    p.mMaxSeqLenKv = p.mSumOfSeqLensKv = context.live;
    p.mNumPagesInMemPool = p.mMaxNumPagesPerSeqKv = pages;
    p.mNumTokensPerPage = page;
    p.mQkvLayout = QkvLayout::PagedKv;
    p.mKernelType = FmhaKernelType::Context;
    p.mTileScheduler = TileScheduler::Persistent;
    p.mMaskType = TrtllmGenAttentionMaskType::Causal;
    p.mUsesSharedPagedKvIdx = true;
    p.mLeftSlidingWindow = -1;
    p.mRightSlidingWindow = -1;
    p.mChunkedAttentionSize = 0;
    p.qStrideTokens = context.heads * width;
    p.qStrideHeads = width;
    p.kStrideKeysValues = p.vStrideKeysValues = width;
    p.kStrideHeads = p.vStrideHeads = page * width;
    p.kStrideBatch = p.vStrideBatch = context.kv_heads * page * width;
    p.scaleSoftmaxLog2 = scale * 1.4426950408889634f;
    p.outputScale = 1.f;
    p.mScaleSfKv = 1.f;
    CUdevice device;
    driver_check(cuCtxGetDevice(&device));
    driver_check(cuDeviceGetAttribute(&p.mMultiProcessorCount,
        CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device));
    // The context image does not use split results. The parameter builder still
    // forms the partial-output pointer from this valid workspace allocation.
    p.multiCtasKvScratchPtr = workspace;
    int q_tiles = (context.rows + meta.mStepQ - 1) / meta.mStepQ;
    auto params = KernelParams::setKernelParams(p, meta, q_tiles, 1, 0);
    void* args[] = {&params};
    CUlaunchAttribute cluster{};
    cluster.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    cluster.value.clusterDim.x = cluster.value.clusterDim.y = cluster.value.clusterDim.z = 1;
    CUlaunchConfig config{};
    config.gridDimX = q_tiles;
    config.gridDimY = context.heads;
    config.gridDimZ = 1;
    config.blockDimX = meta.mThreadsPerCTA;
    config.blockDimY = config.blockDimZ = 1;
    config.sharedMemBytes = meta.mSharedMemBytes;
    config.hStream = stream;
    config.attrs = &cluster;
    config.numAttrs = 1;
    return cuLaunchKernelEx(&config, static_cast<CUfunction>(image), args, nullptr);
}
#endif
}  // namespace

extern "C" unsigned tau_flashinfer_attention_abi() { return 1; }
extern "C" unsigned tau_flashinfer_attention_arch() { return TAU_FMHA_ARCH; }
extern "C" const char* tau_flashinfer_attention_error() { return last_error.c_str(); }

extern "C" size_t tau_flashinfer_attention_workspace(int heads, int rows, int live) {
    if (!valid(heads, rows, live) || !stages_operands) return 0;
    return (size_t(rows) * heads + size_t(live) * kv_heads * 2) * sizeof(Bf) * width
        + (paged ? (live / page + 5) * sizeof(int) : 0);
}

extern "C" int tau_flashinfer_attention_init(const char* directory, void** image) {
    try {
#if TAU_FMHA_ARCH == 100 || TAU_FMHA_ARCH == 103
        *image = load_image(directory);
#else
        *image = nullptr;
#endif
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return -1;
    }
}

extern "C" int tau_flashinfer_attention_launch(void* image, const void* query,
    const void* key, const void* value, void* output, void* workspace, int heads,
    int rows, int live, int qs, int ks, int vs, void* cuda_stream) {
    if (!valid(heads, rows, live) || (stages_operands && !workspace)) {
        last_error = "unsupported FlashInfer BF16 context shape or workspace";
        return -1;
    }
    try {
        auto stream = static_cast<cudaStream_t>(cuda_stream);
        auto* out = static_cast<Bf*>(output);
#if TAU_FMHA_ARCH == 90 || TAU_FMHA_ARCH == 100 || TAU_FMHA_ARCH == 103
        auto* scratch = static_cast<Bf*>(workspace);
        int vectors = (rows * heads + live * kv_heads * 2) * width * sizeof(Bf) / sizeof(uint4);
        stage_context<<<(vectors + 255) / 256, 256, 0, stream>>>(
            static_cast<const uint4*>(query), static_cast<const uint4*>(key),
            static_cast<const uint4*>(value), static_cast<uint4*>(workspace),
            Span{heads, rows, live, qs, ks, vs});
        if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
#endif
#if TAU_FMHA_ARCH == 100 || TAU_FMHA_ARCH == 103
            auto* packed_key = scratch + size_t(rows) * heads * width;
        auto* packed_value = packed_key + size_t(live) * kv_heads * width;
        auto* indices = reinterpret_cast<int*>(packed_value + size_t(live) * kv_heads * width);
        const int pages = live / page;
        return launch_paged(image, PagedContext{scratch, packed_key, packed_value, out,
            indices, indices + pages, indices + pages + 1, indices + pages + 3,
            heads, kv_heads, rows, live}, scratch, stream);
#elif TAU_FMHA_ARCH == 90
        using Element = cutlass::bfloat16_t;
        flashinfer::SinglePrefillParams<Element, Element, Element> p{};
        p.q_ptr = reinterpret_cast<Element*>(scratch);
        p.k_ptr = p.q_ptr + size_t(rows) * heads * width;
        p.v_ptr = p.k_ptr + size_t(live) * kv_heads * width;
        p.o_ptr = reinterpret_cast<Element*>(out);
        p.additional_params.sm_scale = scale;
        p.q_stride_h = p.k_stride_h = p.v_stride_h = p.o_stride_h = width;
        p.q_stride_n = p.o_stride_n = width * heads;
        p.k_stride_n = p.v_stride_n = width * kv_heads;
        p.qo_len = rows;
        p.kv_len = live;
        p.num_qo_heads = heads;
        p.num_kv_heads = kv_heads;
        p.group_size = heads / kv_heads;
        p.window_left = -1;
        p.causal = true;
        return flashinfer::SinglePrefillWithKVCacheDispatched<width, width,
            flashinfer::MaskMode::kCausal, false, flashinfer::DefaultAttention<false>>(p, stream);
#else
        flashinfer::SinglePrefillParams<Bf, Bf, Bf> p(
            static_cast<Bf*>(const_cast<void*>(query)), static_cast<Bf*>(const_cast<void*>(key)),
            static_cast<Bf*>(const_cast<void*>(value)), nullptr, out, nullptr, nullptr,
            heads, kv_heads, rows, live, width, qs, width, ks, width, -1, 0, scale, 1, 1);
        p.v_stride_h = vs;
        return flashinfer::SinglePrefillWithKVCacheDispatched<width, width,
            flashinfer::PosEncodingMode::kNone, false, flashinfer::MaskMode::kCausal, false,
            DefaultAttention<false, false, false, false>>(p, nullptr, stream);
#endif
    } catch (const std::exception& error) {
        last_error = error.what();
        return -1;
    }
}

#if TAU_FMHA_ARCH == 100 || TAU_FMHA_ARCH == 103
// Sizes the host parameter builder's partial-statistics region for this image.
extern "C" int tau_flashinfer_attention_paged_workspace(int rows, int query_heads, size_t* bytes) {
    if (!bytes || rows <= 0 || rows > 2048 || (query_heads != 16 && query_heads != 24))
        return cudaErrorInvalidValue;
    try {
        CUdevice device;
        int sms;
        driver_check(cuCtxGetDevice(&device));
        driver_check(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device));
        int step = selected_image().mStepQ;
        int tiles = (rows + step - 1) / step;
        *bytes = size_t(std::max(sms, tiles * query_heads)) * step * sizeof(float2);
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return -1;
    }
}

// Uses the retained HND pages and device metadata prepared for this span.
extern "C" int tau_flashinfer_attention_paged(void* image, const void* query,
    const void* key, const void* value, const int* metadata, void* output,
    void* workspace, int rows, int live, int query_heads, int kv_heads, void* stream) {
    if (!image || !query || !key || !value || !metadata || !output || !workspace ||
        rows <= 0 || rows > 2048 || live < rows ||
        !((query_heads == 16 && kv_heads == 2) || ((query_heads == 16 || query_heads == 24) && kv_heads == 4)))
        return cudaErrorInvalidValue;
    auto* data = const_cast<int*>(metadata);
    try {
        // KV page indptr, last page length, Q lengths, KV lengths, page IDs.
        return launch_paged(image, PagedContext{query, key, value, output,
            data + 7, data + 6, data + 3, data + 5, query_heads, kv_heads, rows, live},
            workspace, static_cast<cudaStream_t>(stream));
    } catch (const std::exception& error) {
        last_error = error.what();
        return -1;
    }
}
#endif
