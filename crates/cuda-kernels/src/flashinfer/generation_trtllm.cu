// Tau binds the pinned TRT-LLM GEN single/split cubins with their vendor
// parameters. The decode cache has physical [page, KV head, token, D] layout.
#include <cuda.h>
#include <cuda_runtime.h>
#include <flashInferMetaInfo.h>
#include <openssl/sha.h>

#include <algorithm>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {
constexpr int width = 256;
constexpr int page = 64;
using Meta = tensorrt_llm::kernels::TllmGenFmhaKernelMetaInfo;
thread_local std::string last_error;

// Retains the CUDA module and its matching parameters for decode plans in one
// CUDA context. Plans choose the split image from physical reservation size.
struct Image {
    CUmodule module;
    CUfunction function;
    const Meta* metadata;
};

// Owns both vendor specializations for one model context. Prepared kernels
// capture their function directly, and they remain resident for process life.
struct Images {
    Image single;
    Image split;
};

void check(CUresult code) {
    if (code != CUDA_SUCCESS) {
        const char* detail = nullptr;
        cuGetErrorString(code, &detail);
        throw std::runtime_error(detail ? detail : "CUDA driver error");
    }
}

const Meta& metadata(bool split) {
    for (const auto& image : tensorrt_llm::kernels::sTllmGenFmhaKernelMetaInfos) {
        if ((image.mMultiCtasKvMode != 0) == split) return image;
    }
    throw std::runtime_error("missing pinned TRT-LLM generation metadata");
}

Image load_image(const char* directory, const Meta& meta) {
    std::string path = std::string(directory) + "/" + meta.mFuncName + ".cubin";
    std::ifstream file(path, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(file)), {});
    unsigned char digest[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size(), digest);
    constexpr char hex[] = "0123456789abcdef";
    std::string hash;
    for (auto byte : digest) {
        hash += hex[byte >> 4];
        hash += hex[byte & 15];
    }
    if (!file || hash != meta.sha256) {
        throw std::runtime_error("missing or mismatched TRT-LLM generation image " + path);
    }
    Image image{nullptr, nullptr, &meta};
    check(cuModuleLoadData(&image.module, bytes.data()));
    try {
        check(cuModuleGetFunction(&image.function, image.module, meta.mFuncName));
        check(cuFuncSetAttribute(image.function,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, meta.mSharedMemBytes));
    } catch (...) {
        cuModuleUnload(image.module);
        throw;
    }
    return image;
}
}

extern "C" unsigned tau_generation_abi() { return 1; }
extern "C" unsigned tau_generation_arch() { return TAU_GENERATION_ARCH; }
extern "C" unsigned tau_generation_head_group() { return HEAD_GRP_SIZE; }
extern "C" const char* tau_generation_error() { return last_error.c_str(); }

extern "C" int tau_generation_init(const char* directory, void** image) {
    try {
        CUcontext context = nullptr;
        check(cuCtxGetCurrent(&context));
        if (!context) throw std::runtime_error("CUDA context is not bound");
        unsigned long long id;
        check(cuCtxGetId(context, &id));
        static std::mutex lock;
        static std::map<unsigned long long, Images> cache;
        std::lock_guard<std::mutex> guard(lock);
        auto it = cache.find(id);
        if (it == cache.end()) {
            auto single = load_image(directory, metadata(false));
            try {
                auto split = load_image(directory, metadata(true));
                it = cache.emplace(id, Images{single, split}).first;
            } catch (...) {
                cuModuleUnload(single.module);
                throw;
            }
        }
        *image = &it->second;
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return -1;
    }
}

extern "C" int tau_generation_decode(void* images, const void* query, const void* key,
    const void* value, const int* page_ids, const int* live, void* output,
    int* counters, void* scratch, int heads, int kv_heads, int capacity,
    int sm_count, void* stream) {
    if (!images || !query || !key || !value || !page_ids || !live || !output ||
        !counters || !scratch || kv_heads < 1 || kv_heads > 4 ||
        heads != HEAD_GRP_SIZE * kv_heads || capacity < page || capacity % page ||
        capacity > 262144 || sm_count < 1 || sm_count > 256)
        return cudaErrorInvalidValue;
    try {
        const auto& loaded = *static_cast<const Images*>(images);
        // Capture fixes the cluster geometry by reservation. The image reads
        // the live length each replay and masks unused pages and tail tokens.
        int step = loaded.split.metadata->mStepKv;
        int splits = std::min({8, std::max(1, sm_count / kv_heads),
                              (capacity + 2 * step - 1) / (2 * step)});
        const auto& image = splits == 1 ? loaded.single : loaded.split;
        TllmGenFmhaRunnerParams p{};
        p.qPtr = query;
        p.kPtr = key;
        p.vPtr = value;
        p.oPtr = output;
        p.kvPageIdxPtr = page_ids;
        p.seqLensKvPtr = live;
        p.mHeadDimQk = p.mHeadDimV = width;
        p.mNumHeadsQ = heads;
        p.mNumHeadsKv = kv_heads;
        p.mNumHeadsQPerKv = HEAD_GRP_SIZE;
        p.mBatchSize = 1;
        p.mMaxSeqLenQ = p.mSumOfSeqLensQ = 1;
        p.mMaxSeqLenKv = p.mSumOfSeqLensKv = capacity;
        p.mNumPagesInMemPool = p.mMaxNumPagesPerSeqKv = capacity / page;
        p.mNumTokensPerPage = page;
        p.mQkvLayout = QkvLayout::PagedKv;
        p.mKernelType = FmhaKernelType::SwapsMmaAbForGeneration;
        p.mTileScheduler = TileScheduler::Static;
        p.mMaskType = TrtllmGenAttentionMaskType::Causal;
        p.mMultiCtasKvMode = splits != 1;
        p.mUsesSharedPagedKvIdx = true;
        p.mLeftSlidingWindow = -1;
        p.mRightSlidingWindow = -1;
        p.qStrideTokens = heads * width;
        p.qStrideHeads = width;
        p.kStrideKeysValues = p.vStrideKeysValues = width;
        p.kStrideHeads = p.vStrideHeads = page * width;
        p.kStrideBatch = p.vStrideBatch = kv_heads * page * width;
        p.scaleSoftmaxLog2 = 1.4426950408889634f / 16.f;
        p.outputScale = 1.f;
        p.mScaleSfKv = 1.f;
        p.mMultiProcessorCount = sm_count;
        p.multiCtasKvCounterPtr = counters;
        p.multiCtasKvScratchPtr = scratch;
        auto params = KernelParams::setKernelParams(p, *image.metadata, 1, splits, 0);
        void* args[] = {&params};
        CUlaunchAttribute cluster{};
        cluster.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
        cluster.value.clusterDim.x = splits;
        cluster.value.clusterDim.y = cluster.value.clusterDim.z = 1;
        CUlaunchConfig config{};
        config.gridDimX = splits;
        config.gridDimY = kv_heads;
        config.gridDimZ = 1;
        config.blockDimX = image.metadata->mThreadsPerCTA;
        config.blockDimY = config.blockDimZ = 1;
        config.sharedMemBytes = image.metadata->mSharedMemBytes;
        config.hStream = static_cast<CUstream>(stream);
        config.attrs = &cluster;
        config.numAttrs = 1;
        return cuLaunchKernelEx(&config, image.function, args, nullptr);
    } catch (const std::exception& error) {
        last_error = error.what();
        return -1;
    }
}
