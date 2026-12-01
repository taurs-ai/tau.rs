// Experimental Tau binding to FlashInfer 0.7.6. CUDA tensors, scratch and stream
// are borrowed from Tau. The bundle owns host dispatch and its loaded cubins.
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/module.h>
#include <dlfcn.h>
#include <openssl/sha.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>

#ifndef TAU_MOE_ARCH
#error TAU_MOE_ARCH must match the FlashInfer module build
#endif

namespace ffi = tvm::ffi;
namespace fs = std::filesystem;
namespace {
thread_local std::string error_message;
std::mutex dispatch_lock;
using SetCubin = void (*)(const char*, int);
using CubinCallback = void (*)(void (*)(const char*, const char*));

// Retains the native module and entry point through all prefill graph replays.
// The resolver uses cubin_root only on a native module cache miss.
struct Image {
    ffi::Module module;
    ffi::Function launch;
    fs::path cubin_root;
    SetCubin set_cubin;
};
std::unique_ptr<Image> image;

// Borrows one caller allocation and keeps its contiguous shape alive during the
// synchronous dispatch. The queued CUDA work retains only device addresses.
struct View {
    int64_t shape[4];
    DLTensor tensor;
    View(void* ptr, int device, DLDataType dtype, int dims, int64_t a,
         int64_t b = 0, int64_t c = 0, int64_t d = 0)
        : shape{a, b, c, d},
          tensor{ptr, {kDLCUDA, device}, dims, dtype, shape, nullptr, 0} {}
    ffi::TensorView view() const { return ffi::TensorView(&tensor); }
};

// Matches Rust's repr(C) geometry. These dimensions select both scratch size
// and the launch tactic, so both operations receive the same profile.
struct Shape {
    int device, tokens, experts, top_k, hidden, intermediate;
};

// Owns the one host scalar returned by the upstream workspace query. Launch
// has no allocator installed and must consume Tau's retained CUDA workspace.
struct WorkspaceSize {
    int64_t size = 0;
    int64_t extent = 1;
    DLManagedTensorVersioned tensor{{DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION},
        this, [](DLManagedTensorVersioned* t) {
            delete static_cast<WorkspaceSize*>(t->manager_ctx);
        }, 0, {&size, {kDLCPU, 0}, 1, {kDLInt, 64, 1}, &extent, nullptr, 0}};
};

int allocate_workspace_size(DLTensor* prototype, DLManagedTensorVersioned** output,
                            void* error, void (*set_error)(void*, const char*, const char*)) {
    if (prototype->device.device_type == kDLCPU && prototype->ndim == 1
        && prototype->shape[0] == 1 && prototype->dtype.code == kDLInt
        && prototype->dtype.bits == 64 && prototype->dtype.lanes == 1) {
        if (auto* result = new (std::nothrow) WorkspaceSize) {
            *output = &result->tensor;
            return 0;
        }
    }
    set_error(error, "RuntimeError", "unexpected FlashInfer MoE workspace sizing allocation");
    return -1;
}

int reject_tensor_allocation(DLTensor*, DLManagedTensorVersioned**, void* error,
                            void (*set_error)(void*, const char*, const char*)) {
    set_error(error, "RuntimeError", "FlashInfer MoE attempted an allocation outside Tau's workspace");
    return -1;
}

// Installs Tau's CUDA stream and limits vendor allocation to the sizing scalar.
// Restores the previous thread-local bindings after dispatch.
struct CallScope {
    int device;
    TVMFFIStreamHandle previous_stream{};
    DLPackManagedTensorAllocator previous_allocator{};
    CallScope(int device, void* stream, bool query) : device(device) {
        if (TVMFFIEnvSetStream(kDLCUDA, device, stream, &previous_stream)) {
            throw std::runtime_error("set FlashInfer MoE CUDA stream");
        }
        const auto allocator = query ? allocate_workspace_size : reject_tensor_allocation;
        if (TVMFFIEnvSetDLPackManagedTensorAllocator(allocator, 0, &previous_allocator)) {
            TVMFFIEnvSetStream(kDLCUDA, device, previous_stream, nullptr);
            throw std::runtime_error("set FlashInfer MoE workspace sizing allocator");
        }
    }
    ~CallScope() {
        TVMFFIEnvSetDLPackManagedTensorAllocator(previous_allocator, 0, nullptr);
        TVMFFIEnvSetStream(kDLCUDA, device, previous_stream, nullptr);
    }
};

std::string read_artifact(const fs::path& path) {
    std::ifstream artifact(path, std::ios::binary);
    if (!artifact) {
        throw std::runtime_error("missing FlashInfer MoE bundle artifact " + path.string());
    }
    const std::string bytes{std::istreambuf_iterator<char>(artifact), {}};
    if (bytes.empty() || bytes.size() > INT32_MAX) {
        throw std::runtime_error("invalid FlashInfer MoE bundle artifact " + path.string());
    }
    return bytes;
}

void verify_digest(const fs::path& path, const std::string& bytes, const std::string& expected) {
    unsigned char digest[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size(), digest);
    constexpr char hex[] = "0123456789abcdef";
    std::string actual;
    actual.reserve(2 * SHA256_DIGEST_LENGTH);
    for (auto byte : digest) {
        actual.push_back(hex[byte >> 4]);
        actual.push_back(hex[byte & 15]);
    }
    if (actual != expected) {
        throw std::runtime_error("SHA256 mismatch for FlashInfer MoE artifact " + path.string());
    }
}

void verify_cubins(const fs::path& root) {
    // This manifest comes from the pinned NVIDIA export metadata and covers all
    // BF16 input/weight BMM cubins in the module. Validate before model loading.
    const auto index = root / "bf16-cubins.sha256";
    const auto contents = read_artifact(index);
    verify_digest(index, contents, "9f4e9a04835d56c492da4ceb141fef248fd92d9eaafaedf09e41675f27b00175");
    std::istringstream entries(contents);
    std::string checksum, name;
    while (entries >> checksum >> name) {
        const auto path = root / "cubins" / name;
        verify_digest(path, read_artifact(path), checksum);
    }
}

void resolve_cubin(const char* name, const char* expected) {
    fs::path relative(name);
    if (relative.empty() || relative.is_absolute()) {
        throw std::runtime_error("invalid FlashInfer MoE cubin path");
    }
    for (const auto& part : relative) {
        if (part == "..") {
            throw std::runtime_error("invalid FlashInfer MoE cubin path");
        }
    }
    const auto path = image->cubin_root / relative;
    const auto contents = read_artifact(path);
    verify_digest(path, contents, expected);
    image->set_cubin(contents.data(), static_cast<int>(contents.size()));
}

ffi::Array<ffi::Optional<ffi::Tensor>> invoke(const Shape& s, void* stream, void* input,
    void* routing, void* fc1, void* fc2, void* output, void* workspace,
    int64_t workspace_bytes, void* replay, bool query, bool pre_routed = false,
    void* selected_ids = nullptr, void* selected_weights = nullptr) {
    constexpr DLDataType bf16{kDLBfloat, 16, 1};
    const View x(input, s.device, bf16, 2, s.tokens, s.hidden);
    const View logits(routing, s.device, bf16, 2, s.tokens, s.experts);
    const View ids(selected_ids, s.device, {kDLInt, 32, 1},
        pre_routed ? 2 : 1, pre_routed ? s.tokens : 0, s.top_k);
    const View weights(selected_weights, s.device,
        pre_routed ? DLDataType{kDLFloat, 32, 1} : bf16,
        pre_routed ? 2 : 1, pre_routed ? s.tokens : 0, s.top_k);
    const View w1(fc1, s.device, bf16, 4, s.experts, s.hidden / 64, 2 * s.intermediate, 64);
    const View w2(fc2, s.device, bf16, 4, s.experts, s.intermediate / 64, s.hidden, 64);
    const View y(output, s.device, bf16, 2, s.tokens, s.hidden);
    const View scratch(workspace, s.device, {kDLUInt, 8, 1}, 1, workspace_bytes);
    const View route_ids(replay, s.device, {kDLInt, 16, 1}, 2, s.tokens, s.top_k);
    const ffi::Optional<ffi::TensorView> scratch_arg =
        query ? ffi::Optional<ffi::TensorView>{} : scratch.view();
    const ffi::Optional<ffi::TensorView> replay_arg =
        replay == nullptr ? ffi::Optional<ffi::TensorView>{} : route_ids.view();
    const ffi::Optional<ffi::TensorView> logits_arg =
        pre_routed ? ffi::Optional<ffi::TensorView>{} : logits.view();
    // FromLogits (0) for prefill, UnpackedPrecomputed (2) for decode.
    // RenormalizeNaive (4), BlockMajorK (2), SwiGLU (3).
    // The sizing query has no output buffer. Disable finalization for sizing
    // so the bridge only allocates the CPU size result. The routed workspace
    // is measured separately from the final output, which Tau supplies on
    // launch. Use a single local expert partition and disable PDL.
    const CallScope scope(s.device, stream, query);
    const std::lock_guard lock(dispatch_lock);
    return image->launch(int64_t{pre_routed ? 2 : 0}, logits_arg, nullptr,
        ids.view(), weights.view(),
        x.view(), w1.view(), w2.view(), nullptr, nullptr, nullptr, nullptr, y.view(),
        int64_t{s.experts}, int64_t{s.top_k}, nullptr, nullptr, int64_t{s.intermediate},
        int64_t{0}, int64_t{s.experts}, nullptr, int64_t{4}, true, int64_t{2}, !query, false,
        ffi::Array<int64_t>{-1, -1}, int64_t{3}, true, replay_arg, ffi::Array<ffi::Tensor>{},
        ffi::Array<ffi::Tensor>{}, false, scratch_arg, query)
        .cast<ffi::Array<ffi::Optional<ffi::Tensor>>>();
}
}  // namespace

extern "C" uint32_t tau_flashinfer_moe_abi() { return 1; }
extern "C" uint32_t tau_flashinfer_moe_arch() { return TAU_MOE_ARCH; }
#ifndef TAU_MOE_GRAPH_MODES
#define TAU_MOE_GRAPH_MODES 7
#endif
extern "C" uint32_t tau_flashinfer_moe_graph_modes() { return TAU_MOE_GRAPH_MODES; }
extern "C" const char* tau_flashinfer_moe_error() { return error_message.c_str(); }

extern "C" int tau_flashinfer_moe_init(const char* root) {
    try {
        const auto path = fs::path(root) / "libflashinfer_trtllm_moe.so";
        // The module loader acquires its own reference. Use the first handle
        // only to find C-linkage cubin resolver functions.
        const auto close_image = [](void* handle) { dlclose(handle); };
        std::unique_ptr<void, decltype(close_image)> handle(
            dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL), close_image);
        if (!handle) {
            throw std::runtime_error(dlerror());
        }
        auto set_callback = reinterpret_cast<CubinCallback>(
            dlsym(handle.get(), "FlashInferSetCubinCallback"));
        auto set_cubin = reinterpret_cast<SetCubin>(
            dlsym(handle.get(), "FlashInferSetCurrentCubin"));
        if (!set_callback || !set_cubin) {
            throw std::runtime_error("FlashInfer MoE image is missing its cubin resolver API");
        }
        auto module = ffi::Module::LoadFromFile(path.string());
        verify_cubins(root);
        if (image) {
            throw std::runtime_error("FlashInfer MoE bundle is already initialized");
        }
        image = std::make_unique<Image>(Image{module,
            module->GetFunction("trtllm_bf16_moe").value(), fs::path(root) / "cubins", set_cubin});
        set_callback(resolve_cubin);
        return 0;
    } catch (const std::exception& error) {
        error_message = error.what();
        return 1;
    }
}

// Query each phase with its own routing mode so the workspace accounts for
// decode's caller-owned FP32 routing weights.
static int64_t query_workspace(const Shape* shape, void* stream, bool pre_routed) {
    try {
        // The sizing branch reads descriptor metadata and never enqueues work.
        const auto result = invoke(*shape, stream, nullptr, nullptr, nullptr,
                                   nullptr, nullptr, nullptr, 0, nullptr, true, pre_routed);
        if (result.size() != 1 || !result[0].has_value()) {
            throw std::runtime_error("invalid FlashInfer MoE sizing result");
        }
        const auto& size = result[0].value();
        if (size.device().device_type != kDLCPU || size.numel() != 1 ||
            size.dtype().code != kDLInt || size.dtype().bits != 64 || !size.data_ptr()) {
            throw std::runtime_error("invalid FlashInfer MoE workspace scalar");
        }
        return *static_cast<const int64_t*>(size.data_ptr());
    } catch (const std::exception& error) {
        error_message = error.what();
        return -1;
    }
}

extern "C" int64_t tau_flashinfer_moe_workspace(const Shape* shape, void* stream) {
    return query_workspace(shape, stream, false);
}

extern "C" int64_t tau_flashinfer_moe_decode_workspace(const Shape* shape, void* stream) {
    return query_workspace(shape, stream, true);
}

extern "C" int tau_flashinfer_moe_launch(const Shape* shape, void* stream, void* input,
    void* routing, void* fc1, void* fc2, void* output, void* workspace, int64_t bytes,
    void* route_ids) {
    try {
        invoke(*shape, stream, input, routing, fc1, fc2, output, workspace, bytes, route_ids, false);
        return 0;
    } catch (const std::exception& error) {
        error_message = error.what();
        return 1;
    }
}

// The decode runner receives Tau's selected routes and keeps both projections
// and routed finalization on the specified stream. The vendor workspace owns
// the activation layout between FC1 and FC2.
extern "C" int tau_flashinfer_moe_decode_launch(const Shape* shape, void* stream,
    void* input, void* ids, void* weights, void* fc1, void* fc2, void* output,
    void* workspace, int64_t bytes) {
    try {
        invoke(*shape, stream, input, nullptr, fc1, fc2, output, workspace, bytes,
               nullptr, false, true, ids, weights);
        return 0;
    } catch (const std::exception& error) {
        error_message = error.what();
        return 1;
    }
}
