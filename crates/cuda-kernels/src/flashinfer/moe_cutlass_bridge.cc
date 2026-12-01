// Tau boundary for the pinned FlashInfer CUTLASS BF16 MoE image. CUDA data,
// stream and workspace are borrowed from the prepared Tau runner.
#include <cuda.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/module.h>
#include <dlfcn.h>
#include <openssl/evp.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#ifndef TAU_MOE_ARCH
#error TAU_MOE_ARCH must match the FlashInfer CUTLASS image
#endif
#ifndef TAU_MOE_IMAGE_HASH
#error TAU_MOE_IMAGE_HASH must pin the FlashInfer CUTLASS image
#endif

#ifndef TAU_MOE_VENDOR_HASH
#error TAU_MOE_VENDOR_HASH must pin the underlying FlashInfer CUTLASS provider
#endif

namespace ffi = tvm::ffi;
namespace fs = std::filesystem;
namespace {
thread_local std::string last_error;
std::mutex dispatch_lock;
constexpr DLDataType bf16{kDLBfloat, 16, 1};

// Carries the compiled model profile from Tau's workspace planner to launch.
// Every pointer in a call belongs to the CUDA stream on this device.
struct Shape {
    int device, tokens, experts, top_k, hidden, intermediate;
};

// Keeps borrowed contiguous tensor metadata alive during synchronous vendor
// dispatch. The prepared Tau operator owns the device buffers during replay.
struct View {
    int64_t shape[3];
    DLTensor tensor;
    View(void* data, int device, DLDataType dtype, int rank, int64_t a,
         int64_t b = 0, int64_t c = 0)
        : shape{a, b, c},
          tensor{data, {kDLCUDA, device}, rank, dtype, shape, nullptr, 0} {}
    ffi::TensorView view() const { return ffi::TensorView(&tensor); }
};

// Owns both vendor dispatch entry points for one CUDA device. Calls are
// serialized because CUTLASS attaches transient tactic state to the runner.
struct CutlassPlan {
    ffi::Module owner;
    ffi::Function workspace;
    ffi::Function launch;
    bool use_h200_tactics;
};

using SetPrepareDecode = uint32_t (*)(uint32_t);

// Restores the host-thread launch mode after synchronous vendor
// dispatch, including when the vendor throws before queueing the GEMMs.
struct DecodeMode {
    SetPrepareDecode set;
    uint32_t previous;
    explicit DecodeMode(SetPrepareDecode setter) : set(setter), previous(set(1)) {}
    ~DecodeMode() { set(previous); }
};

// Keeps the pinned TVM dependency and CUTLASS module available through GPU
// replay. The runner is constructed on first sizing, with the target context
// current and before any CUDA graph capture.
struct Image {
    std::shared_ptr<void> tvm;
    ffi::Module module;
    ffi::Function initialize;
    std::map<int, CutlassPlan> devices;
    SetPrepareDecode set_prepare_decode;
};
std::unique_ptr<Image> image;

int reject_tensor_allocation(DLTensor*, DLManagedTensorVersioned**, void* error,
                            void (*set_error)(void*, const char*, const char*)) {
    set_error(error, "RuntimeError", "CUTLASS MoE attempted a CUDA allocation outside Tau workspace");
    return -1;
}

// Pins the calling thread's TVM stream and rejects implicit framework tensor
// allocation during launch. The previous bindings are restored before return.
struct CallScope {
    int device;
    TVMFFIStreamHandle previous_stream{};
    DLPackManagedTensorAllocator previous_allocator{};
    CallScope(int device, void* stream) : device(device) {
        if (TVMFFIEnvSetStream(kDLCUDA, device, stream, &previous_stream)) {
            throw std::runtime_error("set CUTLASS MoE stream");
        }
        if (TVMFFIEnvSetDLPackManagedTensorAllocator(
                reject_tensor_allocation, 0, &previous_allocator)) {
            TVMFFIEnvSetStream(kDLCUDA, device, previous_stream, nullptr);
            throw std::runtime_error("limit CUTLASS MoE to caller-owned workspace");
        }
    }
    ~CallScope() {
        TVMFFIEnvSetDLPackManagedTensorAllocator(previous_allocator, 0, nullptr);
        TVMFFIEnvSetStream(kDLCUDA, device, previous_stream, nullptr);
    }
};

void verify_image(const fs::path& path, const char* expected) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("missing CUTLASS MoE image " + path.string());
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> digest(
        EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!digest || EVP_DigestInit_ex(digest.get(), EVP_sha256(), nullptr) != 1) {
        throw std::runtime_error("initialize CUTLASS MoE checksum");
    }
    std::array<char, 16384> buffer{};
    while (file.read(buffer.data(), buffer.size()) || file.gcount()) {
        if (EVP_DigestUpdate(digest.get(), buffer.data(), file.gcount()) != 1) {
            throw std::runtime_error("compute CUTLASS MoE checksum");
        }
    }
    std::array<unsigned char, 32> bytes{};
    unsigned int count = 0;
    if (!file.eof() || EVP_DigestFinal_ex(digest.get(), bytes.data(), &count) != 1
        || count != bytes.size()) {
        throw std::runtime_error("read CUTLASS MoE image checksum");
    }
    constexpr char hex[] = "0123456789abcdef";
    std::string actual;
    for (auto byte : bytes) {
        actual.push_back(hex[byte >> 4]);
        actual.push_back(hex[byte & 15]);
    }
    if (actual != expected) {
        throw std::runtime_error("SHA256 mismatch for CUTLASS MoE image " + path.string());
    }
}

// Resolve the launch policy once when the device runner is created.
bool measured_h200(int ordinal) {
    CUdevice device;
    char name[128]{};
    if (cuDeviceGet(&device, ordinal) != CUDA_SUCCESS
        || cuDeviceGetName(name, sizeof(name), device) != CUDA_SUCCESS) {
        throw std::runtime_error("Could not identify the CUDA device for CUTLASS tactics");
    }
    if (std::string(name).rfind("NVIDIA H200", 0) != 0) return false;
    int sms = 0;
    if (cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device)
        != CUDA_SUCCESS || sms != 132) {
        throw std::runtime_error("The measured H200 CUTLASS profile requires 132 SMs");
    }
    return true;
}

const CutlassPlan& plan_for(int device) {
    auto it = image->devices.find(device);
    if (it != image->devices.end()) return it->second;
    // Select the pinned BF16 activation/weight/output interface. The final
    // false requests the ordinary BF16 runner with caller-owned scratch.
    // The measured H200 profile finalizes in a separate rank-order kernel
    // because fused finalization changed results between identical launches.
    const bool use_h200_tactics = measured_h200(device);
    ffi::Module runner = image->initialize(
        bf16, bf16, bf16, false, false, false, false,
        !use_h200_tactics, false).cast<ffi::Module>();
    return image->devices.emplace(device, CutlassPlan{runner,
        runner->GetFunction("get_workspace_size").value(),
        runner->GetFunction("run_moe").value(), use_h200_tactics}).first->second;
}
// Select the measured H200 BF16 FC1 and FC2 tactics for E256/top8/H2048/I512.
// Single-token decode and prefill spans through 64 tokens share the 19/83 pair.
ffi::Array<int64_t> profiles_for_span(int32_t tokens) {
    if (tokens < 1) throw std::invalid_argument("Tuned H200 CUTLASS requires a positive span");
    if (tokens <= 64) return {19, 83};
    if (tokens <= 256) return {40, 83};
    if (tokens <= 1536) return {23, 68};
    if (tokens <= 2048) return {32, 78};
    throw std::invalid_argument("Tuned H200 CUTLASS supports at most 2048 tokens");
}
}  // namespace

extern "C" uint32_t tau_flashinfer_moe_abi() { return TAU_MOE_ARCH == 90 ? 3 : 2; }
extern "C" uint32_t tau_flashinfer_moe_arch() { return TAU_MOE_ARCH; }
extern "C" uint32_t tau_flashinfer_moe_graph_modes() { return 7; }
extern "C" const char* tau_flashinfer_moe_error() { return last_error.c_str(); }

extern "C" int tau_flashinfer_moe_init(const char* root) {
    try {
        if (image) throw std::runtime_error("CUTLASS MoE image already initialized");
        const auto path = fs::path(root) / "libflashinfer_cutlass_moe.so";
        verify_image(path, TAU_MOE_IMAGE_HASH);
        const auto vendor = fs::path(root) / "libflashinfer_cutlass_moe_vendor.so";
        verify_image(vendor, TAU_MOE_VENDOR_HASH);
        const auto tvm_path = fs::path(root) / "libtvm_ffi.so";
        auto* handle = dlopen(tvm_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (!handle) throw std::runtime_error(dlerror());
        std::shared_ptr<void> tvm(handle, [](void* object) { dlclose(object); });
        // The pinned AOT image resolves its TVM C symbols from the process.
        auto module = ffi::Module::LoadFromFile(path.string());
        // The overlay borrows the original provider's TVM entry and GEMMs.
        // Check the resolved dependency as well as the file beside the bridge.
        auto* existing = dlopen(path.c_str(), RTLD_LAZY | RTLD_NOLOAD);
        if (!existing) throw std::runtime_error("locate loaded CUTLASS MoE image");
        const std::shared_ptr<void> loaded(existing, [](void* handle) { dlclose(handle); });
        auto set_prepare_decode = reinterpret_cast<SetPrepareDecode>(
            dlsym(loaded.get(), "tau_cutlass_set_prepare_decode"));
        if (!set_prepare_decode) {
            throw std::runtime_error("CUTLASS MoE image lacks fused decode preparation");
        }
        Dl_info binding{};
        if (!dladdr(dlsym(loaded.get(), "__tvm_ffi_init"), &binding)
            || !binding.dli_fname || !fs::equivalent(binding.dli_fname, vendor)) {
            throw std::runtime_error("CUTLASS MoE resolved a different provider than the pinned image");
        }
        image = std::make_unique<Image>(Image{tvm, module,
            module->GetFunction("init").value(), {}, set_prepare_decode});
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return 1;
    }
}

extern "C" int64_t tau_flashinfer_moe_workspace(const Shape* s, void* stream) {
    try {
        const std::lock_guard lock(dispatch_lock);
        const CallScope scope(s->device, stream);
        return plan_for(s->device).workspace(int64_t{s->tokens}, int64_t{s->hidden},
            int64_t{s->intermediate}, int64_t{s->experts}, int64_t{s->top_k},
            int64_t{1}, int64_t{0}, int64_t{1}, int64_t{0}, false, int64_t{3}).cast<int64_t>();
    } catch (const std::exception& error) {
        last_error = error.what();
        return -1;
    }
}

namespace {
int cutlass_launch(const Shape* s, void* stream, void* input,
    void* ids, void* weights, void* fc1, void* fc2, void* output, void* scratch,
    int64_t bytes, bool decode) {
    try {
        if (decode && s->tokens != 1) {
            throw std::invalid_argument("CUTLASS MoE decode requires one token");
        }
        const View x(input, s->device, bf16, 2, s->tokens, s->hidden);
        const View indices(ids, s->device, {kDLInt, 32, 1}, 2, s->tokens, s->top_k);
        const View scales(weights, s->device, {kDLFloat, 32, 1}, 2, s->tokens, s->top_k);
        const View w1(fc1, s->device, bf16, 3, s->experts, 2 * s->intermediate, s->hidden);
        const View w2(fc2, s->device, bf16, 3, s->experts, s->hidden, s->intermediate);
        const View out(output, s->device, bf16, 2, s->tokens, s->hidden);
        const View ws(scratch, s->device, {kDLUInt, 8, 1}, 1, bytes);
        const std::lock_guard lock(dispatch_lock);
        const CallScope scope(s->device, stream);
        const auto& plan = image->devices.at(s->device);
        ffi::Optional<ffi::Array<int64_t>> profiles;
        if (plan.use_h200_tactics) profiles = profiles_for_span(s->tokens);
        // SwiGLU (3), a single expert partition and caller-owned workspace.
        // SiTU and NVFP4-specific operands take the pinned ABI's defaults.
        auto launch = [&] {
            plan.launch(out.view(), x.view(), indices.view(), scales.view(), w1.view(),
                nullptr, w2.view(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, true, int64_t{1}, int64_t{0}, int64_t{1}, int64_t{0},
                int64_t{1}, int64_t{0}, false, false, profiles, false, int64_t{3},
                ws.view(), int64_t{-1});
        };
        if (decode) {
            const DecodeMode mode(image->set_prepare_decode);
            launch();
            if (image->set_prepare_decode(0) != 2) {
                throw std::runtime_error("CUTLASS did not enqueue fused decode preparation");
            }
        } else {
            launch();
        }
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return 1;
    }
}
}  // namespace

extern "C" int tau_flashinfer_moe_cutlass_launch(const Shape* s, void* stream, void* input,
    void* ids, void* weights, void* fc1, void* fc2, void* output, void* scratch, int64_t bytes) {
    return cutlass_launch(s, stream, input, ids, weights, fc1, fc2, output, scratch, bytes, false);
}

extern "C" int tau_flashinfer_moe_cutlass_decode_launch(const Shape* s, void* stream,
    void* input, void* ids, void* weights, void* fc1, void* fc2, void* output, void* scratch,
    int64_t bytes) {
    return cutlass_launch(s, stream, input, ids, weights, fc1, fc2, output, scratch, bytes, true);
}
