// Grouped BF16 PV binding for prefill graph preparation and replay.
#include <cuda_runtime.h>

#if CUDART_VERSION >= 12050
#include "prefill_pv_tma.cuh"
#endif

namespace {
constexpr int TileRows = 64;
constexpr int QueryHeads = 16;
constexpr int KeyValueHeads = 4;

bool valid_live(int live, int capacity) {
    return live > 0 && capacity >= live;
}
} // namespace

// Bind the live view's descriptor into caller-owned host memory. The launcher
// uses a CUDA-aligned local copy, so Rust needs only byte storage.
extern "C" int tau_prepare_prefill_pv_tma(
    const void* value, int live, int capacity, void* descriptor) {
#if CUDART_VERSION >= 12050
    if (!value || !descriptor || (uintptr_t(value) & 15) || !valid_live(live, capacity))
        return int(cudaErrorInvalidValue);
    // A binary targeting older PTX can still load on a TMA-capable device.
    // Use grouped GEMM if that image was built without the PV device body.
    cudaFuncAttributes image{};
    const auto available = cudaFuncGetAttributes(&image, tau_bf16_prefill_pv::pv<TileRows>);
    if (available == cudaErrorInvalidDeviceFunction || available == cudaErrorNoKernelImageForDevice ||
        (available == cudaSuccess && image.ptxVersion < 90)) return -1;
    if (available != cudaSuccess) return int(available);
    static_assert(sizeof(CUtensorMap) == 128);
    CUtensorMap map{};
    using tau_bf16_prefill_pv::B;
    const auto code = tau_bf16_prefill_pv::encode_value(
        map, const_cast<B*>(static_cast<const B*>(value)), live, capacity, KeyValueHeads);
    if (code == CUDA_ERROR_NOT_SUPPORTED)
        return -1;
    if (code != CUDA_SUCCESS)
        return int(code);
    std::memcpy(descriptor, &map, sizeof(map));
    return 0;
#else
    return -1;
#endif
}

// Record the qualified M64 TMA transport into the ordinary grouped PV output.
extern "C" int tau_launch_prefill_pv_tma(
    const void* probability, const void* value, void* output, int rows,
    int live, int capacity, const void* descriptor, void* stream) {
#if CUDART_VERSION >= 12050
    if (!descriptor || !valid_live(live, capacity))
        return int(cudaErrorInvalidValue);
    CUtensorMap map{};
    std::memcpy(&map, descriptor, sizeof(map));
    using tau_bf16_prefill_pv::B;
    return tau_bf16_prefill_pv::launch<TileRows>(
        static_cast<const B*>(probability), size_t(live), static_cast<const B*>(value),
        static_cast<B*>(output), rows, live, capacity, QueryHeads, KeyValueHeads, map,
        static_cast<cudaStream_t>(stream));
#else
    return int(cudaErrorNotSupported);
#endif
}
