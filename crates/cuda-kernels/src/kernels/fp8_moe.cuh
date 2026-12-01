#pragma once
#include <cstdint>

// Matches Rust's repr(C) Fp8MoeLaunch. This host packet describes retained
// model/activation buffers; native kernels receive its values, never its address.
namespace tau_fp8_moe {
struct Launch {
    const void *input;
    const void *logits;
    const void *gate_up;
    const void *down;
    const float *gate_scale;
    const float *down_scale;
    void *quantized_input;
    float *input_scale;
    void *quantized_down;
    float *activated_scale;
    float *routes;
    int *meta;
    int *offsets;
    int *slots;
    int *tiles;
    void *projected;
    void *activated;
    void *contributions;
    void *output;
    uint32_t *receipts;
    float *diagnostic_down;
    int tokens, hidden, intermediate, capacity, tile_n, decode;
};
} // namespace tau_fp8_moe

extern "C" int tau_launch_fp8_moe_projection(const tau_fp8_moe::Launch *, int, void *);
