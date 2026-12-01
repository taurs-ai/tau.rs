// Causal-mask initialization into reserved BF16 prefill storage. Position is
// device data so a later graph can reuse addresses without freezing the prefix.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

__global__ void prefill_mask(__nv_bfloat16* output, const uint32_t* position,
                             int rows, int columns) {
  const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= int64_t(rows) * columns) return;
  const int row = index / columns;
  const int column = index % columns;
  output[index] = __float2bfloat16_rn(
      uint64_t(column) > uint64_t(position[1]) + row ? -CUDART_INF_F : 0.0f);
}

extern "C" int tau_launch_prefill_mask(void* output, const uint32_t* position,
                                        int rows, int columns, void* stream) {
  if (!output || !position || rows <= 0 || columns <= 0 ||
      int64_t(rows) * columns > INT32_MAX) return int(cudaErrorInvalidValue);
  const int count = rows * columns;
  prefill_mask<<<(count - 1) / 256 + 1, 256, 0, (cudaStream_t)stream>>>(
      (__nv_bfloat16*)output, position, rows, columns);
  return int(cudaGetLastError());
}
