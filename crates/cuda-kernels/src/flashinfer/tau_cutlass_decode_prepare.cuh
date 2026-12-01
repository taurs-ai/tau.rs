// Tau-owned decode preparation. Include inside the pinned CUTLASS runner's
// namespace, after its grouped-GEMM metadata helpers.
#pragma once

// Holds the existing CUTLASS scratch planes for one BF16 decode token.
// The runner binds these pointers on the host and passes them by value to the
// captured launch. Each CTA computes its own ranks from the same eight IDs.
struct TauCutlassDecodePreparation {
  __nv_bfloat16 const* input;
  __nv_bfloat16* expanded;
  int const* selected_experts;
  float const* selected_scales;
  int* permuted_to_route;
  int* route_to_permuted;
  int64_t* expert_offsets;
  float* permuted_scales;
  int experts;
  int hidden;

  static constexpr int routes = 8;
};

// Describes the input and output matrices and workspace-resident metadata for
// one vendor TMA GEMM. The fused kernel fills the same arrays as the vendor
// stride setup before the corresponding GEMM consumes them.
struct TauCutlassTmaPreparation {
  TmaWarpSpecializedGroupedGemmInput layout;
  __nv_bfloat16 const* input;
  __nv_bfloat16 const* weights;
  __nv_bfloat16* output;
  int n;
  int k;
};

// Decode and prefill share the vendor runner. The Tau bridge selects
// preparation through a scoped host-thread flag on the explicit decode call.
inline thread_local uint32_t tau_cutlass_fused_decode = 0;
inline thread_local TauCutlassDecodePreparation const* tau_cutlass_decode_workspace = nullptr;

// Keeps the host workspace descriptor available while runMoe prepares both
// GEMM layouts. The captured device launch owns a copy of the descriptor.
struct TauCutlassPreparationScope {
  TauCutlassDecodePreparation const* previous;

  explicit TauCutlassPreparationScope(TauCutlassDecodePreparation const* preparation)
      : previous(tau_cutlass_decode_workspace) {
    tau_cutlass_decode_workspace = preparation;
  }

  ~TauCutlassPreparationScope() { tau_cutlass_decode_workspace = previous; }
};

__device__ inline int tau_expert_offset(int const* selected, int expert) {
  int offset = 0;
#pragma unroll
  for (int route = 0; route < TauCutlassDecodePreparation::routes; ++route) {
    offset += selected[route] < expert;
  }
  return offset;
}

__device__ inline void tau_write_decode_tma(TauCutlassTmaPreparation& gemm, int expert,
                                            int offset, int rows,
                                            TauCutlassDecodePreparation const& preparation) {
  auto& layout = gemm.layout;
  using Problem = TmaWarpSpecializedGroupedGemmInput::ProblemShape::UnderlyingProblemShape;
  layout.shape_info.problem_shapes[expert] =
      Problem(layout.swap_ab ? gemm.n : rows, layout.swap_ab ? rows : gemm.n, gemm.k);
  if (rows == 0) {
    return;
  }
  computeTmaWarpSpecializedInputStrides(layout, rows, gemm.n, gemm.k, expert);
  computeTmaWarpSpecializedInputPointers<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16,
                                          __nv_bfloat16>(
      layout, rows, gemm.n, gemm.k, offset, expert, gemm.input, gemm.weights, nullptr, nullptr,
      gemm.output, preparation.permuted_scales, preparation.permuted_to_route, expert);
}

// The one-token case permits independent CTA ranks and offsets. An expert
// with no assigned route gets a zero-row GEMM problem. Every activation block
// writes directly to its expert's final FC1 input row. Tau's top-k produces
// distinct, in-range expert IDs, so each route has a unique destination.
template <bool PrepareTma>
__global__ void tau_prepare_cutlass_decode(TauCutlassDecodePreparation preparation,
                                           TauCutlassTmaPreparation first,
                                           TauCutlassTmaPreparation second) {
  const int group = blockIdx.x;
  const int lane = threadIdx.x;
  const int expert = group * 32 + lane;
  if (lane < 32 && expert < preparation.experts) {
    const int offset = tau_expert_offset(preparation.selected_experts, expert);
    const int end = tau_expert_offset(preparation.selected_experts, expert + 1);
    preparation.expert_offsets[expert] = offset;
    if (expert == preparation.experts - 1) {
      preparation.expert_offsets[expert + 1] = end;
    }
    if constexpr (PrepareTma) {
      tau_write_decode_tma(first, expert, offset, end - offset, preparation);
      tau_write_decode_tma(second, expert, offset, end - offset, preparation);
    }
  }
  if (group < TauCutlassDecodePreparation::routes) {
    const int selected = preparation.selected_experts[group];
    const int row = tau_expert_offset(preparation.selected_experts, selected);
    if (lane == 0) {
      preparation.permuted_to_route[row] = group;
      preparation.route_to_permuted[group] = row;
      if (preparation.permuted_scales) {
        preparation.permuted_scales[row] =
            preparation.selected_scales ? preparation.selected_scales[group] : 1.0f;
      }
    }
    const int vectors_per_row = preparation.hidden / 8;
    auto const* source = reinterpret_cast<uint4 const*>(preparation.input);
    auto* destination = reinterpret_cast<uint4*>(preparation.expanded) + row * vectors_per_row;
    for (int vector = lane; vector < vectors_per_row; vector += blockDim.x) {
      destination[vector] = source[vector];
    }
  }
}

template <bool PrepareTma>
inline void tau_launch_cutlass_decode_prepare(TauCutlassDecodePreparation const& preparation,
                                                TauCutlassTmaPreparation first,
                                                TauCutlassTmaPreparation second,
                                                cudaStream_t stream) {
  const int expert_blocks = (preparation.experts + 31) / 32;
  const int blocks = std::max(TauCutlassDecodePreparation::routes, expert_blocks);
  tau_prepare_cutlass_decode<PrepareTma><<<blocks, 128, 0, stream>>>(preparation, first, second);
  TLLM_CUDA_CHECK(cudaGetLastError());
  tau_cutlass_fused_decode = 2;
}
