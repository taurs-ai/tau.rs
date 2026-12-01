// Invert the fixed BF16 prefill chunk's 64-row unit-lower system in shared
// memory before the coefficient kernel publishes it to the carry workspace.
// The input contains the strict lower triangle. The unit diagonal is implicit.

constexpr int Diagonal = 8;
constexpr int WarpRows = 16;
constexpr int WarpColumns = 8;
constexpr float ResidualScale = 1024.f;
constexpr float ResidualInverse = 1.f / ResidualScale;
static_assert(Rows == 64 && FactorThreads == 128);

// One lane's share of an operand loaded from FP32 shared memory. The merge
// uses the FP16 high term and scaled FP16 residual for compensated MMA and
// releases both fragments after accumulating their products in FP32.
template <int Count>
struct MergeOperands {
    uint32_t high[Count];
    uint32_t residual[Count];
};

__device__ __forceinline__ uint32_t pack_half_pair(__half first, __half second) {
    return uint32_t(__half_as_ushort(first)) | uint32_t(__half_as_ushort(second)) << 16;
}

__device__ __forceinline__ void split_merge_pair(
    float first, float second, uint32_t &high, uint32_t &residual) {
    const auto a = __float2half_rn(first);
    const auto b = __float2half_rn(second);
    high = pack_half_pair(a, b);
    residual = pack_half_pair(__float2half_rn((first - float(a)) * ResidualScale),
                              __float2half_rn((second - float(b)) * ResidualScale));
}

// These register coordinates follow the public m16n8k8 and m16n8k16
// row/column MMA fragment layouts. The second eight output rows are outside
// the smaller stage's tile and are supplied as zero without a shared load.
template <int Depth, int Height, bool Negate>
__device__ __forceinline__ MergeOperands<Depth / 4> load_merge_left(
    const float *matrix, int stride, int group, int pair) {
    MergeOperands<Depth / 4> operands{};
#pragma unroll
    for (int k = 0; k < Depth; k += 8) {
#pragma unroll
        for (int row = 0; row < Height; row += 8) {
            const int offset = (group + row) * stride + pair + k;
            const int fragment = k / 4 + row / 8;
            const float first = matrix[offset], second = matrix[offset + 1];
            split_merge_pair(Negate ? -first : first, Negate ? -second : second,
                             operands.high[fragment], operands.residual[fragment]);
        }
    }
    return operands;
}

template <int Depth>
__device__ __forceinline__ MergeOperands<Depth / 8> load_merge_right(
    const float *matrix, int stride, int group, int pair) {
    MergeOperands<Depth / 8> operands;
#pragma unroll
    for (int k = 0; k < Depth; k += 8) {
        const int offset = (pair + k) * stride + group;
        split_merge_pair(matrix[offset], matrix[offset + stride], operands.high[k / 8],
                         operands.residual[k / 8]);
    }
    return operands;
}

template <int Depth>
__device__ __forceinline__ void merge_mma(float (&acc)[4], const uint32_t *a,
                                          const uint32_t *b) {
    if constexpr (Depth == 8) {
        asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    } else {
        static_assert(Depth == 16);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
}

// Produce one warp-owned output tile. Keep high, cross and residual products
// separate until FP32 accumulation finishes, then undo the residual scaling.
// A triangular operand allows callers to omit an entire zero contraction tile.
template <int Height, bool Negate = false>
__device__ __forceinline__ void multiply_merge_tile(
    const float *a, int a_stride, const float *b, int b_stride, float *output,
    int output_stride, int first_k, int last_k) {
    constexpr int Depth = Height;
    const int lane = threadIdx.x % 32;
    const int group = lane / 4, pair = 2 * (lane % 4);
    float high[4]{}, cross[4]{}, low[4]{};
    for (int k = first_k; k < last_k; k += Depth) {
        const auto left = load_merge_left<Depth, Height, Negate>(a + k, a_stride,
                                                                  group, pair);
        const auto right = load_merge_right<Depth>(b + k * b_stride, b_stride,
                                                    group, pair);
        merge_mma<Depth>(high, left.high, right.high);
        merge_mma<Depth>(cross, left.high, right.residual);
        merge_mma<Depth>(cross, left.residual, right.high);
        merge_mma<Depth>(low, left.residual, right.residual);
    }
#pragma unroll
    for (int i = 0; i < Height / 4; ++i) {
        const float correction = fmaf(low[i], ResidualInverse * ResidualInverse,
                                       cross[i] * ResidualInverse);
        output[(group + i / 2 * 8) * output_stride + pair + i % 2] = high[i] + correction;
    }
}

// The four warps independently merge pairs of 8x8 leaves. At the next level,
// each pair of warps owns disjoint output columns of one 16x16 tile. The
// intermediate product never crosses warp ownership in either level.
template <int Half>
__device__ __forceinline__ void merge_inverse_pair(
    const float lower[][Rows], float inverse[][Rows], float *product, int warp) {
    constexpr int WarpsPerPair = Half / WarpColumns;
    const int panel = 2 * Half * (warp / WarpsPerPair);
    const int column = WarpColumns * (warp % WarpsPerPair);
    float *local = product + Half * Half * (warp / WarpsPerPair) + column;
    multiply_merge_tile<Half>(&lower[panel + Half][panel], Rows,
                               &inverse[panel][panel + column], Rows, local, Half, 0, Half);
    __syncwarp();
    multiply_merge_tile<Half, true>(&inverse[panel + Half][panel + Half], Rows,
                                     local, Half, &inverse[panel + Half][panel + column],
                                     Rows, 0, Half);
}

// All four warps call this together. FP32 forward substitution computes eight
// diagonal inverse panels, and each merge fills the missing lower-left tile
// with -D^-1 B A^-1. The shared product buffer needs 32×32 FP32 elements.
// Each level synchronizes before the next one reads the inverse.
__device__ void invert_hierarchical_b64(const float lower[][Rows],
                                       float inverse[][Rows], float *product) {
    const int thread = threadIdx.x;
    if (thread < Rows) {
        const int column = thread % Diagonal, panel = thread - column;
        float values[Diagonal]{};
#pragma unroll
        for (int row = 0; row < Diagonal; ++row) {
            float value = row == column ? 1.f : 0.f;
#pragma unroll
            for (int k = 0; k < row; ++k) {
                if (k >= column)
                    value = fmaf(-lower[panel + row][panel + k], values[k], value);
            }
            values[row] = value;
            inverse[panel + row][thread] = value;
        }
    } else {
        const int index = thread - Rows;
        for (int row = 0; row < Rows; row += Diagonal) {
            for (int column = row + Diagonal; column < Rows; column += Diagonal)
                inverse[row + index / Diagonal][column + index % Diagonal] = 0.f;
        }
    }
    __syncthreads();
    const int warp = thread / 32;
    merge_inverse_pair<8>(lower, inverse, product, warp);
    __syncthreads();
    merge_inverse_pair<16>(lower, inverse, product, warp);
    __syncthreads();

    constexpr int Half = Rows / 2;
    const int row = WarpRows * (warp / 2), first_column = WarpRows * (warp % 2);
    // A 32x32 merge gives each warp two 16x8 output tiles. Its second
    // multiplication can read intermediate rows produced by another warp.
#pragma unroll
    for (int c = 0; c < WarpRows; c += WarpColumns) {
        const int column = first_column + c;
        multiply_merge_tile<WarpRows>(&lower[Half + row][0], Rows, &inverse[0][column],
                                       Rows, product + row * Half + column, Half,
                                       first_column, Half);
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < WarpRows; c += WarpColumns) {
        const int column = first_column + c;
        multiply_merge_tile<WarpRows, true>(&inverse[Half + row][Half], Rows,
                                             product + column, Half,
                                             &inverse[Half + row][column], Rows,
                                             0, row + WarpRows);
    }
    __syncthreads();
}

#ifdef TAU_TEST_HIERARCHICAL_INVERSE
__global__ void test_hierarchical_inverse(const float *systems, float *results) {
    __shared__ float lower[Rows][Rows], inverse[Rows][Rows], product[Rows * Rows / 4];
    const size_t offset = size_t(blockIdx.x) * Rows * Rows;
    for (int index = threadIdx.x; index < Rows * Rows; index += blockDim.x)
        lower[index / Rows][index % Rows] = systems[offset + index];
    __syncthreads();
    invert_hierarchical_b64(lower, inverse, product);
    for (int index = threadIdx.x; index < Rows * Rows; index += blockDim.x)
        results[offset + index] = inverse[index / Rows][index % Rows];
}
#endif
