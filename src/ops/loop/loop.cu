#include "infernix/ops/loop.h"

#include "core/device.h"
#include "core/layout.h"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace infernix::ops {
namespace {

using bf16 = __nv_bfloat16;
constexpr int kThreads = 256;
constexpr int kChunk = 64;
constexpr float kEps = 1.0e-6F;

struct Scratch {
    Tensor normalized, projected, delta;
};

template <typename Arena>
Scratch scratch(Arena& arena, int width, int rank, int columns, bool entry) {
    if (width <= 0 || width > std::numeric_limits<int>::max() / 2 || rank <= 0 || columns <= 0) {
        throw std::invalid_argument("loop stack: invalid workspace dimensions");
    }
    const int count = std::min(columns, kChunk);
    return {arena.alloc(DType::FP32, {entry ? 2 * width : width, count}),
            arena.alloc(DType::FP32, {rank, count}), arena.alloc(DType::FP32, {width, count})};
}

bool matrix(const Tensor& value, DType type, int rows, int columns) {
    return value.data && value.dtype == type && value.is_contiguous() &&
           value.ne[0] == rows && value.ne[1] == columns && value.ne[2] == 1 && value.ne[3] == 1;
}

struct Gate {
    const float *base, *pass, *remaining;

    __device__ float operator()(int i) const { return tanhf(base[i] + pass[i] + remaining[i]); }
};

Gate gate(const LoopGateRow& row, int width) {
    for (const Tensor* part : {&row.base, &row.pass, &row.remaining}) {
        if (!matrix(*part, DType::FP32, width, 1)) {
            throw std::invalid_argument("loop stack: expected three selected FP32 gate vectors");
        }
    }
    return {static_cast<const float*>(row.base.data), static_cast<const float*>(row.pass.data),
            static_cast<const float*>(row.remaining.data)};
}

// Each block owns a single stream of one column. The two normalizations of the
// entry write separate halves of [normalized previous; normalized anchor].
__global__ void normalize(const bf16* source, const float* gain, int width, int hidden,
                          float* output, int stride) {
    __shared__ float sums[kThreads / kWarpSize], inverse;
    const int start = blockIdx.x * hidden;
    source += static_cast<std::size_t>(blockIdx.y) * width + start;
    output += static_cast<std::size_t>(blockIdx.y) * stride + start;
    float squares = 0;
    for (int i = threadIdx.x; i < hidden; i += kThreads) {
        const float value = __bfloat162float(source[i]);
        squares = fmaf(value, value, squares);
    }
    squares = block_reduce_sum<kThreads>(squares, sums);
    if (threadIdx.x == 0) { inverse = rsqrtf(squares / hidden + kEps); }
    __syncthreads();
    for (int i = threadIdx.x; i < hidden; i += kThreads) {
        output[i] = (__bfloat162float(source[i]) * inverse) * gain[start + i];
    }
}

// A warp reduces one full FP32 dot product. Reuse the weight loads across adjacent
// prefill columns. Each column follows the single-token reduction order.
template <int Columns>
__global__ void project(const float* input, const float* weights, float* output,
                        int k, int n, int count) {
    const int row = blockIdx.x * (kThreads / kWarpSize) + threadIdx.x / kWarpSize;
    if (row >= n) { return; }
    const int first = blockIdx.y * Columns;
    const int lane = threadIdx.x % kWarpSize;
    weights += static_cast<std::size_t>(row) * k;
    float acc[Columns] = {};
    for (int i = lane; i < k; i += kWarpSize) {
        const float weight = weights[i];
#pragma unroll
        for (int c = 0; c < Columns; ++c) {
            if (first + c < count) {
                acc[c] = fmaf(input[static_cast<std::size_t>(first + c) * k + i], weight, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
        const float sum = warp_reduce_sum(acc[c]);
        if (lane == 0 && first + c < count) {
            output[static_cast<std::size_t>(first + c) * n + row] = sum;
        }
    }
}

void product(const Tensor& x, const Tensor& weight, Tensor& y, int count, cudaStream_t stream) {
    const int rows = weight.ne[1];
    const unsigned blocks = static_cast<unsigned>((static_cast<std::int64_t>(rows) + 7) / 8);
    const float* input = static_cast<const float*>(x.data);
    const float* weights = static_cast<const float*>(weight.data);
    float* output = static_cast<float*>(y.data);
    if (count == 1) {
        project<1><<<blocks, kThreads, 0, stream>>>(input, weights, output, weight.ne[0], rows, count);
    } else {
        project<4><<<dim3(blocks, (count + 3) / 4), kThreads, 0, stream>>>(
            input, weights, output, weight.ne[0], rows, count);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool Entry>
__global__ void apply(const bf16* base, const float* normalized, const float* delta,
                      int width, int hidden, Gate first, Gate second, bf16* output, bool preserve_gain) {
    __shared__ float sum_x[kThreads / kWarpSize], sum_d[kThreads / kWarpSize], sum_n[kThreads / kWarpSize];
    __shared__ float delta_scale, state_scale;
    const int start = blockIdx.x * hidden;
    const auto offset = static_cast<std::size_t>(blockIdx.y) * width + start;
    base += offset;
    delta += offset;
    output += offset;
    if constexpr (Entry) { normalized += static_cast<std::size_t>(blockIdx.y) * 2 * width + start; }
    float x2 = 0, d2 = 0, n2 = 0;
    for (int i = threadIdx.x; i < hidden; i += kThreads) {
        const float x = __bfloat162float(base[i]);
        x2 = fmaf(x, x, x2);
        d2 = fmaf(delta[i], delta[i], d2);
        if constexpr (Entry) { n2 = fmaf(normalized[i], normalized[i], n2); }
    }
    x2 = block_reduce_sum<kThreads>(x2, sum_x);
    d2 = block_reduce_sum<kThreads>(d2, sum_d);
    if constexpr (Entry) { n2 = block_reduce_sum<kThreads>(n2, sum_n); }
    if (threadIdx.x == 0) {
        const float rms_x = sqrtf(x2 / hidden + kEps);
        delta_scale = rms_x * rsqrtf(d2 / hidden + kEps);
        if constexpr (Entry) { state_scale = preserve_gain ? rms_x : rms_x * rsqrtf(n2 / hidden + kEps); }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < hidden; i += kThreads) {
        const float x = __bfloat162float(base[i]);
        float direction = x;
        if constexpr (Entry) { direction = normalized[i] * state_scale - x; }
        output[i] = __float2bfloat16_rn(x + first(start + i) * direction +
                                       second(start + i) * (delta[i] * delta_scale));
    }
}

template <bool Entry>
void update(const Tensor& base, const Tensor& previous, int streams, const Tensor& state_norm,
            const Tensor* anchor_norm, const Tensor& down, const Tensor& up, const LoopGateRow& a,
            const LoopGateRow& b, Tensor& out, WorkspaceArena& workspace, cudaStream_t stream,
            bool preserve_gain = false) {
    const int width = previous.ne[0], columns = previous.ne[1], rank = down.ne[1];
    if (streams <= 0 || width <= 0 || width > std::numeric_limits<int>::max() / 2 ||
        width % streams || columns <= 0 || rank <= 0) {
        throw std::invalid_argument("loop stack: invalid geometry");
    }
    const int k = Entry ? 2 * width : width;
    if (!matrix(previous, DType::BF16, width, columns) || !matrix(base, DType::BF16, width, columns) ||
        !matrix(out, DType::BF16, width, columns) || out.data == previous.data || (Entry && out.data == base.data) ||
        !matrix(state_norm, DType::FP32, width, 1) || (Entry && !matrix(*anchor_norm, DType::FP32, width, 1)) ||
        !matrix(down, DType::FP32, k, rank) || !matrix(up, DType::FP32, rank, width)) {
        throw std::invalid_argument("loop stack: tensor shape, dtype or alias mismatch");
    }
    const Gate first = gate(a, width), second = gate(b, width);
    const int hidden = width / streams;
    auto scope = workspace.scope();
    auto buffers = scratch(workspace, width, rank, columns, Entry);
    auto* normalized = static_cast<float*>(buffers.normalized.data);
    for (int column = 0; column < columns;) {
        const int count = std::min(kChunk, columns - column);
        const dim3 grid(streams, count);
        const auto offset = static_cast<std::size_t>(column) * width;
        const auto* x = static_cast<const bf16*>(base.data) + offset;
        const auto* m = static_cast<const bf16*>(previous.data) + offset;
        normalize<<<grid, kThreads, 0, stream>>>(m, static_cast<const float*>(state_norm.data),
                                                 width, hidden, normalized, k);
        CUDA_CHECK(cudaGetLastError());
        if constexpr (Entry) {
            normalize<<<grid, kThreads, 0, stream>>>(x, static_cast<const float*>(anchor_norm->data),
                                                     width, hidden, normalized + width, k);
            CUDA_CHECK(cudaGetLastError());
        }
        product(buffers.normalized, down, buffers.projected, count, stream);
        product(buffers.projected, up, buffers.delta, count, stream);
        apply<Entry><<<grid, kThreads, 0, stream>>>(x, normalized, static_cast<const float*>(buffers.delta.data),
                                                    width, hidden, first, second, static_cast<bf16*>(out.data) + offset,
                                                    preserve_gain);
        CUDA_CHECK(cudaGetLastError());
        column += count;
    }
}

// Qwen4's vLLM reference flattens the four HC streams before LoopCD.
// One block per token, with FP32 reductions and a single BF16 rounding.
__global__ void contrast(bf16* last, const bf16* first, int width, const std::uint8_t* mask,
                         int sequence_width) {
    if (mask && !mask[blockIdx.x / sequence_width]) { return; }
    __shared__ float sum_x[kThreads / kWarpSize], sum_y[kThreads / kWarpSize], scale;
    const auto offset = static_cast<std::size_t>(blockIdx.x) * width;
    last += offset;
    first += offset;
    float x2 = 0, y2 = 0;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const float x = __bfloat162float(last[i]);
        const float y = x + 0.15F * (x - __bfloat162float(first[i]));
        x2 = fmaf(x, x, x2);
        y2 = fmaf(y, y, y2);
    }
    x2 = block_reduce_sum<kThreads>(x2, sum_x);
    y2 = block_reduce_sum<kThreads>(y2, sum_y);
    if (threadIdx.x == 0) { scale = sqrtf(x2 / width + kEps) / sqrtf(y2 / width + kEps); }
    __syncthreads();
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const float x = __bfloat162float(last[i]);
        last[i] = __float2bfloat16((x + 0.15F * (x - __bfloat162float(first[i]))) * scale);
    }
}

// One CTA owns one token. All three passes have already updated their own
// recurrent histories, as in the Rapid-MLX NVIDIA path. Only the coda input changes.
__global__ void adaptive_exit(bf16* last, const bf16* first, const bf16* second) {
    constexpr int hidden = 2048, streams = 4, width = streams * hidden;
    __shared__ float sums[streams + 1][kThreads / kWarpSize], norm[streams];
    __shared__ int selected;
    const auto offset = static_cast<std::size_t>(blockIdx.x) * width;
    for (int pass = 0; pass < 2; ++pass) {
        const bf16* candidate = (pass ? second : first) + offset;
        float square[streams] = {};
        for (int i = threadIdx.x; i < hidden; i += kThreads) {
            #pragma unroll
            for (int s = 0; s < streams; ++s) {
                const float x = __bfloat162float(candidate[s * hidden + i]);
                square[s] = fmaf(x, x, square[s]);
            }
        }
        #pragma unroll
        for (int s = 0; s < streams; ++s) {
            const float total = block_reduce_sum<kThreads>(square[s], sums[s]);
            if (!threadIdx.x) { norm[s] = sqrtf(total) + 1.e-8F; }
        }
        __syncthreads();
        float magnitude = 0;
        for (int i = threadIdx.x; i < hidden; i += kThreads) {
            float component = 0;
            #pragma unroll
            for (int s = 0; s < streams; ++s) {
                component += __bfloat162float(candidate[s * hidden + i]) / norm[s];
            }
            magnitude = fmaf(component, component, magnitude);
        }
        magnitude = block_reduce_sum<kThreads>(magnitude, sums[streams]);
        if (!threadIdx.x) { selected = 4.F - 0.25F * magnitude <= (pass ? 2.607781F : 2.536153F); }
        __syncthreads();
        if (selected) {
            for (int i = threadIdx.x; i < width; i += kThreads) { last[offset + i] = candidate[i]; }
            return;
        }
    }
}

} // namespace

void loop_adaptive_exit(Tensor& last, const Tensor& first, const Tensor& second, cudaStream_t stream) {
    const int columns = last.ne[1];
    if (columns <= 0 || !matrix(last, DType::BF16, 8192, columns) ||
        !matrix(first, DType::BF16, 8192, columns) || !matrix(second, DType::BF16, 8192, columns) ||
        last.data == first.data || last.data == second.data || first.data == second.data) {
        throw std::invalid_argument("adaptive loop requires three distinct BF16 [8192,T] exits");
    }
    adaptive_exit<<<columns, kThreads, 0, stream>>>(static_cast<bf16*>(last.data),
        static_cast<const bf16*>(first.data), static_cast<const bf16*>(second.data));
    CUDA_CHECK(cudaGetLastError());
}

void loop_cd_hidden(Tensor& last, const Tensor& first, cudaStream_t stream,
                    const std::uint8_t* mask, int sequence_width) {
    const int width = last.ne[0], columns = last.ne[1];
    if (sequence_width <= 0 || columns % sequence_width || width <= 0 || columns <= 0 || !matrix(last, DType::BF16, width, columns) ||
        !matrix(first, DType::BF16, width, columns) || last.data == first.data) {
        throw std::invalid_argument("LoopCD requires distinct matching BF16 exit matrices");
    }
    contrast<<<columns, kThreads, 0, stream>>>(static_cast<bf16*>(last.data),
                                               static_cast<const bf16*>(first.data), width, mask, sequence_width);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t loop_stack_workspace_bytes(std::int32_t width, std::int32_t rank, std::int32_t columns) {
    WorkspaceLayoutBuilder layout;
    scratch(layout, width, rank, columns, true);
    return layout.peak_bytes();
}

void loop_stack_entry(const Tensor& anchor, const Tensor& previous, std::int32_t streams,
                      const LoopEntry& weights, Tensor& out, WorkspaceArena& workspace, cudaStream_t stream) {
    update<true>(anchor, previous, streams, weights.state_norm, &weights.anchor_norm,
                 weights.down, weights.up, weights.state_gate, weights.mix_gate, out, workspace, stream,
                 weights.preserve_state_gain);
}

void loop_stack_mix(Tensor& x, const Tensor& previous, std::int32_t streams,
                    const LoopMixer& weights, WorkspaceArena& workspace, cudaStream_t stream) {
    update<false>(x, previous, streams, weights.norm, nullptr, weights.down, weights.up,
                  weights.kappa, weights.gamma, x, workspace, stream);
}

} // namespace infernix::ops
