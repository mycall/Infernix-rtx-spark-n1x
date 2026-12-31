#pragma once

#include "core/arena.h"
#include "core/tensor.h"

namespace infernix::ops {

// Selected, contiguous FP32 [W] vectors. g = tanh(base + pass + remaining).
struct LoopGateRow {
    Tensor base, pass, remaining;
};

struct LoopEntry {
    Tensor state_norm, anchor_norm, down, up;
    LoopGateRow state_gate, mix_gate;
    bool preserve_state_gain = false; // v2.2 uses ns*rms(anchor) instead of match(ns,anchor)
};

struct LoopMixer {
    Tensor norm, down, up;
    LoopGateRow kappa, gamma;
};

// Each column is a token's native contiguous BF16 stack [W,T], W = streams * hidden.
// rms(v) is sqrt(mean(v^2) + 1e-6) per hidden-wide stream. match(v,b) is
// v*rms(b)/rms(v). Norm vectors are full FP32 multipliers [W]. The dot products
// cross all streams, with FP32 down [input width,rank], up [rank,W], ne[0]
// contiguous. Evaluate in FP32 and round once to BF16 at the native layer boundary.
// A column's summation order is independent of batch width and column position.
[[nodiscard]] std::size_t loop_stack_workspace_bytes(std::int32_t width, std::int32_t rank,
                                                     std::int32_t columns);

// ns = previous/rms(previous)*state_norm, na = anchor/rms(anchor)*anchor_norm.
// delta = up^T down^T [ns;na]. out = anchor + g_state*(match(ns,anchor)-anchor)
// + g_mix*match(delta,anchor). The output must be disjoint from all inputs.
void loop_stack_entry(const Tensor& anchor, const Tensor& previous, std::int32_t streams,
                      const LoopEntry& weights, Tensor& out, WorkspaceArena& workspace,
                      cudaStream_t stream);

// Extrapolate from the first core exit and preserve the final exit's RMS over the full column.
// Optional device mask has one byte per sequence of consecutive columns.
void loop_cd_hidden(Tensor& last, const Tensor& first, cudaStream_t stream,
                    const std::uint8_t* mask = nullptr, int sequence_width = 1);

// Rapid-MLX vLLM Auto. Three distinct BF16 [8192,T] core exits. For each token, let
// u_i = stream_i / (L2(stream_i) + 1e-8) for its four 2048-wide streams. Select
// the first exit if 4 - ||sum(u_i)||^2/4 <= 2.536153, otherwise the second at
// <= 2.607781, otherwise keep last. FP32 reductions, exact BF16 column copy.
void loop_adaptive_exit(Tensor& last, const Tensor& first, const Tensor& second, cudaStream_t stream);

// n = previous/rms(previous)*norm, delta = up^T down^T n.
// x <- x + g_kappa*x + g_gamma*match(delta,x). Only x is updated, in place.
void loop_stack_mix(Tensor& x, const Tensor& previous, std::int32_t streams,
                    const LoopMixer& weights, WorkspaceArena& workspace, cudaStream_t stream);

} // namespace infernix::ops
