#pragma once

#include "models/qwen4_exp/config.h"

namespace infernix::models::qwen4_exp::execution {

// The published A3B adapter repeats the sixteen stored blocks [12, 28).
// Weights and expert residency use layer. Histories and snapshot events use visit.
inline constexpr std::uint32_t kLoopStart = 12;
inline constexpr std::uint32_t kLoopLayers = 16;

inline std::uint32_t visit_count(const TextConfig& c) {
    return c.num_hidden_layers + (c.loop_passes - 1) * kLoopLayers;
}

struct LayerVisit {
    std::uint32_t layer;
    std::uint32_t pass;
    std::uint32_t compact;
    bool final_visit;
};

inline LayerVisit layer_visit(const TextConfig& c, std::uint32_t visit) {
    if (c.loop_passes == 1 || visit < kLoopStart) {
        return {visit, 0, c.compact_layer_indices[visit], true};
    }
    const auto offset = visit - kLoopStart;
    const bool core = offset < c.loop_passes * kLoopLayers;
    const auto extra = core ? offset / kLoopLayers : c.loop_passes - 1;
    const auto layer = visit - extra * kLoopLayers;
    // Four groups of three GDN blocks and one sparse-attention block per extra pass.
    const auto histories = c.layer_types[layer] == MixerKind::Gdn ? 12U : 4U;
    return {layer, core ? extra : 0U, c.compact_layer_indices[layer] + extra * histories,
            !core || extra + 1 == c.loop_passes};
}

// Drafter taps name stored layers. Their target KV and recurrent state belong to
// the final visit, including for layers after the repeated core.
inline LayerVisit final_layer_visit(const TextConfig& c, std::uint32_t layer) {
    const auto extra = layer < kLoopStart ? 0U : (c.loop_passes - 1) * kLoopLayers;
    return layer_visit(c, layer + extra);
}

} // namespace infernix::models::qwen4_exp::execution
