#pragma once

#include "core/device.h"
#include "models/qwen4_exp/execution/loop_visits.h"
#include "models/qwen4_exp/execution/parameters.h"

namespace infernix::models::qwen4_exp::execution {

// The pass-conditioned rows are views into the immutable FP32 overlay.
template <typename GetTensor>
std::vector<Parameters::LoopPass> prepare_loop_passes(const TextConfig& c, const LoopWeights& weights,
                                                      GetTensor tensor) {
    std::vector<Parameters::LoopPass> loop;
    const auto width = static_cast<std::int32_t>(c.residual_width());
    const auto vec = [&](WeightId id) { return tensor(id).view({width}); };
    const auto row = [&](WeightId id, std::uint32_t slot) {
        const Tensor all = tensor(id);
        return all.view({width, static_cast<std::int32_t>(all.numel() / width)})
            .slice(1, static_cast<std::int32_t>(slot), 1).view({width});
    };
    for (std::uint32_t pass = 1; pass < c.loop_passes; ++pass) {
        const auto gate = [&](const auto& g) {
            return ops::LoopGateRow{vec(g.base), row(g.pass, pass - 1), row(g.remaining, c.loop_passes - 1 - pass)};
        };
        const auto& e = weights.entry;
        Parameters::LoopPass params;
        params.entry = {vec(e.state_norm), vec(e.anchor_norm), tensor(e.down), tensor(e.up),
                        gate(e.state_gate), gate(e.mix_gate), c.loop_v22};
        for (std::size_t i = 0; i < params.mixers.size(); ++i) {
            const auto& m = weights.mixers[i];
            params.mixers[i] = {vec(m.norm), tensor(m.down), tensor(m.up), gate(m.kappa), gate(m.gamma)};
        }
        loop.push_back(params);
    }
    return loop;
}

inline void apply_loop_visit(const TextConfig& config, const std::vector<Parameters::LoopPass>& passes,
                             std::uint32_t visit, Tensor& residual, Tensor& anchor, Tensor& previous, Tensor& first_exit,
                             WorkspaceArena& workspace, cudaStream_t stream,
                             const std::uint8_t* mask = nullptr, int width = 1) {
    const auto v = layer_visit(config, visit);
    const auto streams = static_cast<std::int32_t>(config.hc.streams);
    // The first exit is distinct from both the pre-core anchor and the penultimate exit.
    if (v.layer == kLoopStart + kLoopLayers) {
        if (config.loop_adaptive) {
            ops::loop_adaptive_exit(residual, first_exit, previous, stream);
        } else if (config.loop_cd) {
            ops::loop_cd_hidden(residual, first_exit, stream, mask, width);
        }
    }
    if (v.layer == kLoopStart) {
        if (config.needs_first_exit() && v.pass == 1) {
            CUDA_CHECK(cudaMemcpyAsync(first_exit.data, residual.data, residual.bytes(), cudaMemcpyDeviceToDevice, stream));
        }
        Tensor& saved = v.pass == 0 ? anchor : previous;
        CUDA_CHECK(cudaMemcpyAsync(saved.data, residual.data, residual.bytes(), cudaMemcpyDeviceToDevice, stream));
        if (v.pass > 0) {
            auto scope = workspace.scope();
            ops::loop_stack_entry(anchor, previous, streams, passes.at(v.pass - 1).entry, residual,
                                  workspace, stream);
        }
    }
    if (v.pass > 0 && config.layer_types[v.layer] == MixerKind::Attention) {
        const auto mixer = (v.layer - kLoopStart) / 4;
        auto scope = workspace.scope();
        ops::loop_stack_mix(residual, previous, streams, passes.at(v.pass - 1).mixers.at(mixer),
                            workspace, stream);
    }
}

} // namespace infernix::models::qwen4_exp::execution
