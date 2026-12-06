#pragma once

#include "core/device.h"
#include "models/qwen4_exp/execution/forward.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace infernix::test {

// Check the real A3B companion's packed features. The reference observes raw
// attention inputs without enabling feature capture. Slots/rows are disjoint
// between arms and carry the same token history into the next call.
inline void check_loop_feature_call(models::qwen4_exp::execution::Forward& forward, DeviceContext& device,
                                    const models::qwen4_exp::TextConfig& config,
                                    const models::qwen4_exp::DFlash2Config& drafter,
                                    const models::qwen4_exp::execution::ForwardBatch& reference_batch,
                                    models::qwen4_exp::execution::ForwardBatch actual_batch, bool prefill) {
    namespace q4 = models::qwen4_exp;
    const std::vector<std::uint32_t> ids{19, 23, 27, 31, 35};
    if (config.num_hidden_layers != 40 || config.loop_passes != 3 || !drafter.causal ||
        drafter.target_layer_ids != ids) {
        throw std::invalid_argument("loop feature oracle requires the three-pass A3B and its causal DFlash2 companion");
    }
    const int columns = reference_batch.ids.ne[0];
    if (prefill ? columns < 2 : columns != 1) {
        throw std::invalid_argument("loop feature oracle requires a multi-token prompt and one decode token");
    }
    const int captured = prefill ? columns - 1 : 1; // suffix packing starts at a nonzero column in prefill
    const int h = static_cast<int>(config.hidden_size), w = static_cast<int>(config.residual_width());
    const int s = static_cast<int>(config.hc.streams);
    const int taps = static_cast<int>(ids.size());
    const std::size_t bytes = static_cast<std::size_t>(h) * columns * sizeof(std::uint16_t);
    const std::size_t stack_bytes = bytes * s;
    DeviceBuffer stacks(3 * stack_bytes);
    auto* ptr = static_cast<std::byte*>(stacks.p);
    Tensor residual(ptr, DType::BF16, {w, columns});
    Tensor anchor(ptr + stack_bytes, DType::BF16, {w, columns});
    Tensor previous(ptr + 2 * stack_bytes, DType::BF16, {w, columns});

    // Explicit visit numbers derived from the trained schedule: [0..11],
    // [12..27] three times, [28..39]. The first four observations are negative
    // controls for selecting the first or second instance of blocks 20 and 24.
    constexpr std::array<int, 9> observed_visits{20, 24, 36, 40, 52, 56, 60, 64, 68};
    DeviceBuffer observations(bytes * observed_visits.size());
    observations.fill(0xff, device.stream);
    std::vector<Tensor> raw(config.num_hidden_layers);
    // The split prefill path computes the MoE output and performs the residual
    // injection separately. Select that same arithmetic in the reference walk.
    DeviceBuffer moe_copy(prefill ? bytes : 0);
    std::vector<Tensor> moe_taps(config.num_hidden_layers, Tensor(moe_copy.p, DType::BF16, {h, columns}));
    q4::execution::ForwardTap tap;
    if (prefill) { tap.moe_outputs = &moe_taps; }
    forward.begin_call(reference_batch, nullptr);
    forward.embed(reference_batch, residual);
    for (int visit = 0; visit < 72; ++visit) {
        forward.enter_loop_visit(visit, residual, anchor, previous);
        const auto pos = std::find(observed_visits.begin(), observed_visits.end(), visit);
        if (pos == observed_visits.end()) {
            tap.mixer_inputs = nullptr;
            forward.layer(visit, reference_batch, residual, prefill ? &tap : nullptr);
        } else {
            const auto slot = static_cast<std::size_t>(pos - observed_visits.begin());
            // Only one visit is observed by this call. Its position in the
            // reference is independent of the engine's physical layer mapping.
            const Tensor capture(static_cast<std::byte*>(observations.p) + bytes * slot, DType::BF16, {h, columns});
            std::fill(raw.begin(), raw.end(), capture);
            tap.mixer_inputs = &raw;
            forward.layer(visit, reference_batch, residual, &tap);
        }
    }

    DeviceBuffer packed(static_cast<std::size_t>(taps) * h * captured * sizeof(std::uint16_t));
    packed.fill(0xff, device.stream); // an unwritten or misplaced word must be observable
    actual_batch.draft_features = Tensor(packed.p, DType::BF16, {taps * h, captured});
    if (prefill) {
        // The layer-major planner calls layer_mixer / layer_moe independently.
        DeviceBuffer moe(bytes), injections(static_cast<std::size_t>(s) * columns * sizeof(float));
        Tensor xm(moe.p, DType::BF16, {h, columns}), inject(injections.p, DType::FP32, {s, columns});
        forward.begin_call(actual_batch, nullptr);
        forward.embed(actual_batch, residual);
        for (int visit = 0; visit < 72; ++visit) {
            forward.begin_call(actual_batch, nullptr);
            forward.enter_loop_visit(visit, residual, anchor, previous);
            forward.layer_mixer(visit, actual_batch, residual, xm, inject);
            forward.begin_call(actual_batch, nullptr);
            forward.layer_moe(visit, actual_batch, xm, inject, residual, columns);
        }
    } else {
        const int vocab = static_cast<int>(config.vocab_size);
        DeviceBuffer output(static_cast<std::size_t>(vocab) * sizeof(float));
        Tensor logits(output.p, DType::FP32, {vocab, 1});
        forward.run(actual_batch, logits);
    }
    device.synchronize();
    std::vector<std::uint16_t> host(observations.bytes / 2), actual(packed.bytes / 2);
    observations.copy_to_host(host.data(), observations.bytes);
    packed.copy_to_host(actual.data(), packed.bytes);
    for (int i = 0; i < taps; ++i) {
        const auto stride = static_cast<std::size_t>(h) * columns;
        const auto column_offset = static_cast<std::size_t>(columns - captured) * h;
        const auto reference = host.begin() + (4 + i) * stride + column_offset;
        if (std::any_of(reference, reference + captured * h,
                        [](std::uint16_t word) { return (word & 0x7f80U) == 0x7f80U; })) {
            throw std::runtime_error("loop feature oracle: missing or nonfinite reference attention input");
        }
        if (i < 2) {
            for (int earlier : {i, i + 2}) {
                const auto alternative = host.begin() + earlier * stride + column_offset;
                if (std::equal(reference, reference + captured * h, alternative)) {
                    throw std::runtime_error("loop feature oracle: repeated visits have indistinguishable inputs");
                }
            }
        }
        for (int t = 0; t < captured; ++t) {
            const auto want = reference + t * h;
            const auto got = actual.begin() + (static_cast<std::size_t>(t) * taps + i) * h;
            const auto diff = std::mismatch(want, want + h, got);
            if (diff.first != want + h) {
                std::fprintf(stderr, "%s tap %u visit %d column %d channel %td: expected %04x, got %04x\n",
                             prefill ? "prefill" : "decode", ids[i], observed_visits[4 + i], t,
                             diff.first - want, static_cast<unsigned>(*diff.first), static_cast<unsigned>(*diff.second));
                throw std::runtime_error("DFlash2 next attention input differs from its expected visit");
            }
        }
    }
    std::printf("%s: %d columns, all five DFlash2 taps equal the expected BF16 attention inputs\n",
                prefill ? "prefill" : "decode", captured);
}

} // namespace infernix::test
