// Follow the model's real pass-row selection and visit transitions with synthetic block outputs.
// Compare every entry, mixer and coda input independently, before an error can be hidden by a block.
#include "models/qwen4_exp/execution/loop_execution.h"
#include "ops/op_tester.h"
#include "models/qwen3_5/program/prefix/block_keys.h"

#include <array>
#include <cmath>
#include <stdexcept>

namespace {
using namespace infernix;
namespace q4 = infernix::models::qwen4_exp;
namespace ex = q4::execution;
constexpr int H = 3, W = 4 * H, R = 2;
using Stack = std::array<double, W>;

struct Weights {
    std::vector<DeviceBuffer> buffers;
    std::vector<Tensor> tensors;
    template <class MakeValue>
    q4::WeightId add(int columns, int rows, MakeValue value) {
        std::vector<float> data;
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < columns; ++col) { data.push_back(value(row, col)); }
        }
        q4::WeightId id{buffers.size()};
        buffers.push_back(test::to_device(data));
        tensors.emplace_back(buffers.back().p, DType::FP32, std::initializer_list<std::int32_t>{columns, rows});
        return id;
    }
    q4::LoopGateWeights gate(int label) {
        return {add(W, 1, [label](int, int) { return label / 32.F; }),
                add(W, 7, [](int row, int) { return (1 + 6 * row) / 16.F; }),
                add(W, 7, [](int row, int) { return (1 - 10 * row) / 32.F; })};
    }
    q4::LoopWeights make() {
        const auto gain = add(W, 1, [](int, int) { return 1.F; });
        const auto entry_down = add(2 * W, R, [](int row, int col) {
            return col == row ? 1.F : col == W + row ? .25F : 0.F;
        });
        const auto mixer_down = add(W, R, [](int row, int col) { return col == row ? 1.F : 0.F; });
        const auto up = add(R, W, [](int row, int col) {
            return col == row % R ? (row % 3 == 0 ? -1.F : 1.F) : 0.F;
        });
        q4::LoopWeights weights;
        weights.entry = {gain, gain, entry_down, up, gate(1), gate(2)};
        for (int i = 0; i < 4; ++i) {
            weights.mixers[i] = {gain, mixer_down, up, gate(3 + 2 * i), gate(4 + 2 * i)};
        }
        return weights;
    }
};

double rms(const Stack& v, int stream) {
    double sum = 0;
    for (int i = stream * H; i < (stream + 1) * H; ++i) { sum += v[i] * v[i]; }
    return std::sqrt(sum / H + 1e-6);
}

// Analytical low-rank product for these sparse matrices. The entry reads two normalized
// coordinates from both state and anchor; the mixer reads the previous core exit alone.
Stack oracle(const Stack& base, const Stack& previous, bool entry, int label, int pass, bool v22 = false) {
    Stack delta{}, normed{}, result{};
    const int p = pass - 1, rem = 2 - pass;
    const auto gate = [=](int id) { return std::tanh(id / 32. + (1 + 6 * p) / 16. + (1 - 10 * rem) / 32.); };
    for (int i = 0; i < W; ++i) {
        normed[i] = previous[i] / rms(previous, i / H);
        const int coord = i % R;
        const double a = previous[coord] / rms(previous, 0);
        const double b = entry ? .25 * base[coord] / rms(base, 0) : 0.;
        delta[i] = (i % 3 == 0 ? -1. : 1.) * (a + b);
    }
    for (int i = 0; i < W; ++i) {
        const int s = i / H;
        const double scale = rms(base, s);
        const double dir = entry ? normed[i] * scale / (v22 ? 1. : rms(normed, s)) - base[i] : base[i];
        result[i] = base[i] + gate(label) * dir + gate(label + 1) * delta[i] * scale / rms(delta, s);
    }
    return result;
}

bool matches(double expected, double observed) {
    return std::abs(observed - expected) <= 2e-6 + .00395 * std::abs(expected);
}

void distinguish(const Stack& expected, const Stack& wrong) {
    if (std::equal(expected.begin(), expected.end(), wrong.begin(), matches)) {
        throw std::runtime_error("loop schedule fixture does not distinguish an incorrect pass or state");
    }
}

void check_effort_and_cache() {
    namespace q35 = infernix::models::qwen3_5;
    PromptOptions opts;
    if (q35::use_loop_cd(opts)) { throw std::runtime_error("unset effort enabled LoopCD"); }
    for (const auto effort : {ReasoningEffort::None, ReasoningEffort::Minimal, ReasoningEffort::Low,
                              ReasoningEffort::Medium, ReasoningEffort::High, ReasoningEffort::XHigh,
                              ReasoningEffort::Max}) {
        opts.reasoning_effort = effort;
        opts.enable_thinking = true;
        const bool expected = effort == ReasoningEffort::High || effort == ReasoningEffort::XHigh;
        if (q35::use_loop_cd(opts) != expected) { throw std::runtime_error("incorrect LoopCD effort"); }
        opts.enable_thinking = false;
        if (q35::use_loop_cd(opts)) { throw std::runtime_error("disabled thinking enabled LoopCD"); }
    }
    q35::PreparedPromptData prompt;
    prompt.token_ids.assign(128, 7);
    std::vector<std::uint64_t> off, on, extras;
    q35::detail::prompt_block_keys(prompt, off, extras);
    if (!extras.empty()) { throw std::runtime_error("ordinary prompt has extra keys"); }
    prompt.loop_cd = true;
    q35::detail::prompt_block_keys(prompt, on, extras);
    if (extras.size() != 2 || extras.back() != prompt.cache_extra(0) || on[0] == off[0] || on[1] == off[1]) {
        throw std::runtime_error("LoopCD prefix cache isolation failed");
    }
}

void run(bool cd) {
    q4::TextConfig c;
    c.hidden_size = H;
    c.hc.streams = 4;
    c.num_hidden_layers = 40;
    c.loop_passes = 3;
    c.loop_cd = cd;
    c.loop_v22 = cd;
    c.compact_layer_indices.resize(40);
    for (int layer = 0; layer < 40; ++layer) {
        c.layer_types.push_back(layer % 4 == 3 ? q4::MixerKind::Attention : q4::MixerKind::Gdn);
    }
    Weights fixture;
    const auto weights = fixture.make();
    const auto passes = ex::prepare_loop_passes(c, weights, [&](q4::WeightId id) { return fixture.tensors.at(id.index); });
    WorkspaceArena workspace(ops::loop_stack_workspace_bytes(W, R, 1));
    DeviceBuffer dx(W * 2), da(W * 2), dm(W * 2);
    Tensor x(dx.p, DType::BF16, {W, 1}), a(da.p, DType::BF16, {W, 1}), m(dm.p, DType::BF16, {W, 1});
    DeviceBuffer df(W * 2);
    Tensor first(df.p, DType::BF16, {W, 1});
    Stack state{}, anchor{}, previous{}, older{};
    std::array<std::uint16_t, W> words{};
    dx.fill();
    int visit = 0;
    const auto block = [&](int layer, int pass) {
        Stack expected = state;
        if (layer == 12 && pass == 0) { anchor = state; }
        const bool update = pass > 0 && (layer == 12 || layer == 15 || layer == 19 || layer == 23 || layer == 27);
        if (update) {
            const bool entry = layer == 12;
            if (entry) { older = previous; previous = state; }
            const auto& base = entry ? anchor : state;
            const int label = entry ? 1 : 3 + 2 * ((layer - 15) / 4);
            expected = oracle(base, previous, entry, label, pass, cd);
            distinguish(expected, state); // bypass
            distinguish(expected, oracle(base, previous, entry, label, 3 - pass)); // swapped pass and remaining rows
            if (!entry) { distinguish(expected, oracle(base, state, false, label, pass)); }
            if (pass == 2) { distinguish(expected, oracle(base, older, entry, label, pass)); }
        }
        if (cd && layer == 28) {
            // At coda entry older holds pass one's exit, previous holds pass two's.
            double x2 = 0, y2 = 0;
            for (int i = 0; i < W; ++i) {
                expected[i] += .15 * (state[i] - older[i]);
                x2 += state[i] * state[i];
                y2 += expected[i] * expected[i];
            }
            for (auto& y : expected) { y *= std::sqrt((x2 / W + 1e-6) / (y2 / W + 1e-6)); }
            distinguish(expected, state);
        }
        ex::apply_loop_visit(c, passes, visit, x, a, m, first, workspace, nullptr);
        const auto actual = test::from_device_bf16(dx, W);
        for (int i = 0; i < W; ++i) {
            // Only adapter and LoopCD updates may round to BF16.
            if ((update || (cd && layer == 28)) ? !matches(expected[i], actual[i]) : expected[i] != actual[i]) {
                throw std::runtime_error("loop schedule differs at visit " + std::to_string(visit) +
                                         ", block " + std::to_string(layer) + ", element " + std::to_string(i));
            }
            // A deterministic stand-in for the block. Unequal stream norms and a
            // rotation ensure distinct inputs across pass boundaries and mixer layers.
            const double y = .5 * actual[(i + 1) % W] + ((i % 3) - 1) * ((i / H) + 1) / 2. +
                             ((3 * layer + i * i) % 11 - 5) / 4.;
            words[i] = test::f32_to_bf16(static_cast<float>(y));
            state[i] = test::bf16_to_f32(words[i]);
        }
        dx.copy_from_host(words.data(), dx.bytes);
        ++visit;
    };
    for (int layer = 0; layer < 12; ++layer) { block(layer, 0); }
    for (int p = 0; p < 3; ++p) {
        for (int layer = 12; layer < 28; ++layer) { block(layer, p); }
    }
    for (int layer = 28; layer < 40; ++layer) { block(layer, 0); }
    if (static_cast<std::uint32_t>(visit) != ex::visit_count(c)) { throw std::runtime_error("loop visit count"); }
}
} // namespace

int main() {
    if (infernix::test::cuda_unavailable()) { return 77; }
    try { check_effort_and_cache(); run(false); run(true); }
    catch (const std::exception& error) { std::fprintf(stderr, "%s\n", error.what()); return 1; }
    return 0;
}
