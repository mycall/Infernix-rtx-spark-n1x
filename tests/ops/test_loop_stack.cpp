#include "infernix/ops/loop.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cmath>
#include <span>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

std::vector<float> random_values(int count, unsigned seed, float low, float high) {
    std::vector<float> values(count);
    fill_uniform(values, seed, low, high);
    return values;
}

struct Parameter {
    std::vector<float> values;
    DeviceBuffer device;
    Tensor tensor;

    Parameter(int rows, int columns, unsigned seed, float low, float high)
        : values(random_values(rows * columns, seed, low, high)), device(to_device(values)),
          tensor(device.p, DType::FP32, {rows, columns}) {}
};

struct Gate {
    Parameter base, pass, remaining;
    Gate(int width, unsigned seed, bool shut)
        : base(width, 1, seed, shut ? 0.F : -.4F, shut ? 0.F : .4F),
          pass(width, 1, seed + 1, shut ? 0.F : .15F, shut ? 0.F : .21F),
          remaining(width, 1, seed + 2, shut ? 0.F : -.32F, shut ? 0.F : .11F) {}

    double operator()(int i) const {
        return std::tanh(double(base.values[i]) + pass.values[i] + remaining.values[i]);
    }
    ops::LoopGateRow row() const { return {base.tensor, pass.tensor, remaining.tensor}; }
};

// Standalone FP64 oracle over the represented residuals and weights. Each
// stage checks one complete native call, including its only BF16 store.
template <typename T>
double rms(std::span<const T> values) {
    double squares = 0;
    for (double v : values) { squares += v * v; }
    return std::sqrt(squares / values.size() + 1e-6);
}

std::vector<double> norm(std::span<const float> input, const Parameter& gain, int hidden) {
    std::vector<double> output(input.size());
    for (std::size_t start = 0; start < input.size(); start += hidden) {
        const double scale = rms(input.subspan(start, hidden));
        for (int i = 0; i < hidden; ++i) {
            output[start + i] = input[start + i] / scale * gain.values[start + i];
        }
    }
    return output;
}

std::vector<double> matvec(const Parameter& weight, const std::vector<double>& vector) {
    std::vector<double> output(weight.tensor.ne[1]);
    for (std::size_t row = 0; row < output.size(); ++row) {
        for (std::size_t k = 0; k < vector.size(); ++k) {
            output[row] += weight.values[row * vector.size() + k] * vector[k];
        }
    }
    return output;
}

struct Case {
    int width, hidden, rank, columns;
    std::vector<float> previous;
    DeviceBuffer previous_device;
    Tensor previous_tensor;
    WorkspaceArena workspace;

    static std::vector<float> stack(int h, int t, unsigned seed) {
        const int width = 4 * h;
        auto v = random_values(width * t, seed, -.8F, .8F);
        for (int i = 0; i < width * t; ++i) {
            // One nearly silent stream and three different, well separated RMS levels.
            const int s = (i % width) / h;
            v[i] *= s == 0 ? .0004F : static_cast<float>(1 << s);
        }
        round_to_bf16(v);
        return v;
    }

    Case(int h, int r, int t) : width(4 * h), hidden(h), rank(r), columns(t),
        previous(stack(h, t, 167)), previous_device(to_device_bf16(previous)),
        previous_tensor(previous_device.p, DType::BF16, {width, columns}),
        workspace(ops::loop_stack_workspace_bytes(width, rank, columns)) {}

    int run(bool entry, const std::vector<float>& base, std::vector<float>& next,
            unsigned seed, bool shut = false, bool preserve_gain = false) {
        const int k = entry ? 2 * width : width;
        Parameter state_gain(width, 1, seed, .71F, 1.25F), base_gain(width, 1, seed + 1, .59F, 1.18F);
        const float scale = 1.F / std::sqrt(float(k));
        Parameter down(k, rank, seed + 2, -scale, scale);
        Parameter up(rank, width, seed + 3, -.071F, .077F);
        Gate first(width, seed + 4, shut), second(width, seed + 8, shut);
        DeviceBuffer base_device = to_device_bf16(base);
        DeviceBuffer entry_out(entry ? base_device.bytes : 0);
        Tensor x(base_device.p, DType::BF16, {width, columns});
        Tensor out(entry ? entry_out.p : x.data, DType::BF16, {width, columns});
        const ops::LoopEntry e{state_gain.tensor, base_gain.tensor, down.tensor, up.tensor, first.row(), second.row(), preserve_gain};
        const ops::LoopMixer m{state_gain.tensor, down.tensor, up.tensor, first.row(), second.row()};
        if (entry) { ops::loop_stack_entry(x, previous_tensor, 4, e, out, workspace, nullptr); }
        else { ops::loop_stack_mix(x, previous_tensor, 4, m, workspace, nullptr); }
        const auto observed = from_device_bf16(out.data, base.size());
        std::vector<double> expected(base.size());
        bool detects_bypass = false;
        for (int t = 0; t < columns; ++t) {
            const auto b = std::span(base).subspan(t * width, width);
            const auto state = std::span(previous).subspan(t * width, width);
            const auto ns = norm(state, state_gain, hidden);
            auto inputs = ns;
            if (entry) {
                const auto na = norm(b, base_gain, hidden);
                inputs.insert(inputs.end(), na.begin(), na.end());
            }
            const auto delta = matvec(up, matvec(down, inputs));
            for (int s = 0; s < 4; ++s) {
                const double scale_b = rms(b.subspan(s * hidden, hidden));
                const double scale_ns = preserve_gain ? scale_b : scale_b / rms(std::span(ns).subspan(s * hidden, hidden));
                const double scale_delta = scale_b / rms(std::span(delta).subspan(s * hidden, hidden));
                for (int i = s * hidden; i < (s + 1) * hidden; ++i) {
                    const double direction = entry ? ns[i] * scale_ns - b[i] : b[i];
                    const double target = b[i] + first(i) * direction + second(i) * delta[i] * scale_delta;
                    expected[t * width + i] = target;
                    if (std::abs(b[i] - target) > 0.01 * std::abs(target) + .001) { detects_bypass = true; }
                }
            }
        }
        if (shut == detects_bypass) { throw std::runtime_error("loop fixture failed bypass sensitivity"); }
        const auto label = std::string(entry ? "loop entry " : "loop mixer ") + std::to_string(seed);
        // Half a BF16 ULP plus FP32 accumulation through the dot products and RMS matches.
        int failures = verify_pointwise(label, observed, expected,
                                        shut ? PointwiseCriterion{0, 0} : PointwiseCriterion{1e-5, .00395});
        if (columns > 1) {
            auto base_column = to_device_bf16(std::vector<float>(base.end() - width, base.end()));
            Tensor single_x(base_column.p, DType::BF16, {width, 1});
            Tensor single_m = previous_tensor.slice(1, columns - 1, 1);
            Tensor single_out(entry ? entry_out.p : base_column.p, DType::BF16, {width, 1});
            if (entry) { ops::loop_stack_entry(single_x, single_m, 4, e, single_out, workspace, nullptr); }
            else { ops::loop_stack_mix(single_out, single_m, 4, m, workspace, nullptr); }
            const auto alone = from_device_bf16(single_out.data, width);
            if (!std::equal(alone.begin(), alone.end(), observed.end() - width)) {
                throw std::runtime_error(label + ": single and batched columns differ");
            }
        }
        // Give the next fixture stage the actual represented BF16 input it will receive.
        next.resize(observed.size());
        std::transform(observed.begin(), observed.end(), next.begin(),
                       [](double v) { return static_cast<float>(v); });
        return failures;
    }
};

int check_loop_cd() {
    constexpr int width = 8192, columns = 4;
    auto x = random_values(width * columns, 117, -1.F, 1.F);
    auto first = random_values(width * columns, 118, -1.F, 1.F);
    for (int i = 0; i < width; ++i) {
        if (i < width / 4) { first[i] *= 10.F; } // distinguish global and per-stream RMS
        x[width + i] = 0;
        first[2 * width + i] = x[2 * width + i];
        x[3 * width + i] *= .001F;
    }
    round_to_bf16(x);
    round_to_bf16(first);
    auto xd = to_device_bf16(x);
    auto fd = to_device_bf16(first);
    Tensor last(xd.p, DType::BF16, {width, columns});
    Tensor ref(fd.p, DType::BF16, {width, columns});
    ops::loop_cd_hidden(last, ref, nullptr);
    std::vector<double> expected(x.size());
    for (int t = 0; t < columns; ++t) {
        const auto a = std::span<const float>(x).subspan(t * width, width);
        auto y = std::span(expected).subspan(t * width, width);
        for (int i = 0; i < width; ++i) { y[i] = a[i] + .15 * (double(a[i]) - first[t * width + i]); }
        const double scale = rms(a) / rms<double>(y);
        for (auto& v : y) { v *= scale; }
    }
    const auto all = from_device_bf16(xd.p, x.size());
    DeviceBuffer mask(columns);
    for (const int sequence_width : {1, 2}) {
        for (int active = 0; active < 2; ++active) {
            std::uint8_t flags[columns]{};
            for (int b = 0; b < columns / sequence_width; ++b) { flags[b] = (b % 2 == active); }
            mask.copy_from_host(flags, sizeof(flags));
            auto mixed = to_device_bf16(x);
            Tensor batch(mixed.p, DType::BF16, {width, columns});
            ops::loop_cd_hidden(batch, ref, nullptr, static_cast<const std::uint8_t*>(mask.p), sequence_width);
            const auto observed = from_device_bf16(mixed.p, x.size());
            for (int i = 0; i < width * columns; ++i) {
                if (observed[i] != (flags[i / width / sequence_width] ? all[i] : x[i])) {
                    throw std::runtime_error("LoopCD crossed a sequence boundary");
                }
            }
        }
    }
    return verify_pointwise("LoopCD first exit", all, expected, PointwiseCriterion{1e-6, .00395});
}

void check_adaptive_exit() {
    constexpr int hidden = 2048, width = 4 * hidden, columns = 65;
    auto first = random_values(width * columns, 121, -1.F, 1.F);
    auto second = random_values(width * columns, 122, -1.F, 1.F);
    auto last = random_values(width * columns, 123, -1.F, 1.F);
    // Correlated streams on either side of both thresholds, plus zero and opposite streams.
    for (int t = 0; t < columns; ++t) {
        for (int s = 0; s < 4; ++s) {
            for (int j = 0; j < hidden; ++j) {
                const int i = t * width + s * hidden + j;
                const float common = j % 2 ? 1.F : -1.F;
                first[i] = t == 0 ? 0.F : first[i] + common * ((t % 8) * .06F);
                second[i] = t == 0 ? (s < 2 ? common : -common) :
                            second[i] + common * (((t / 8) % 8) * .06F);
            }
        }
    }
    round_to_bf16(first);
    round_to_bf16(second);
    round_to_bf16(last);
    auto score = [](const float* x) {
        double sum[2048]{};
        for (int s = 0; s < 4; ++s, x += hidden) {
            double square = 0;
            for (int j = 0; j < hidden; ++j) { square += double(x[j]) * x[j]; }
            for (int j = 0; j < hidden; ++j) { sum[j] += x[j] / (std::sqrt(square) + 1.e-8); }
        }
        double result = 4;
        for (double component : sum) { result -= component * component / 4; }
        return result;
    };
    auto a = to_device_bf16(first), b = to_device_bf16(second), c = to_device_bf16(last);
    Tensor x(a.p, DType::BF16, {width, columns}), y(b.p, DType::BF16, {width, columns});
    Tensor z(c.p, DType::BF16, {width, columns});
    ops::loop_adaptive_exit(z, x, y, nullptr);
    const auto output = from_device_bf16(c.p, last.size());
    int counts[3]{};
    for (int t = 0; t < columns; ++t) {
        const auto start = width * t;
        const int pass = score(first.data() + start) <= 2.536153 ? 0 :
                         score(second.data() + start) <= 2.607781 ? 1 : 2;
        ++counts[pass];
        const auto& expected = pass == 0 ? first : pass == 1 ? second : last;
        for (int j = start; j < start + width; ++j) {
            if (output[j] != expected[j]) { throw std::runtime_error("wrong adaptive exit column"); }
        }
    }
    for (int count : counts) { if (!count) { throw std::runtime_error("missing adaptive exit case"); } }
}

int run_case(int hidden, int rank, int columns, bool stress) {
    Case fixture(hidden, rank, columns);
    auto x = Case::stack(hidden, columns, 91);
    std::vector<float> next;
    int failures = fixture.run(true, x, next, 100);
    for (int i = 0; i < (stress ? 4 : 1); ++i) {
        x.swap(next);
        failures += fixture.run(false, x, next, 200 + 20 * i);
    }
    failures += fixture.run(true, x, next, 700, false, true);
    if (stress) {
        failures += fixture.run(true, x, next, 710, true);
        failures += fixture.run(false, x, next, 720, true);
    }
    return failures;
}

} // namespace

INFERNIX_OP_TEST(loop_stack) {
    if (cuda_unavailable()) { return 77; }
    check_adaptive_exit();
    int failures = check_loop_cd();
    failures += run_case(2048, 128, 1, false);
    failures += run_case(2048, 128, 9, false);
    failures += run_case(37, 11, 65, true);
    return failures ? 1 : 0;
}
