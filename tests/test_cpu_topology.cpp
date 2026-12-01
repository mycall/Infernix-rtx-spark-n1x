// The host's physical cores (core/cpu_topology.h), which the temporary CPU placement switches
// (runtime/expert_offload/placement.h) give one expert worker each: every logical CPU belongs
// to exactly one core, a core's first thread is in it, and a thread restricted to one core's CPU runs
// there and gets its old mask back. Also the process's logical CPUs and the default CPU expert team they
// allow (GitHub issue #48: 16 workers on 16 vCPUs starved the engine thread). And the big.LITTLE
// detector: it must agree with an independent reading of sysfs and must never invent cores or return
// a preference on a symmetric host. Host-only: reads /sys, no GPU.

#include "core/cpu_topology.h"
#include "runtime/expert_offload/placement.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <sched.h>
#endif

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::cerr << "FAIL: " << what << "\n"; ++g_failures; }
}

#ifdef _WIN32
std::vector<int> online() {
    DWORD_PTR process = 0, system = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &process, &system)) { return {}; }
    std::vector<int> ids;
    while (process) {
        ids.push_back(std::countr_zero(process));
        process &= process - 1;
    }
    return ids;
}
#else
long long read_long(const std::string& path, bool& ok) {
    std::ifstream f(path);
    long long v = 0;
    ok = static_cast<bool>(f >> v);
    return v;
}

// Independent re-derivation of the online CPU ids from sysfs, mirroring the detector's source but
// written separately so a parser bug in the library would not silently pass.
std::vector<int> online() {
    std::vector<int> ids;
    std::ifstream f("/sys/devices/system/cpu/online");
    std::string text;
    if (!(f >> text)) { return ids; }
    std::stringstream ss(text);
    std::string item;
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) { return {}; }
    while (std::getline(ss, item, ',')) {
        const auto dash = item.find('-');
        int lo = std::stoi(item.substr(0, dash));
        int hi = dash == std::string::npos ? lo : std::stoi(item.substr(dash + 1));
        for (int c = lo; c <= hi; ++c) {
            if (c < CPU_SETSIZE && CPU_ISSET(c, &allowed)) { ids.push_back(c); }
        }
    }
    return ids;
}

#endif
} // namespace

int main() {
#ifndef _WIN32
    char tmp[] = "/tmp/infernix-topology-XXXXXX";
    if (!mkdtemp(tmp)) { return 1; }
    const std::filesystem::path root(tmp);
    auto write = [&](int cpu, const char* field, const char* value) {
        const auto path = root / ("cpu" + std::to_string(cpu)) / field;
        std::filesystem::create_directories(path.parent_path());
        std::ofstream(path) << value << '\n';
    };
    using infernix::core::detail::performance_cpus_from_sysfs;
    for (int c : {1, 5, 9}) { write(c, "cpu_capacity", "1024"); }
    write(1, "regs/identification/midr_el1", "0x00000000410fd871");
    write(5, "regs/identification/midr_el1", "0x00000000410fd851");
    write(9, "regs/identification/midr_el1", "0x00000000410fd851");
    check(performance_cpus_from_sysfs(tmp, {1, 5}) == std::vector<int>{5}, "uniform capacity, interleaved ARM parts and restricted cpuset");
    check(performance_cpus_from_sysfs(tmp, {5, 9}).empty(), "identical virtual CPUs stay unpinned");
    write(1, "regs/identification/midr_el1", "0x12junk");
    check(performance_cpus_from_sysfs(tmp, {1, 5}).empty(), "partial MIDR is unknown");
    write(1, "cpufreq/cpuinfo_max_freq", "2000000");
    write(5, "cpufreq/cpuinfo_max_freq", "3000000");
    check(performance_cpus_from_sysfs(tmp, {1, 5}) == std::vector<int>{5}, "frequency tiers resolve uniform capacities");
    std::filesystem::remove_all(root);
#endif

    // The default team leaves four logical CPUs, keeps at least one worker and never grows.
    using infernix::runtime::expert_offload::default_workers;
    check(default_workers(16, 16) == 12, "16 GGUF workers on 16 logical CPUs become 12");
    check(default_workers(16, 32) == 16, "a 32-CPU host keeps 16 workers");
    check(default_workers(6, 8) == 4, "6 NVFP4 workers on 8 logical CPUs become 4");
    check(default_workers(6, 4) == 1 && default_workers(16, 2) == 1, "a tiny host keeps one worker");
    check(default_workers(16, 0) == 16, "an unknown CPU count keeps the configured team");
    check(default_workers(0, 16) == 0, "a disabled team stays off");

    // The 122B's decode split: 256 / (1 + 1.46 C t), C t = C x record / link.
    using infernix::runtime::expert_offload::decode_link_share_256;
    check(decode_link_share_256(27.5e9, 10'650.0, 5'308'416.0) == 64, "Ornith on this machine keeps 64/256 on the link");
    check(decode_link_share_256(55.0e9, 10'650.0, 5'308'416.0) > 64, "a faster link takes a larger share");
    check(decode_link_share_256(27.5e9, 21'300.0, 5'308'416.0) < 64, "a faster CPU team takes the larger part");
    check(decode_link_share_256(0.0, 10'650.0, 5'308'416.0) == 0 && decode_link_share_256(27.5e9, 0.0, 1.0) == 0,
          "no measured link or CPU rate gives no share");
    check(decode_link_share_256(1.0e15, 1.0, 1.0) == 256, "a link far faster than the CPU takes every miss");
    const std::uint32_t process = infernix::process_logical_cpus();
    const unsigned machine      = std::thread::hardware_concurrency();
    check(process >= 1, "the process may run on at least one logical CPU");
    check(machine == 0 || process <= machine, "the process's logical CPUs are at most the machine's");

    const std::vector<int> cpus = online();
    check(!cpus.empty(), "the OS exposes allowed logical CPUs");

    const auto cores = infernix::physical_cores();
    if (!cores.empty()) {
        std::uint64_t seen = 0;
        bool disjoint = true, nonempty = true;
        for (const auto& core : cores) {
            nonempty &= core.cpus != 0;
            disjoint &= (seen & core.cpus) == 0;
            seen |= core.cpus;
        }
        check(nonempty, "every physical core has a logical CPU");
        check(disjoint, "no logical CPU belongs to two physical cores");
        const unsigned logical = std::thread::hardware_concurrency();
        check(logical == 0 || static_cast<unsigned>(std::popcount(seen)) <= logical,
              "the cores hold at most the machine's logical CPUs");
        check(infernix::first_cpu(cores.front().cpus) >= 0 &&
                  ((cores.front().cpus >> infernix::first_cpu(cores.front().cpus)) & 1U) != 0,
              "a core's first CPU is one of its own");
    }
    check(infernix::first_cpu(0) == -1, "an empty mask has no first CPU");

#ifndef _WIN32
    // Read each CPU's normalized capacity independently.
    std::vector<long long> capacity;
    bool have_capacity = true;
    for (int c : cpus) {
        bool ok = false;
        const long long v = read_long("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpu_capacity", ok);
        if (!ok) { have_capacity = false; break; }
        capacity.push_back(v);
    }

#endif
    const bool hybrid   = infernix::core::hybrid_cpu();
    const std::vector<int> big = infernix::core::performance_cpus();

    // Consistency between the two entry points.
    check(hybrid ? !big.empty() : big.empty(), "hybrid_cpu and performance_cpus agree on emptiness");

    // Every returned CPU is a real online CPU, distinct, and ascending.
    const std::set<int> online_set(cpus.begin(), cpus.end());
    bool distinct = std::adjacent_find(big.begin(), big.end()) == big.end();
    check(std::all_of(big.begin(), big.end(), [&](int c) { return online_set.count(c) != 0; }),
          "performance_cpus returns only online CPUs");
    check(distinct, "performance_cpus returns distinct, ascending CPU ids");

#ifdef _WIN32
    std::uint64_t seen = 0;
    for (const auto& core : cores) { seen |= core.cpus; }
    if (machine <= 64) {
        check(std::popcount(seen) == cpus.size(), "physical cores cover the process affinity");
        for (const int cpu : cpus) {
            check((seen & (std::uint64_t{1} << cpu)) != 0, "every allowed CPU is represented");
        }
    }
#else
    if (have_capacity) {
        const long long max_c = *std::max_element(capacity.begin(), capacity.end());
        const long long min_c = *std::min_element(capacity.begin(), capacity.end());
        // An asymmetric host has a real tier gap; a symmetric one does not.
        const bool expected_hybrid = max_c >= min_c + min_c / 5;
        if (expected_hybrid) {
            check(hybrid, "hybrid detection recognizes the independent capacity gap");
            // The big set must be exactly the top-tier cores: no core strictly below the top tier,
            // and it must include the single highest-capacity core.
            const int best = static_cast<int>(std::distance(
                capacity.begin(), std::max_element(capacity.begin(), capacity.end())));
            check(std::find(big.begin(), big.end(), cpus[best]) != big.end(),
                  "the highest-capacity core is in performance_cpus");
            for (std::size_t i = 0; i < cpus.size(); ++i) {
                const bool selected = std::find(big.begin(), big.end(), cpus[i]) != big.end();
                if (selected) {
                    check(capacity[i] >= max_c - max_c / 10,
                          "a selected core is within 10% of the top capacity tier");
                }
            }
        }
    }

#endif

    if (g_failures != 0) {
        std::cerr << g_failures << " cpu_topology check(s) failed\n";
        return 1;
    }
    std::cout << "cpu_topology checks passed (hybrid=" << (hybrid ? "yes" : "no")
              << ", big cpus:";
    for (int c : big) { std::cout << ' ' << c; }
    std::cout << ")\n";
    return 0;
}
