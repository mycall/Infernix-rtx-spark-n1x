# Qwen3.8-Flash-Next performance on RTX Spark N1X

Review of `n1x` at `67020450` and its working-tree launchers, for the 6144-core RTX Spark N1X with a 96 GiB dedicated partition. Historical measurements below identify the earlier configuration on which they were taken. HC4 uses DFlash2. FastQ-RHT16 uses embedded MTP. Each deployment needs its own measurements.

## Where the serving time goes

The November 29 HC4 524,288-token run measured the following with driver 621.40, two clients and six correct tool tasks per group. The middle columns are differences between the server's before/after Prometheus counters. Execution seconds include host work and device waits inside the engine.

| Two 250K histories | Computed prefill tokens | Prefill execution | Decode execution | Complete wall |
| --- | ---: | ---: | ---: | ---: |
| First group, initial hits 0 and 25,664 | 474,776 | 172.82 s | 15.06 s | 188.50 s |
| Second group, initial hits 249,994 each | 452 | 2.01 s | 15.34 s | 17.66 s |

Start with **retention for concurrent histories, prefill for fresh histories, and draft verification for warm ones**. With the old 262,144-token pool, the two 250K groups took 1,012.28 and 1,000.41 s. Their follow-ups repeatedly prefetched or recomputed much of the history. The new HC4 default of 1,048,576 tokens is sized for four 262,144-token windows. Peak dedicated memory and four-client latency at that capacity still need a live reading. Earlier matched partition tests also favored 96 GiB over 8 GiB on fixed-output decode and cold TTFT. [Capacity retest](20261129-qwen-profile-comparison.md#disk-decision) · [Partition measurements](20261123-partition-comparison.md)

### Prefill, PLE and mixed traffic

- **Trace one fresh 250K group with the existing NVTX ranges.** Compare time in `prefill.ple_rows`, GDN, attention, MoE, device waits and gaps between submissions. Compare client time to first token with engine time and computed prompt tokens. This distinguishes GPU computation from row lookup, host submission, and admission. A faster tokenizer can help only the corresponding host portion. [NVTX ranges](../../src/core/nvtx.h)
- **Keep Linux-volume staging for the external PLE table.** The original N1X probe measured 84–105K reads/s from the Windows bind before model load, then only 6.7–6.9K after load. The Linux volume sustained about 69–78K after load. These are 8,192-read I/O trials. HC4 uses a 512 MiB row cache and FastQ uses 4 GiB. If PLE stalls dominate, test the same cache budget and collect hits, read time, guest RAM and total TTFT. Increasing the cache also consumes host memory in a guest that reported only 14.8 GiB on the last HC4 run. [Bring-up archive](wslc-bringup.tar.gz) · [PLE cache](../../src/models/qwen4_exp/program/ngram_volume.h)
- **Tune chunk size by workload.** Historical 8 GiB HC4 tests with zero cached tokens found 8,192 faster than 4,096 by 12–19% at 25K but slower by 2–3% at 200K. In a 6K tool loop the larger chunk lost a 4,096-token prefix hit and median follow-up rose from 1.24 to 2.60 s. All three tested widths left a multi-second pause on an already-streaming response when a cold request arrived. Compare a cold-only chunk policy or decode opportunities between prefill units at 96 GiB. Score the existing stream's longest pause alongside group throughput. [Cold prefill](20261124-long-prefill.md) · [Worker latency](20261123-worker-tuning.md#prefill-chunk-size)

### Speculation and scheduling

The backport learns round cost in eight context-length buckets. Qwen4Exp records timed observations only across consecutive single-row rounds. Its multi-row decisions use a model with those learned costs or the prior when data are insufficient. A continuously busy four-client service can therefore have little timing evidence for its actual pattern. Instrument time, batch size, verification width, accepted drafts and delivered tokens at C1/C2/C4. If the prediction error tracks batch size, trial learning costs for common batch sizes, retaining the frozen cost policy for reproducible execution. [Qwen4Exp round policy](../../src/models/qwen4_exp/program/program_impl.h)

The published GB10 FastQ draft-expert pruning comparison at 0.10 reported averages of 97.0 vs 84.3 tok/s at C1, 126.1 vs 109.2 at C2, and **178.0 vs 179.5 at C4**. Both 0.10 and exact 0.0 passed the published 2,048-needle recall gate. Higher thresholds lost answers. Compare 0.10 against `-ExactDraftExperts` under actual N1X tool traffic. HC4's separate captured-graph history also showed a counting gain at C1 alongside slower inventory and a missed four-client setup response. Preserve eager HC4 as the reference. [Pruning measurements](../../README.md#batch-shared-draft-expert-pruning-infernix_draft_expert_prune010) · [Graph results](../../docs/gb10/20261124-changelog.md#cuda-graph-replay)

## Windows and ARM guidance applied to this branch

| Guide topic | Finding and consequence |
| --- | --- |
| Windows on Arm, ARM64EC, ARM64X, and porting | The engine runs Linux aarch64 CUDA in WSLC. The session host explicitly targets ARM64 and the installed .NET host reports win-arm64. ARM64EC helps a Windows process that must load x64 modules. A native Windows port would need work on POSIX I/O, pthread affinity and build dependencies. Measure a Windows-versus-guest host or launch bottleneck before undertaking it. [WSLC host](SpeedSession.cs) · [Core build](../../src/core/CMakeLists.txt) · [Windows on Arm](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/windowsarmosn1x.html) · [ABIs](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/arm64ecvsarm64.html) · [Porting](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/portingx86x64toarm64ec.html) |
| CPU topology | NVIDIA documents 10 X925 and 10 A725 cores in two mixed clusters on this SKU. The local Ubuntu WSL guest exposed 20 identical capacity values (1024) and MIDRs. The branch accepts uniform capacities and skips its MIDR fallback. Separately, the fallback's decimal parser rejects hexadecimal sysfs MIDRs. Check the disposable guest before using topology there. Correct hex parsing for guests that expose distinct parts, honor process affinity, and leave worker placement to the OS where the physical mapping is unavailable. The host-memory worker uses this classification. The CPU expert miss service was off during HC4. [Topology code](../../src/core/cpu_topology.cpp) · [Host worker](../../src/core/host_memory_worker.cpp) · [NVIDIA core layout](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/cpuspecific.html) |
| SIMD, compiler flags and build | Release builds already select CUDA 121a and ARMv9 SIMD, SVE2, i8mm and BF16 for C++ and CUDA host code. The tokenizer already fast-paths ASCII NFC input. If the trace identifies host preparation or PLE row gathering, compare the existing binary with X925-tuned code for that loop, with identical token IDs or row bytes. The Windows MSVC flags in the guide apply to a future Windows C++ target. [CMake flags](../../CMakeLists.txt) · [ASCII handling](../../src/text/unicode.cpp) · [SIMD](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/simd.html) · [Compiler flags](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/compilerflags.html) · [Build systems](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/build.html) |
| Memory ordering | The CPU expert team uses acquire/release atomics and the PLE reader pool publishes work under a mutex. Small per-round operations may be worth profiling when threads contend. Preserve producer/consumer ordering and alignment. CPU expert-team changes have little leverage in the measured device-resident configuration. [Expert team](../../src/ops/offloaded_sparse_moe/cpu/expert_team.cpp) · [Reader pool](../../src/models/qwen4_exp/program/ngram_volume.cpp) · [Memory ordering](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/memorder.html) |
| Vulkan, OpenGL and NVAPI | Text generation dispatches CUDA. Graphics ICD selection cannot improve these kernels. Windows NVAPI is relevant to an optional telemetry collector. Existing NVIDIA GPU telemetry and Windows adapter counters can already sample clocks, memory and power during each trial. [Existing collector](compare-partitions.ps1) · [Graphics APIs](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/vk-gl.html) · [NVAPI](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/nvapi.html) |

## Benchmark that can decide the keeper

1. Compare HC4/DFlash2 and FastQ/MTP one server at a time on the same revision, driver, 96 GiB partition and power plan. Use the same 1,048,576-token pool, 262,144 per request, and four independent 250K histories with the same tool tasks. Record image ID, launch flags, pruning, model identity, output lengths, and peak dedicated and shared memory. The vLLM comparison should record its actual usable KV capacity as well.
2. Make cold trials use distinct histories across repeats and verify initial cache hits. Replay each history deliberately for warm trials. Keep initial and continuation TTFT separate. Use identical history counts at each concurrency, rotate server order across independent starts, and report individual times and medians. A fair comparison of *deployments* can retain different drafters and chunks. An experiment attributing a gain to a scheduler setting should change only that setting on one model.
3. Report correct/planned first, then complete group wall time, per-client worst latency, fixed-output tok/s, computed prefill tokens, decode batch widths and free-memory minimum. Keep the four-GiB dedicated reserve and disclose any spill. For model selection, add the existing long retrieval gate and representative coding tasks with executable checks. A fast model that stops early on a long answer can look excellent on throughput alone.
4. Separate setup time from serving. Reuse one tagged image archive for both runs on the same engine revision, retaining disposable VHDX cleanup. The benchmark records the current checkout even when it loads an archive or reuses an existing server. Tie that image ID to its build revision before attributing a result to this backport. [Runner](Test-Speed.ps1) · [Session provisioning](Invoke-SpeedSession.ps1)

## November 29 implementation follow-up

The topology reader now checks the calling thread's allowed CPUs and consults frequency and hexadecimal MIDR values when capacity fails to distinguish tiers. Both the unrestricted Ubuntu WSL guest and a restricted two-CPU run reported a homogeneous view. No N1X inference speedup is attributed to affinity. The benchmark now supports fresh/replay pairs, phase-specific results, GPU memory sampling and the engine execution counters in the table above. The recorded n1x-ai image declares CUDA 13.0.2, below the owner's CUDA 13.5 minimum. Defer its comparison. The next eligible live experiment is HC4 versus FastQ, sequentially, at CUDA 13.5 and the same KV capacity. [Runner options](README.md#current-model-speed-matrix)

One detail changes how to interpret a FastQ C4 trial. For three or more resident-expert rows the initial MTP draft-length decision uses a fixed width-cost curve. Per-lane acceptance estimates still affect the length. The single-row learned coefficients do not enter that particular decision. The later batch verification cut has its own policy. Compare completed work and decode seconds by actual batch size before attributing a four-client change to the new context buckets. [Multi-row length selection](../../src/models/qwen4_exp/program/program_impl.h#L7076)

## Matched HC4 CPU retest at 1,048,576 KV tokens

Two sequential CUDA 13.5.0 builds ran on driver 621.40 with the 96 GiB partition and Balanced power plan. The baseline omitted the PLE scratch-buffer reuse and the MTP cost-fit change. HC4 uses DFlash2. Both servers used four resident lanes, two active clients, 4 GiB of guest RAM reserve and the same local artifacts. An initial attempt with eight lanes and an 8 GiB guest reserve failed the startup memory plan. Both successful launches requested 1,048,576 tokens and reported 1,048,832 tokens of physical context capacity.

| Measure | Baseline | CPU edits |
| --- | ---: | ---: |
| Fixed 128-token server decode, median of six (tok/s) | 89.61 | 90.25 |
| Inventory workflow, median of six (s) | 7.946 | 7.877 |
| Two 250K histories, first group (s) | 190.44 | 189.45 |
| Same histories replayed (s) | 17.71 | 17.54 |
| Minimum free dedicated memory sampled at 1 Hz (MiB) | 12,238 | 12,298 |

All 24 checks passed per build. Each first group computed 474,776 prefill tokens and delivered 1,442 versus 1,447 decode tokens. Both replays computed 452 prefill tokens and delivered 1,450 decode tokens. First-group prefill execution went from 174.68 to 173.77 s. The first fixed-output trial regressed from 89.84 to 89.47 tok/s. The remaining five improved. One start per build and one long group per cache condition leave the sub-1% overall differences unconfirmed across independent starts. The results under %LOCALAPPDATA%/infernix-bench are hc4-before-cpu-kv1048576-20261129-1913 and hc4-after-cpu-kv1048576-20261129-retest.

## Shared INT8 prompt-attention and prefill-chunk experiment

HC4/DFlash2 on CUDA 13.5.0, driver 621.40 and the 96 GiB N1X partition served two concurrent 250K histories with four resident lanes and a requested 1,048,576-token KV pool. Nsight Systems 2026.5.2 captured two windows of the same fresh group, which passed all six tasks. CKT reported 99.0% GPU duty over an early 11.49 s window and 99.6% over a late 5.18 s window. The corresponding prefill.ple_rows host ranges totaled 25.50 and 6.64 ms. Sparse prompt attention accounted for 10.05% and 9.93% of kernel time. The leading NVFP4 matrix kernel took 12.06% and 13.14%, and the leading grouped expert kernel took 11.21% and 10.33%. These are window measurements. The attention path also supports FastQ with INT8 KV. FastQ has different weights and speculation and awaits its own measurement.

The generated C++ and CUDA compile commands confirmed ARMv9-A with SIMD, SVE/SVE2, i8mm and BF16 on the host and sm_121a on device. The synthetic NgramVolume test passed against its row-content oracle on Linux ARM64 with CUDA 13.5. Compiler flags and memory-order semantics were held constant. CKT's optional Windows native hardware probes could not locate cl.exe. The trace conclusions use measured timeline activity and kernel times.

With profiling off, infernix_qsa_attention_bench used 24 query heads, two KV heads, INT8 KV and the same synthetic tensors per case. Each cell below is the midpoint of two cold-L2 medians of seven timings in microseconds. The existing split variant and the combined variant ran in split/combined/combined/split order. Total time includes selection and attention.

| Context | Query columns | Existing split | Combined |
| ---: | ---: | ---: | ---: |
| 32,768 | 2,048 | 6,872 | 9,190 |
| 32,768 | 4,096 | 14,142 | 18,433 |
| 196,608 | 2,048 | 22,116 | 25,924 |
| 196,608 | 4,096 | 45,417 | 51,965 |

The separate server comparison varied only the requested chunk width between launches. Both used a **1 GiB host prefix cache** and 512 MiB guest free-RAM reserve. The runtime rejected larger host claims in this development VM at startup. The regular HC4 launcher has a 4 GiB host prefix cache. The two cache pairs per width used 250K starting histories and three tasks per client. The second pair often recomputed histories during continuations. GPU power also shifted from about 60 W to the low 30s during the 4,096 run and remained lower during the 2,048 run.

| Group | 4,096 wall s | Correct | Computed prefill tokens | 2,048 wall s | Correct | Computed prefill tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First fresh | 213.54 | 6/6 | 502,740 | 519.74 | 6/6 | 1,012,007 |
| First replay | 209.17 | 6/6 | 426,109 | 324.14 | 6/6 | 586,132 |
| Second fresh | 1,117.82 | 6/6 | 3,009,459 | 1,024.99 | 3/6 | 2,009,685 |
| Second replay | 1,251.21 | 6/6 | 3,010,407 | 1,024.11 | 3/6 | 2,009,469 |

At 4,096, all six short inventories and six fixed-output controls passed. At 2,048 all six inventories failed on setup and all six fixed-output controls passed. The first inventory issued a tool call on the READY-only turn. In the second long pair one client refused the requested code format on its first task and its remaining tasks were skipped. The runner returned failure for this configuration. Worst request TTFT across the four groups was 182.26 versus 244.49 s. Fixed-output median server decode was 89.55 versus 86.01 tok/s. Minimum sampled free dedicated memory was 12,249 versus 13,172 MiB. Keep the current HC4 chunk and attention dispatch. Raw records are under %LOCALAPPDATA%/infernix-bench/prefill-study-20261129-204114.

The cold control reversed the launch order. Each width saw the same two SHA-256-matched 204,806-token prompts with zero cached tokens, two output tokens and correct retrieval. Time to first content at 2,048 was 96.26 and 100.47 s. At 4,096 it was 73.49 and 74.59 s. During the active prefill log samples the two runs averaged 1,816 versus 2,162 MHz and 35 versus 60 W (39 and 29 five-second samples). Equal work and the reversed launch order reproduced the observed latency advantage for 4,096, but power and clocks still differed. A chunk-only speedup percentage is unqualified.
