# GB10 upstream sync into N1X, November 29, 2026

The N1X starting revision was `ae694dd2`. All 22 upstream commits from `b67e16f1..cd4468ad` were cherry-picked in order at the owner's request. Merge `b269066a` joins the resulting N1X parent `3ed24733` and GB10 parent `cd4468ad`. Both N1X trees at that merge are identical (first parent and result). The incoming range changed 546 files (+156,368 / −3,456). Relative to `origin/main` at `f65e1a77`, the synced HEAD changed 630 files (+161,098 / −3,841). The integrated cuda-kernel-toolkit is included in those totals and excluded from the breakdown.

| Subsystem | Changes in the sync |
| --- | --- |
| Core and runtime | A engine planning and Inkling 2 model instance. M execution, KV capacity, expert memory, reproducible cost modeling and greedy sampling presets. |
| Ops and quantization | A Inkling 2 kernels and new NVFP4 linear shapes. M stack usage, dispatch thresholds, PDL-safe access, MXFP8 prefill and RHT16 support. |
| Models and MoE | A Inkling 2 Mini architecture. M Qwen4Exp speculative root branching, FastQ long-context state handling, resident expert selection and draft pruning. |
| Converter and tools | A RHT16 override, Inkling chat template, launch and profiling tools. M conversion and GB10 serving defaults. |
| Tests and benchmarks | A Inkling qualification suites, operator tests, long-context retrieval gate and corpus. M affected runtime and kernel tests. Historical N1X baselines remain in [bench/n1x](../../bench/n1x/README.md). |

For future conflicts retain GB10's 48-SM wave sizes, sliced-K launch bounds, FP32 accumulation at 1:1 tensor-core parity, packed subword emulation and FMA contraction handling. The 128 GiB unified LPDDR5X supports zero staging and device-resident MoE. Grace's 20-core big.LITTLE ARMv9.2 topology informs CPU threading. Accept upstream mathematics and config fixes while preserving N1X WSLC mounts and partition handling. Bandwidth-limited decode motivates speculative batching. Its draft settings require N1X measurements.

Verified upstream ancestry and identical content across the ancestry-recording merge. The production WSLC Dockerfile, Qwen3.8 N1X template and daily launcher had no incoming diff against the pre-sync N1X tip. The current server image and named n-gram volume were absent at inspection. The subsequent disposable WSLC build completed all 822 Ninja steps. At 64,000 MiB the synced image passed all 60 scored cases in the full matrix. Both private session disks and the temporary image export were removed. See the [Qwen profile comparison](../../bench/n1x/20261129-qwen-profile-comparison.md) for timing, failed comparisons, cache conditions and partition limits.

## FastQ scheduling backport

N1X commit `67020450` cherry-picks GB10 `7c2b947d` onto `b269066a` (9 modified files, +524/−104). Relative to `origin/main` at `f65e1a77`, the committed tree changes 631 files (+161,562/−3,885). The FastQ fork tip `d29fe449` including RHT16 conversion and kernels was already an ancestor. The backport modifies Qwen4Exp MTP gating and context-bucketed cost estimates, shared speculative draft-length policy, sparse acceptance validation, Inkling 2 execution, and two host policy tests. Both policy tests passed on Linux aarch64. The four affected C++ implementation translation units passed syntax checking with GCC 15.2 and CUDA 13.4 headers. FastQ serving and four-client throughput await the artifact. The [performance review](../../bench/n1x/20261129-performance-review.md) gives the matched comparison.

## CUDA 13.5 comparison preparation

Both container recipes now select CUDA 13.5.0 at build and runtime. The earlier 13.4 syntax check above does not qualify the backport on 13.5. The four-client fresh/replay client ran 48 synthetic tool tasks per Infernix profile with byte-matched input histories. Reading the archived HC4 CUDA 13.5 snapshots reproduced the two group prefill and decode measurements. The topology regression test passed both unrestricted and under a two-CPU affinity mask. A live CUDA 13.5 build, FastQ qualification and four-client memory measurement are pending. The matching image ID excludes the previous CUDA 13.0.2 n1x-ai run from the keeper comparison.
