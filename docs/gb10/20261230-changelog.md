# N1X native sync of 30 December 2026

## Revisions and scope

The merge joins `n1x-native` at `6073846f455e8d1a1d1b3817134945488e4d8bb6`
and `upstream/main` at `50d533403e6564bd002c8486817ac41175198fdf`. The common
base and previous `origin/main` were `cdb0b6a2be4c2d8b653a0e0d56c3074d4749a91c`.
Local `main` advanced six commits by fast-forward. The loop branch had no
unique commits. The paused `n1x-wslc` stays at `b631cc267`.

Before this entry, the merge changes 138 files against the first parent
(24 additions, 113 modifications and one deletion, +14,431 / -767 lines)
and 310 against the common base (+23,905 / -1,634). The breakdown excludes
the integrated `cuda-kernel-toolkit/`. The local FP8 and adaptive loop work
is a separate change.

## Changes and resolution policy

| Subsystem | Files and mechanism |
| --- | --- |
| Core and runtime | M `src/core/decode_graph*`, `device.cu` and `src/runtime/engine/` for graph gating and draft selection. Keep the Windows ARM64 build, split device linking and native loop settings. |
| Models and MoE | A NemoChonk `program/dry_prefix.h` and Qwen4 `execution/dspine2*`. M NemoChonk execution, frontend and Program for multi-column DRY. M Qwen4 load, forward, parameters and Program to bind the drafter and loop independently. Use the last visit of each physical layer for captured features and DSpine2 QSA and GDN state. Keep column-invariant execution on its guarded projection route. |
| Ops and quantization | D `include/infernix/ops/dspine.h`. A `dspine2.h`, `src/ops/dspine2/`, common FP codec and NVFP4 and Q8 drafter shapes. M sampling, speculative round, GDN replay, DSA buckets, wide experts, projection and hyper-connection paths. Use the signed rescore count directly for MSVC. |
| Serving and product | M `apps/cli/options.cpp`, `src/product/speculative_options.h`, `src/serve/` and Qwen3.5 reasoning handling. Keep HTTP.sys and loop options alongside DSpine2 and cross-turn reasoning fixes. |
| Converter and tools | A `tools/convert/dspine2.py` and `tools/dspine2/`. M converter CLI, recipes, safetensors and Flash-Next audit to preserve loop conversion, accept the new drafter and derive NVFP4 shapes from dispatch. |
| Tests and benchmarks | A DSpine2 conversion, CUDA and linear tests and dispatch audit tests. M serving, model, sampling and projection tests, including final visits at one, two and three passes and an explicit standard numeric header for MSVC. No benchmark changes in the merge. |
| Documentation and recipes | A DSpine2 maintainer guide and upstream December 29 notes. M CLI and serving guides and NemoChonk recipes. |

Preserve GB10 wave sizes, sliced-K and launch bounds for 48 SMs over
170-SM tuning. Its 128 GiB unified LPDDR5X favors zero staging and
device-resident experts. Keep the heterogeneous 20-core Grace ARMv9.2
host paths and account separately for Windows WDDM memory on N1X.
Retain FP32 accumulation at 1:1 Tensor Core throughput, `__vsub4`
emulation and FMA contraction controls. Accept upstream math and config
fixes with native checks. Bandwidth-bound decode makes speculation gains
workload dependent, so this sync makes no throughput claim.

## Merge checks

Windows ARM64 Release on RTX Spark N1X with MSVC 14.52 and CUDA 13.5
for SM121a built the server and selected tests. All 17 native checks
passed, including the reasoning store rerun with HTTP.sys loopback access
after the sandbox denied the bind. Python 3.11 passed 34 converter and
audit tests and skipped four without a configured loop overlay. These
checks do not qualify end-to-end DSpine2 generation on a real checkpoint.
