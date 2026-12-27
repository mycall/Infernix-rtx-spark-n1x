# N1X native sync of 27 December 2026

## Revisions and scope

The merge parents are `n1x-native` at `5d0812578` and `upstream/main` at
`cdb0b6a2b`. The common base and pre-sync `origin/main` were `eec44a906`.
Local `main` fast-forwarded by eight commits to the second parent.
The paused `n1x-wslc` branch stays at `b631cc267`.

Before this entry, the merged tree changes 133 files relative to the first
parent (14 additions and 119 modifications, +13,843 / −1,412 lines) and
307 files relative to the base (+22,074 / −2,172). The integrated
`cuda-kernel-toolkit/` is intentionally excluded from the breakdown.

## Changes and conflict decisions

| Subsystem | Files and mechanism |
| --- | --- |
| Core and artifacts | M `src/core/weight.h`, `src/artifact/formats.cpp`. Both parents use INT64 ID 29. Take the upstream comment and compile-time checks for distinct format and layout IDs and names. |
| Runtime and serving | M `src/runtime/engine/{engine,nemochonk_instance}.cpp` and `engine_core.h` for NemoChonk causal scoring, first-token deferral and worker failure diagnostics. M `src/serve/` for Responses tool reasoning restoration, metrics and special-token filtering. Preserve native Qwen loop controls. |
| Models and offload | A NemoChonk `execution/expert_cache.*` and `execution/lossless.*`. M NemoChonk loading, execution, frontend and Program for optional discrete-GPU offload, verification and loop handling. M `src/models/qwen4_exp/program/{graph_set.cpp,mtp_gating.h,program_impl.h}` to apply DFlash2 batch limits during graph capture and use consistent draft and n-gram costs. |
| Ops and quantization | A `include/infernix/ops/lossless_nemochonk.h`, `src/ops/lossless/lossless_nemochonk.cu` and `src/ops/linear/nvfp4/nvfp4_multi.cuh`. M public Op declarations, wrappers, launchers, kernels and linear dispatch for DSA, GDP, MXFP4 MoE, routing, sampling and projections. |
| Converter and tools | M `tools/artifact/{codecs/direct.py,formats.py}` to use the upstream INT32 and INT64 diagnostic names and export INT64. M `apps/perplexity/main.cpp` and `tools/quality/han_contamination_gate.py` for scoring help and CJK checks. |
| Tests and benchmarks | M artifact, engine, Qwen4, NemoChonk, DSA, MXFP4, speculative round, reasoning store, serve option and Han gate tests. M `tests/artifact/fixture.h` to use the shared portable temporary path helper after MSVC rejected `unistd.h`. M `tests/cmake/ProductTests.cmake` to link product logging. No benchmark source changes. |
| Launch and documentation | M `README.md` keeps Windows ARM64 setup and points to the merged upstream recipes. A `recipes/nemochonk-nano-5090.toml`. M NemoChonk recipes and presets, serving, perplexity and lossless guides. A upstream GB10 logs and task records. |

The native build also exposed two existing MSVC incompatibilities. M
`apps/perplexity/main.cpp` uses `gmtime_s` on Windows for UTC output directory
names. M `tests/ops/test_screened_head.cpp` uses the test suite's FP16 helpers
in both Q8 fixtures so the codes use the rounded stored scale without requiring
the compiler's `_Float16` type.

## Windows device link

On RTX Spark N1X with the ARM64 Release build and CUDA 13.5, a single
`nvlink` process reached 177.9 GB of private committed memory and failed
during ELF finalization. The previously installed executable identified
itself as `400548dd5-dirty`, so this observation does not isolate the
first revision affected.

M `src/ops/CMakeLists.txt` gives the linear CUDA sources a separate Windows
device link. Both archives retain relocatable device code. VQ2 and its
codebook stay together, and the existing non-RDC archive keeps its own
compile policy. M `src/ops/launcher/kernel_images.cu` and A
`src/ops/linear/kernel_images.cu` launch both images before the same
startup synchronization. Future merges must keep device symbols and their
callers in the same image.

## Verification

The split build linked `infernix-serve`, `infernix-perplexity` and the
selected tests with Visual Studio 2026 ARM64 and CUDA 13.5 on N1X.
Seventeen CTest cases passed, including artifact reading, HTTP transport,
API schemas, Qwen4 speculation, NemoChonk fast paths, screened heads,
both speculative round variants, MXFP4 MoE and DSA. The NemoChonk
output-session test skipped without `INFERNIX_TEST_NEMOCHONK_TOKENIZER_DIR`.
All 13 Han gate tests passed with Python 3.11 and `-X utf8` after four
CJK console encoding failures with the default Windows code page.

## Future syncs

Preserve GB10 sliced-K schedules and launch bounds sized for 48 SMs. Keep
FP32 accumulation where Tensor Core throughput is 1:1 with FP16, along with
the `__vsub4` emulation and FMA contraction controls. Review upstream math
and configuration fixes against these constraints. GB10's 128 GiB unified
LPDDR5X allows zero-staging access and device-resident experts. Keep discrete
GPU offload optional. Preserve thread placement for the heterogeneous 20-core
Grace ARMv9.2 CPU on GB10 and the native Windows ARM64 toolchain on N1X.
Bandwidth-bound decode rewards amortizing weight reads across tokens, so
verify batch and speculative depth settings on the target GPU.

## Native idle and latency follow-up

Before this follow-up entry, the working tree changed 18 files (+1096 / −97)
from merge HEAD `367dcb87b` and 204 files (+9452 / −874) from the refreshed
`origin/main` at `cdb0b6a2b`, including new source and report files. The
hardware and merge guidance above still applies. No kernel, quantization,
model, converter or integrated toolkit changes belong to this follow-up.

- M `src/core/power_throttling.{cpp,h}` manage EcoQoS and Idle priority
  independently. Restore the original priority and execution speed exemption
  on wake or shutdown. Keep model resources resident across the native
  listener's three-minute idle transition.
- M `include/infernix/engine.h` and `src/runtime/engine/{engine.cpp,engine_core.h}`
  publish terminal worker failure after releasing worker locks. Preserve the
  distinction between fatal failure, recoverable errors and normal shutdown.
- A `src/serve/http_sys.{cpp,h}`. M `src/serve/{CMakeLists.txt,generation_service.h,http_server.cpp,http_server.h}`
  and `cmake/Dependencies.cmake`. Route Windows IPv4 loopback requests through
  HTTP.sys completion ports, keep other addresses on sockets, and replace the
  polling watchdog with a scoped subscription. Extend the idle deadline
  without waking the listener on each POST. Skip disconnect waits for
  health checks and metrics. Merge upstream handler changes
  into the shared routes and check both transports.
- M `tests/runtime/test_engine_output_error.cpp`, `tests/test_http_stream_refusals.cpp`
  and `tests/test_reasoning_store.cpp` cover failure notification, priority
  restoration, shutdown and HTTP behavior. The 12 focused ARM64 CTests passed.
- M `docs/serving.md` and `bench/n1x/README.md`. A
  [N1X benchmark report](../../bench/n1x/20261227-idle.md) records CPU, GPU, latency,
  the Windows header limit and the cost of reloading Qwen4.
