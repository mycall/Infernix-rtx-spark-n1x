# N1X native sync of 24 December 2026

## Revisions and scope

The merge parents are `n1x-native` at `c89b8ee42` and `upstream/main` at
`eec44a906`. The common base and local `origin/main` were `9891ac7ec`.
Local `main` fast-forwarded to the second parent. The nine upstream commits
include the four in the interrupted merge at `82500f473`.

Before this entry, the merged tree changes 270 files relative to the first
parent (153 additions and 117 modifications, +48,659 / −748 lines) and
434 files relative to `9891ac7ec` (+56,812 / −1,489). The integrated
`cuda-kernel-toolkit/` is intentionally excluded from subsystem enumeration.

## Changes and conflict decisions

| Subsystem | Files and mechanism |
| --- | --- |
| Core and runtime | M `include/infernix/types.h`, `src/core/weight.h`, `src/core/weight_view.cpp` and `src/artifact/formats.cpp` for prompt settings and weight layouts. A `src/runtime/engine/nemochonk_instance.*` for Engine integration. Resolve the upstream collision between INT64 and MXFP4 by using distinct internal IDs. The artifact stores names. |
| Ops | A GDP, column gather, DSA, MXFP4 MoE, Pixtral and routing operations under `include/infernix/ops/` and `src/ops/`. M linear dispatch and tiered head selection. Deduce the kernel pointer independently from the launch arguments in the two new linear launch helpers because MSVC distinguishes restricted pointer types. |
| Models and serving | A `src/models/nemochonk/` for the new frontend, execution, draft verification, prefix state and shared VMM KV pool. M `src/models/qwen4_exp/program/`, `src/text/` and `src/serve/` for the optional CJK mask and prompt handling. Preserve the native Qwen loop controls. |
| Converter | A `tools/convert/nemochonk*.py` and MXFP4 codec and quantizer. M `tools/convert/__main__.py` and `official_recipes.py` to retain the loop adapter's artifact input alongside both checkpoint-based DFlash2 routes. M `tools/artifact/codecs/direct.py` for exact INT64 words. |
| Tests and benchmarks | A `tests/models/nemochonk/`, fixtures and op tests. M `tests/artifact/test_reader.cpp` for format names and geometry. A MXFP4 round trip with separate CPU and CUDA cases. M `bench/inference/` and `bench/ops/` for model and shape coverage. |
| Launch and documentation | M `README.md` retains the native Windows ARM64 build and launchers and links the upstream Linux instructions. A NemoChonk presets and recipes under `presets/` and `recipes/`. |

## Future syncs

Keep GB10's 48-SM wave sizing, sliced-K choices and launch bounds where applicable.
Preserve FP32 Tensor Core accumulation at 1:1 throughput and the existing
`__vsub4` emulation and FMA contraction controls. Review upstream math and
configuration fixes against those constraints. GB10's 128 GiB unified LPDDR5X
supports device-resident experts and zero-staging access. Its 20-core Grace
ARMv9.2 thread placement and bandwidth-bound decode motivate its own batching
and draft-depth choices. Keep Windows ARM64 toolchain, CPU placement and
serving decisions on the native branch. Verify memory fit and speculative
decoding on N1X before adopting GB10 performance settings.
