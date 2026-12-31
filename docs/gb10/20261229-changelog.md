# GB10 (`sm_121a`) Changelog — 2026-12-29 (DSpine2 Drafter & Qwen4-35B-A3B Target-Engine Optimization Waves 1–5)

## 1. Commit Range & Accounting

- **Branch**: `feat/dspine2-clean`
- **Upstream Base (`origin/main` merge-base)**: `649f1199f`
- **Parent Commit (`HEAD~1`)**: `83116cb8f`
- **Commit Delta (excluding `cuda-kernel-toolkit/`)**: `54` modified tracked files (`+3,991` / `-1,297` lines) plus this changelog (`docs/gb10/20261229-changelog.md`).
- **Excluded**: `cuda-kernel-toolkit/` is intentionally excluded from file-by-file enumeration as an integrated GPU engineering toolkit.

---

## 2. Architectural Rationale ("Why")

Profiling `Qwen4-35B-A3B-NVFP4-FastQ-RHT16` with the new **DSpine2** drafter (and shared target-engine verification paths used by DFlash2 and MTP) on NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 128 GiB unified LPDDR5X UMA, 20-core Grace ARMv9.2 CPU) identified five optimization waves across both the DSpine2 proposal graph and the shared Qwen4-35B-A3B target verify engine:

1. **Wave 1 — DSpine2 kernel & drafter-graph remediation (`src/ops/dspine2/*`, `src/ops/linear/{nvfp4,q8}/shapes/dspine2*.cu`, `src/models/qwen4_exp/execution/dspine2.cpp`, `src/core/decode_graph*.cu`)**:
   - Eliminated the `32 B` stack spill in `qsa_prepare_kernel` (removing its allowlist entry from `tools/cuda_stack/cuda_stack_allowlist.json`), vectorized and fused DSpine2 elementwise/reader/attention/bridge/pick kernels (`dspine2_common.cuh`, `dspine2_kernels.cu`, `dspine2_readers.cu`, `dspine2_linear.cu`) with Programmatic Dependent Launch (`pdl`) and `bf16x8` loads.
   - Added GB10-tuned NVFP4 and Q8 linear shapes (`shapes/dspine2.cu`, `shapes/dspine2_q8.cu`, `q8_dispatch.cpp`, `n1024_k2048.cpp`) for DSpine2's draft projections, removed redundant `cudaDeviceSynchronize`/gate overhead in `decode_graph.cpp` / `decode_graph_gate.cu`, and decoupled DSpine2 Pass-1 `screen/output_head` loading from target-verify `FastPath::ScreenedLmHead` in `qwen4_exp_instance.cpp` & `load_options.h`.
2. **Wave 2 — DSpine2 kernel fusion, shared-ring gather & batched proposal dispatch (`dspine2.cpp`, `dspine2_kernels.cu`, `dspine2_readers.cu`, `program_impl.h`)**:
   - Added optional `h_prev` fusion in `dspine2_gather_context`, fused `dspine2_init_block` / `dspine2_qsa_prepare` / `dspine2_wy_state` / `dspine2_bridge_write` / `dspine2_tail_attention` / `dspine2_pick` micro-launches, and expanded oracle tests in `tests/ops/test_dspine2.cpp`.
3. **Wave 3 — Shared target-engine decode kernels (`hyper_connection_mix_fused`, `projection_fp32_mma`, `nvfp4_a16_gemv`, `bf16_general`, `speculative_round`, `qsa_select`)**:
   - Extended fused hyper-connection mix (`hyper_connection_mix_fused.{h,cu}`, `hyper_connection.cu`) and FP32 router MMA (`projection_fp32.{cu,mma.cu,mma.h}`) for wide speculative verify widths, tightened `nvfp4_a16_gemv.cuh` / `nvfp4_a16_simt.cuh` / `n10240_k2048.cu` & `bf16_general.cu` / `bf16_skinny.cuh` GB10 launch schedules, reduced `qsa_select.cu` dispatch overhead, and tightened `speculative_round` verification/sampling kernels.
4. **Wave 4 — Target-engine speculative & verification efficiency (`wide_expert.{cuh,cu}`, `dspine2.cpp`, `program_impl.h`, `fast_paths.cpp`)**:
   - Tuned wide-expert MoE schedules and speculative tree/round integration; audited and reverted an unprofitable `narrow_a4_omma` experiment (`w4b3`) that regressed bandwidth-bound narrow batches.
5. **Wave 5 — `c=4` MoE dispatch bubble elimination & GDN register/tree-walk fusion (`device.cu`, `forward.cpp`, `wide_expert.cu`, `gated_delta_net/*`)**:
   - **Item 5A**: Assigned `DeviceContext::stream` priority `compute_priority = std::max(greatest, least - 1)` (`-1` on GB10 where `least=0, greatest=-5`) so main compute strictly preempts device-resident `shared_stream` (`0`) while keeping `overlap`/`commit`/`split` (`-5`) highest. Moved the `early_shared` event fork in `forward.cpp` immediately after `projection_fp32_router_mma` (ahead of `moe_route_dispatch`), cutting NSYS `c=4` `router_end -> route_dispatch_start` wait from `9.66 us` (`387 us/rd`) to `0.22 us` (`9 us/rd`) and `router_start -> gate_up_omma_start` from `39.09 us` to `13.05 us` (`-1,042 us/rd`, `0.00 us` `shared_end` overhang). Replaced `wide_expert.cu` `plan_kernel`'s 40-barrier Hillis-Steele scans with a 2-barrier packed warp-shuffle scan + PDL, capped `quantize_x_terms_kernel` grid (`19` vs `192` CTAs at `T=20`), and added early `tile_count <= 0` exit in `quantize_h_terms_kernel`.
   - **Item 5B**: Reused `vec` sequentially for `key` then `query`, rescoped `history`/`dv_base`/`sub_mask`, and added a register barrier in `recurrent.cuh` so all 12 `recurrent_record_conv_wide_kernel` instantiations compile at `REG=64, STACK=0, LOCAL=0` under `__launch_bounds__(256, 4)` (4 blocks/SM; NSYS `c=4`: `44.12 -> 41.07 us/layer`). Added fused `recurrent_tree_walk_conv_wide_kernel` (`<8,1,3>`, `<12,1,3>`, `<16,1,2>`, `STACK=0`) across `gated_delta_net.h`, `launch.h`, `replay.cpp`, `recurrent.cu`, and `forward.cpp`, eliminating `600x` `gdn_gating` + `600x` `causal_conv1d_from_states` launches in NSYS `c=1` and cutting tree-layer GDN verify from `24.42` to `17.13 us/layer` (`-30%`).

---

## 3. Subsystem Breakdown

### Core Runtime & Graph Infrastructure (`src/core/`, `src/product/`, `src/runtime/`, `src/models/`)
- `M` `src/core/device.cu`: Set `DeviceContext::stream` to `compute_priority = std::max(greatest, least - 1)` (`-1` on GB10) above `shared_stream` (`0`) and below `overlap`/`commit`/`split` (`-5`).
- `M` `src/core/decode_graph.cpp`, `src/core/decode_graph_gate.cu`: Streamlined gated CUDA Graph chain capture and removed redundant gate launch overhead.
- `M` `src/models/load_options.h`, `src/product/speculative_options.h`, `src/runtime/engine/qwen4_exp_instance.cpp`: Decoupled DSpine2 Pass-1 `screen/output_head` binding from target-verify `FastPath::ScreenedLmHead` graph/buffer allocation and updated speculative option handling.

### DSpine2 Ops & Execution (`include/infernix/ops/dspine2.h`, `src/ops/dspine2/`, `src/models/qwen4_exp/execution/dspine2.*`)
- `M` `include/infernix/ops/dspine2.h`, `src/models/qwen4_exp/execution/dspine2.{h,cpp}`, `src/models/qwen4_exp/execution/parameters.cpp`: Added fused `h_prev` context gather, consolidated DSpine2 proposal graph stages, and tuned workspace/launch composition.
- `M` `src/ops/dspine2/{dspine2_common.cuh,dspine2_kernels.cu,dspine2_linear.cu,dspine2_readers.cu}`: Eliminated `qsa_prepare_kernel` 32 B stack spill, vectorized/fused DSpine2 kernels with PDL, and optimized table/tail reader and attention paths.
- `M` `src/ops/linear/nvfp4/shapes/dspine2.cu`, `src/ops/linear/q8/{q8_dispatch.cpp,q8_shapes.h,shapes/dspine2_q8.cu,shapes/n1024_k2048.cpp}`: Added/tuned GB10 NVFP4 and Q8 shapes for DSpine2 projections.

### Shared Target-Engine Ops (`include/infernix/ops/`, `src/ops/`)
- `M` `include/infernix/ops/gated_delta_net.h`, `src/ops/linear_attention/gated_delta_net/{launch.h,recurrent.cu,recurrent.cuh,replay.cpp}`: Packed `recurrent_record_conv_wide_kernel` to `REG=64, STACK=0` (4 blk/SM) and added fused `recurrent_tree_walk_conv_wide_kernel` with validated tree overload.
- `M` `src/ops/offloaded_sparse_moe/cuda/wide_expert.{cu,cuh}`: Replaced 40-barrier `plan_kernel` scans with 2-barrier warp-shuffle scan + PDL, capped `quantize_x_terms_kernel` grid, and added early `tile_count <= 0` exit in `quantize_h_terms_kernel`.
- `M` `src/ops/hyper_connection/{hyper_connection.cu,hyper_connection_mix_fused.{h,cu}}`: Extended fused hyper-connection mix across decode/verify widths.
- `M` `src/ops/projection_fp32/{projection_fp32.cu,projection_fp32_mma.{h,cu}}`: Tuned FP32 MMA router projection for wider verify batches.
- `M` `src/ops/linear/nvfp4/{nvfp4_a16_gemv.cuh,nvfp4_a16_simt.cuh,nvfp4_schedule.cuh,shapes/n10240_k2048.cu}`, `src/ops/linear/bf16/{bf16_general.cu,bf16_skinny.cuh}`, `src/ops/qsa/qsa_select.cu`: Tuned GB10 GEMV/skinny schedules and QSA select dispatch.
- `M` `include/infernix/ops/{speculative_round.h,speculative_tree.h}`, `src/ops/kernel/speculative_round.cuh`, `src/ops/launcher/speculative_round.{h,cu}`, `src/ops/wrapper/speculative_round.cpp`: Streamlined speculative verification/sampling round dispatch.

### Model Execution, Program, Tests & Gates (`src/models/qwen4_exp/`, `tests/`, `tools/cuda_stack/`)
- `M` `src/models/qwen4_exp/execution/forward.cpp`, `src/models/qwen4_exp/program/{fast_paths.cpp,program_impl.h}`: Moved `early_shared` event fork before `moe_route_dispatch`, wired fused GDN tree-walk conv-wide verification, and updated DSpine2/fast-path program scheduling.
- `M` `tests/ops/{test_dspine2.cpp,test_gated_delta_net_replay_record_conv.cpp,test_hyper_connection.cpp,linear/test_dspine2_linear.cpp}`, `tests/models/qwen4_exp/test_fast_paths.cpp`: Added bit-exact oracle coverage for fused GDN tree-walk conv-wide, new DSpine2 fused ops/shapes, fused hyper-connection paths, and fast-path qualification.
- `M` `tools/cuda_stack/cuda_stack_allowlist.json`: Removed retired `qsa_prepare_kernel` 32 B stack-spill allowlist entry.

---

## 4. Rebase Conflict Resolution Policy

- **`src/core/device.cu` & `src/models/qwen4_exp/execution/forward.cpp`**: Preserve GB10 `compute_priority` (`least - 1`) stream priority separation and `early_shared` fork ahead of `moe_route_dispatch`, plus fused `recurrent_tree_walk_conv_wide` routing.
- **`src/ops/linear_attention/gated_delta_net/recurrent.cuh` & `src/ops/offloaded_sparse_moe/cuda/wide_expert.cu`**: Preserve GB10 `REG=64, STACK=0` 4-block/SM register packing (`asm("" : "+r"(v_sub_base))`), fused tree-walk conv-wide kernel, 2-barrier warp-shuffle `plan_kernel` + PDL, and capped `quantize_x_terms_kernel` grid.
- **`src/ops/dspine2/*`, `src/ops/linear/{nvfp4,q8}/shapes/dspine2*.cu`, `tools/cuda_stack/cuda_stack_allowlist.json`**: Preserve zero-spill `qsa_prepare_kernel`, fused/PDL DSpine2 kernels, and GB10-tuned shapes; accept upstream math/config fixes with adaptations.

---

## 5. Verification & Benchmark Summary (2026-12-29, GB10 `sm_121a`)

- **CTest & Stack-Spill Gate**:
  - `infernix_cuda_stack_check`: **PASS** (`0` spills across `11,764` kernels; retired `qsa_prepare_kernel` allowlist entry).
  - All 11 affected CTest suites (`infernix_dspine2_test`, `infernix_dspine2_linear_test`, `infernix_gated_delta_net_replay_record_conv_test`, `infernix_hyper_connection_test`, `infernix_projection_fp32_test`, `infernix_offloaded_moe_{cuda,wide}_test`, `infernix_qwen4_exp_{fast_paths,speculative}_test`, `infernix_ops_sampling_test`, `infernix_decode_graph_test`): **11/11 PASS**.
- **Unprofiled Controlled A/B (`bench_corpus`, identical round counts)**:
  - `c=4` (`312/0` rounds): `109.85` (W3) -> `111.48` (W4) -> **`113.13 ± 0.16 tok/s`** (W5, `+3.0%` vs W3).
  - `c=8` (`624/0` rounds): `71.96` (W3) -> `72.50` (W4) -> **`72.98 ± 0.18 tok/s`** (W5).
- **Live Server `ms/rd` Progression (`138`-req `llama-benchy` suite, `presets/qwen4-35b-a3b-fast.sh`)**:
  - **DSpine2**: `34.79` (W1) -> `34.02` (W3) -> `33.52` (W4) -> **`33.07 ms/rd`** (W5).
  - **DFlash2**: `31.23` (Base) -> `30.65` (W4) -> **`30.48 ms/rd`** (W5).
- **262K NIAH Gate on DSpine2 (`presets/qwen4-35b-a3b-fast.sh --spec dspine --draft-model ...`, `niah_gate.py --max-context 262144 --needles 2048 --runs 1 --seed 1234 --reasoning-effort medium`)**:
  - **PASS (`2048/2048`, `100.0%`, `dup=0`, `wrong=0`, `finish=stop`)**; cold 171K calibration prefill **`17.3s` (`9.91k tok/s`)**; Run 1 hybrid-snapshot TTFT `126 ms`, `65,277` output tokens (`38,703` reasoning + `26,574` answer) in **`3m 1.5s`** at **`360.3 tok/s`** overall (`91.0%` mixed speculation acceptance: `99.6%` n-gram, `78.1%` non-ngram DSpine2).

## 2026-12-29 · N1X Qwen4 FP8 import and BF16 P12

### Scope and ancestry

Local edits on `n1x-native`. The committed range from `origin/main` (`cdb0b6a2be4c2d8b653a0e0d56c3074d4749a91c`) through HEAD (`6073846f455e8d1a1d1b3817134945488e4d8bb6`) has 204 files changed, 9,481 insertions and 874 deletions. That range predates this uncommitted port. The integrated `cuda-kernel-toolkit/` is excluded from file enumeration.

| Reference | Revision and disposition |
|---|---|
| [Eugene GB10](https://github.com/eugene-kamenev/Infernix-dgx-spark-gb10) main | `ea9ad3e01c79bfb073565e9b7cc50bd9427d99f5` compared separately. No GB10 refresh or DSpine2 merge. |
| [Wallawalla47/Infernix](https://github.com/Wallawalla47/Infernix) main | `7fcd14346e0ad8fef2d98e5bc97f866d0541f51d` fetched under `refs/n1x/fp8/source`. Windows tag `windows-2026.12.29.1` resolves to `75909ff1c2955b51d1c8e7fbe77b557500d9f8a2`. No binaries imported. |
| Ian Ranson | Adapted [f07ff163c](https://github.com/Wallawalla47/Infernix/commit/f07ff163c9c5b224e0186df1380839dd33db06b9) for the fork's Qwen4Exp converter, exact expert routes and fixtures. The Python P12 tooling includes the [ca5ed8b75](https://github.com/Wallawalla47/Infernix/commit/ca5ed8b758fa542d9caef2593a7f7cb1244888ec) review fixes. |
| Sergei Shuykov | Adapted [fed37c0e6](https://github.com/Wallawalla47/Infernix/commit/fed37c0e66a459f29639ee47e6c8a0f063f3bd45), [3769b162b](https://github.com/Wallawalla47/Infernix/commit/3769b162b5a8c0f612f44d2d3bb7e63d16a33480) and [4df89c4cd](https://github.com/Wallawalla47/Infernix/commit/4df89c4cd02e9232708ea90c2cc6a41a2e4fdc37) for tag 6, P12 decoding and row tests. |

The adapted upstream Qwen4 math stays in the fork's `qwen4_exp` family. Existing CLI, HTTP.sys and ARM64 support stay in place. Reviewed `82581da7652c79c9f2b45d9c9b81184199821122` and `182c7f732824832e68c6df106009d3cebd4dfdb5`. Pair-prompt and specialized decode performance on other GPUs cannot qualify N1X. Deferred both. The exact FP64 angle reduction in `728f9efe7cf0fdafe98178aff23923da2946eab9` affects unscaled text and QSA RoPE. It changes numerics beyond this import. Keep the long-position test gate open, especially beyond 218K.

### Hardware and conflict policy

The GB10 baseline has 48 SMs, 128 GiB unified LPDDR5X and 20 heterogeneous Grace ARMv9.2 cores. Preserve its device-resident MoE, zero-staging preference and ARM host dispatch when reconciling CPU offload changes. WDDM shares physical memory with CUDA on N1X. Check available physical memory separately from the reported dedicated segment. Preserve SM121a sliced-K schedules, launch bounds and wave sizing over 170-SM tuning. Keep the 1:1 FP32 Tensor Core accumulation policy and the fork's `__vsub4` emulation and FMA contraction handling. Accept upstream shape/config corrections with explicit validation, while keeping the native launch and resource contract. Bandwidth-bound decode makes speculative amortization workload dependent. Retain separate plain and speculative runs.

### Local changes

| Area | Action and mechanism |
|---|---|
| Public Ops and core runtime | M `include/infernix/ops/{offloaded_sparse_moe,ple}.h`, `src/runtime/engine/qwen4_exp_instance.cpp`, `src/serve/serve_options.cpp`. Carry geometry, identify P12 in diagnostics and report the actual first-layer expert format in the API. |
| Expert execution | M `src/ops/offloaded_sparse_moe/cpu/` expert team, FP8, ggml, miss service and W4A4 adapters. M CUDA FP8, ggml, wide and lossless experts and MoE dispatch. Preserve ARM64 implementations, pinned/staged paths and the fork's dependent-launch synchronization. Support 2048/512 in addition to 2560/640. |
| PLE and model | M `src/ops/ple/ple.cu` and Qwen4Exp config, loader, parameter preparation, forward and n-gram volume. Decode BF16 P12 escapes. Reject conflicting scale metadata and a reused primary ID. Skip empty device scale tails. Prepare immutable FP32 GDN control operands from exact BF16 words once for the existing Ops. This adds small device storage and host transfers during initialization. |
| Conversion | M `official_recipes.py`, `sources/modelopt.py`, `verify_artifact.py`. A `ngram_p12.py`, `qwen4_35b.py`, source pins, `qwen4_logits.py`, acquisition and build wrappers. Check F32 tile scales are exactly BF16. Require explicit source and volume pairing for the experimental launcher. |
| Launch and tests | M `tools/run_qwen4_35b.ps1`, `bench/n1x/Test-Speed.ps1`, pytest configuration and affected expert, volume, PLE and conversion tests. A opt-in FP8 launcher, smoke harness, probes, results, launcher and P12 tests. M README. A [native guide](../qwen4-fp8-n1x.md). |

### Verification boundary

Release MSVC ARM64, CUDA 13.5.79, SM121a, Windows driver 621.47. The 45 Python/launcher cases and seven native fixture tests passed. The top-8 test initially failed to select any CPU job at 40 columns. A singleton miss now exercises that route while preserving the arithmetic oracle. The direct native real-model probe ran on FastQ and official FP8. The unconfigured CTest registration skipped. Header-only planning covered all 33 target files and 64,361 indexed tensors, using synthetic payload values during method preparation. The separate DFlash2 artifact passed 91 binding checks, including 46 compressed tensors. The FP8 verifier checked 10,240 experts and all table rows. Native FP8 loaded with the BF16 controls. P12 parity and deployment qualification remain separate gates. See [the measurements and limitations](../../bench/n1x/20261229-qwen4-fp8.json).

### Adaptive exit and coding checks

M `tools/convert/qwen4_exp_loop.py` and its release test for the pinned Rapid-MLX vLLM export. M `src/models/qwen4_exp/` load, config, measurement, loop visits, forward and layer-major prefill. The two trained gate slots, cache state and first-exit storage belong to the loaded companion. Keep the pass-specific recurrent histories intact. M `include/infernix/ops/loop.h`, `src/ops/loop/loop.cu` and `tests/ops/test_loop_stack.cpp` for per-token BF16 exit selection after all three passes. M the engine startup diagnostic. A the paired synthetic scorer, retry collector, offline judge and frozen manifests in `bench/n1x/`. The [native guide](../qwen4-fp8-n1x.md) records attribution and limitations.

Both real overlays matched their source tensors. Each release ran four Python checks and skipped the inapplicable LoRA update case. The native loop-stack CTest passed on RTX Spark N1X, including exact exit columns against the FP64 selector at 65 tokens. This checks the native selector and existing stack mathematics independently of task accuracy. It does not establish bitwise agreement with a full vLLM run.
