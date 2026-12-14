# Native Qwen4-35B-A3B and causal DFlash2 on N1X

Local merge `b0a0d83e` joins native parent `9a3763d6` and upstream PR #13 head
`d4792c94`. Its tree is identical to the native parent because upstream had already
integrated the two patches under different commit IDs. Excluding this new entry,
the working tree relative to fork `origin/main` (`90a49a5a`) covered 150 tracked
files, 4,684 insertions and 743 deletions. The integrated `cuda-kernel-toolkit/`
is excluded from the subsystem inventory.

| Subsystem | Changes applied after the merge |
| --- | --- |
| Converter and artifact | M. The Qwen4 companion recipe records the causal mask and target feature. The standalone builder packs the RadixArk checkpoint using shared context/block K/V and the target's embedding and output head. |
| Model and runtime | M. The loader validates the new feature contract. Regular forward execution and chunked prefill capture the learned input to the attention layer following each tap. Draft planning accounts for two KV heads and queries the supported output-head projection. |
| Native Ops | M. Projection, dynamic convolution, RMSNorm/RoPE, tail normalization, context K/V materialization and sliding-window attention support the 2,048-wide draft. The causal sliding-window path uses 16 query heads and two KV heads. |
| Qualification | M. Independent Op tests exercise the new geometry, the window boundary, ring wraparound, inactive rows and graph replay. A real-artifact test checks the feature rows against independently captured mixer inputs. Converter coverage checks the causal recipe. |

During future GB10 syncs, retain the 48-SM launch choices, sliced-K schedules, FP32
accumulation and packed integer workarounds. Preserve device-resident MoE and the
Windows ARM64 topology and file-I/O paths. Keep draft attention and feature selection
explicit in the companion contract when integrating shared math or scheduling fixes.
The 96 GiB GPU partition on this N1X fits the target and drafter together. The
20-core host reads the external PLE table from a volume with a bounded cache.

## Reproduce the native comparison

From the Windows ARM64 build environment, select either backend and run the server
with the same target, external PLE table and eight execution lanes.

```powershell
$stem = 'Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix'
$dir = Join-Path "$HOME/models" $stem
$target = Join-Path $dir "$stem.infernix"
$volume = Join-Path $dir 'Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram'
$draft = "$HOME/models/Qwen4-35B-A3B-DFlash2-Infernix/Qwen4-35B-A3B-DFlash2-Infernix.infernix"
$spec = @('--spec', 'mtp')
# For DFlash2 select the companion before launching.
# $spec = @('--spec', 'dflash2', '--draft-model', $draft)
$env:INFERNIX_EXPERTS_ON_GPU = '1'
$env:INFERNIX_DRAFT_EXPERT_PRUNE = '0.10'
$env:INFERNIX_TMP_NGRAM_PARALLEL_GATHER = '1'
./build-win-arm64/apps/infernix-serve.exe $target @spec --model-id qwen4-n1x `
  --vision --expert-a4-activations --draft-tokens auto --lm-head-draft `
  --ngram-volume $volume --ngram-residency volume --ngram-cache-mib 256 `
  --ngram-draft-tokens 31 --ngram-min-match 8 --kv-dtype int8 `
  --max-context 262144 --max-concurrency 8 --kv-capacity 524288 --prefill-chunk 16384 `
  --host-context-mib 4096 --temperature 1 --top-p 0.95 --top-k 20 --min-p 0 `
  --default-max-tokens 32768 --preserve-thinking --restore-tool-reasoning `
  --reasoning-effort high --reasoning-loop conclude --tolerant-tool-calls `
  --host 127.0.0.1 --port 18213
```

## Measurements on the native RTX Spark N1X

Windows ARM64, 6,144-core N1X, 96 GiB GPU partition, 30.5 GiB visible to Windows,
CUDA 13.5.37, driver 621.47, MSVC 19.52, boosted performance setting. At GPU
utilization of at least 80%, 1 Hz samples averaged 2,299 MHz for MTP (1,891–2,515)
and 2,242 MHz for DFlash2 (1,755–2,457). Model and KV allocations reported at
startup were 20.30 and 6.02 GiB with MTP, and 20.29 and 5.47 GiB with DFlash2.
The separate DFlash2 companion loads 524 MiB. Both keep experts on the GPU.

llama-benchy 0.4.0 ran the same seeded Sherlock Holmes passages and UUID suffixes,
with API seed 42, the target artifact's tokenizer, temperature 1, high reasoning,
one warmup batch and three timed batches per cell. Each of the 63 timed requests per
backend computed exactly depth + 2,048 prompt tokens, reused zero prefix tokens and
generated exactly 128. The upstream GB10 decode baseline comes from
[PR #13](https://github.com/eugene-kamenev/Infernix-dgx-spark-gb10/pull/13).
The native server uses a volume-backed PLE table with a 256 MiB cache. The upstream
launcher defaults to RAM residency. The PR does not give its actual launch command.

TG is the client's mean aggregate decode throughput across the three batches.
PP uses observed batch prompt tokens divided by elapsed time from the earliest request start
to the last first token, using server request completion timestamps and timings.
TTFT and total likewise span the batch. Single-request client PP estimates were
inflated by early stream headers. Paired columns list MTP first, then DFlash2.

| Depth | Clients | GB10 MTP TG t/s | N1X MTP TG t/s | N1X DFlash2 TG t/s | TG change | N1X PP t/s | N1X TTFT ms | N1X total ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 124.8 | 123.4 | 138.5 | +12.2% | 4160 / 4475 | 512 / 470 | 1543 / 1391 |
| 0 | 2 | 181.7 | 176.5 | 189.9 | +7.6% | 4533 / 4294 | 907 / 964 | 2356 / 2307 |
| 0 | 4 | 218.0 | 229.8 | 225.6 | -1.8% | 4285 / 4157 | 1912 / 1973 | 4127 / 4232 |
| 4096 | 1 | 119.5 | 128.4 | 125.4 | -2.3% | 4907 / 5119 | 1260 / 1210 | 2253 / 2257 |
| 4096 | 2 | 177.5 | 164.4 | 156.4 | -4.8% | 4996 / 5246 | 2464 / 2343 | 4090 / 3972 |
| 4096 | 4 | 206.9 | 218.0 | 205.8 | -5.6% | 5194 / 5184 | 4733 / 4742 | 7074 / 7212 |
| 8192 | 1 | 115.8 | 125.2 | 134.1 | +7.2% | 5181 / 5108 | 1983 / 2007 | 3002 / 2961 |
| 8192 | 2 | 173.5 | 184.0 | 170.3 | -7.4% | 5236 / 5219 | 3911 / 3924 | 5302 / 5422 |
| 8192 | 4 | 201.5 | 209.3 | 201.8 | -3.6% | 5196 / 5025 | 7885 / 8152 | 10317 / 10674 |

DFlash2 led on three of nine decode means. Run-to-run decode standard deviations
ranged from 2.0 to 33.5 tok/s for MTP and 2.9 to 20.7 tok/s for DFlash2.
These sequential runs establish workload-specific measurements, with limited
precision for small differences. An initial DFlash2 run used llama-benchy's
newline-normalized cached corpus (144,480 tokens versus 144,494 on first download).
Ten of its 84 requests including warmups had a one-token prompt shortfall. Its
nine decode means spanned 118.1–220.6 tok/s. The reported DFlash2 run restores
the original corpus bytes and verifies every timed request against the server log.

Two separate greedy prompts used three 192-token generations each with thinking
disabled. The Python JSON parser prompt averaged 166.3 tok/s with MTP and 200.4 with
DFlash2 (+20.5%). The original short-story prompt averaged 125.5 and 112.0
(-10.8%). The server reported 347/471 and 404/641 accepted/drafted on code, and
214/280 and 227/477 on prose (including n-gram proposals). Each answer contained
192 completion tokens and zero reasoning tokens. These short probes measure
generation speed only. Earlier low-reasoning probes spent much of their budget
on reasoning and averaged 142.8/180.6 on the code prompt and 135.4/123.6 on prose.
For the bundled template use the explicit API boolean `enable_thinking: false`;
the API rejected effort `off` and the template rejected API effort `none`.

## Qualification

Six native Op CTests and the DFlash2 projection oracle passed. A real-artifact
forward test compared 30,720 BF16 feature values exactly at five taps and three
columns; its two identical decode lanes agreed. That test uses W4A16 because
its direct reproducible harness rejects W4A4 narrow verification without the OMMA
fast path. Both end-to-end measurements exercised production W4A4 expert activations.

The converter accounted for all 81 source tensors and all ten shared K/V bindings.
Independent checks matched all 138,257,664 BF16 words and 307,200 sampled Q8
codes with their FP16 scales. Four focused DFlash2 converter tests passed.
The broader converter run had 19 passes and one pre-existing FP8 expert-bank
failure from an undefined `_BANK_CHUNK`. An initial overlapping build used
inconsistent model class layouts and failed at startup. Rebuilding all affected
objects resolved it. The native projection test build also needed an explicit
`<numeric>` include for `std::accumulate`.

---

# GB10 (`sm_121a`) branch changelog — 2026-12-04 — merge `origin/main` (eugene) and Qwen4 presets

## 1. Commit range and accounting

- Merge base: `abac119e1` (2026-12-01, `origin/main` at the fork's previous sync point).
- First parent (`main` before the merge): `a2ef9c8f6` (101 local commits after the base).
- Second parent (`origin/main`): `90a49a5a0` (23 commits after the base).
- Merge commit / current HEAD: `20a72bf5a`.
- Diff of the merge against its first parent: **97 files, 3,745 insertions, 701 deletions** (10 added,
  87 modified).
- `cuda-kernel-toolkit/` is an intentionally integrated toolkit and is excluded from the per-file
  enumeration below; the merge did not change it.

## 2. Why (GB10 invariants that govern the resolutions)

The merge brings eugene's Qwen4-35B-A3B support and retuned GB10 kernels. The fork keeps its hardware
invariants where the two histories overlap:

- **Unified LPDDR5X, no staging**: the routed experts stay in the one 128 GiB pool
  (`INFERNIX_EXPERTS_ON_GPU=1`, the integrated default). The merge takes upstream's UMA plan, which
  already counts the reclaimable pool in `kv_sizing_bytes`; the local branch would have counted it
  twice.
- **48-SM wave sizing and sliced-K launches** stay at the fork's GB10 constants and launch bounds over
  origin's reshaped kernels; no 170-SM / RTX 5090 constants are reintroduced.
- **1:1 FP32 accumulation** stays the default on the tuned routes; the new Qwen4 kernels come with
  their own FP32-accumulating schedules.
- **Grace 20-core big.LITTLE** CPU threading and the fork's `--decode-share` scheduling are preserved;
  origin's generation service now passes `to_engine_options(options_)`, which the fork adopts.
- Upstream math/config fixes and the Qwen4 artifact support are accepted as they are.

## 3. Subsystem breakdown

### `include/` and core runtime

| File | Action | What |
|---|---|---|
| `include/infernix/ops/screened_head.h` | M | Screened-head launch contract for the retuned head kernels |
| `include/infernix/types.h` | M | Public option/type additions used by the merged engine |
| `src/runtime/engine/engine.cpp`, `engine_plan.cpp` | M | Plan/option plumbing for the merged paths |
| `src/runtime/engine/model_instance.{h,cpp}` | M | Shared model-instance interface |
| `src/runtime/engine/qwen4_exp_instance.{h,cpp}` | M | Qwen4 UMA plan, `to_engine_options`, Qwen4 fast-path selection |
| `src/runtime/engine/inkling2_instance.cpp` | M | Conflict: took origin's UMA plan (reclaimable memory already in `kv_sizing_bytes`) |
| `src/runtime/expert_offload/expert_offload.h` | M | Offload plan fields used by the merged Qwen4 path |

### Ops and quantization

| Area | Action | What |
|---|---|---|
| `src/ops/linear/nvfp4/*` | M/A | Six GB10 shape tables (`n10240_k2048`, `n1024_k2048`, `n12288_k2048`, `n2048_k4096`, `n2048_k512`, `n9856_k2048`) and dispatch |
| `src/ops/linear/q8/*` | M/A | `n9856_k2048` Q8 shape and dispatch |
| `src/ops/linear_swiglu/nvfp4/*` | M/A | Fused shared-expert SwiGLU plan and kernel |
| `src/ops/gdn_input_proj/q8/q8_gdn_conv_columns.cuh` | M | Fused RHT-16 GDN input/conv snapshot geometry |
| `src/ops/hyper_connection/hyper_connection_mix_fused.cu` | M | Parameterized hyper-connection mix |
| `src/ops/kernel/gdn_gating.cuh`, `launcher/gdn_gating.cu`, `wrapper/gdn_gating.cpp` | M | Parameterized GDN gating |
| `src/ops/screened_head/*` | M | Hidden-grid sizing and the retuned screened head |
| `src/ops/offloaded_sparse_moe/*` | M | Narrow/wide W4A4 and A16 expert routes (OMMA narrow guard, tuned wide/narrow schedules) |
| `src/ops/linear/qsa_group.h`, `wrapper/gdn_input_proj.cpp`, `wrapper/linear_swiglu.cpp` | M | Group/launch plumbing for the changed routes |

### Model, MoE offload and frontend

| File | Action | What |
|---|---|---|
| `src/models/qwen4_exp/*` | M | Qwen4-35B-A3B forward, lossless forward, load, CPU rates, fast paths, Program |
| `src/models/qwen3_5/*` | M | Parameter binding, load, model, offload and Program updates from origin |
| `src/models/qwen3_5/frontend/tool_call_parser.cpp`, `tool_grammar.cpp` | M | Adjacent `</tool_call><tool_call>` calls and pushed tool-grammar fixes |
| `src/models/inkling2/program/program.cpp` | M | Conflict: took origin's `stage_draft` flag and valid-prefix truncation |

### Serving and tools

| File | Action | What |
|---|---|---|
| `src/serve/generation_service.cpp` | M | Conflict: `to_engine_options(options_)` |
| `src/serve/serve_options.{h,cpp}`, `apps/serve/main.cpp` | M | Merged option set and `to_engine_options` helper |
| `tools/convert/*` | M | Qwen4/Qwen3.5 converter updates (official recipes, GGUF, resources) |
| `tools/run_qwen4_35b.sh` | A | Origin's Qwen4 launcher (documented defaults for the new presets) |

### Tests, bench and docs

| File | Action | What |
|---|---|---|
| `tests/convert/test_ggml_import.py` | M | Conflict: took origin's new GDN order test |
| `tests/runtime/test_inkling2_kv_fit.cpp` | M | Conflict: took origin's `planned_free_after_weights` test |
| `tests/models/qwen3_5/*`, `tests/models/qwen4_exp/test_fast_paths.cpp` | M | Loading, runtime mechanisms, tool constraints and fast-path coverage |
| `tests/ops/*` | M | Linear, SwiGLU, GDN, hyper-connection, screened-head and offload coverage |
| `tests/test_serve_options.cpp`, `tests/test_tool_call_parser.cpp` | M | Option and parser coverage |
| `bench/ops/*` | M | Linear, NVFP4 and Q8 sweeps for the new shapes |
| `docs/README.md`, `docs/serving.md`, `docs/inkling2-mini.md` | M/A | Documentation from origin, merged with the fork's routing |
| `README.md` | M | Conflict: kept the fork layout and added the Qwen4-35B-A3B row |

## 4. Rebase/conflict-resolution policy for this merge

- **Unified memory and resident MoE**: keep the fork's integrated-GPU defaults (device-resident
  experts, reclaimable-pool accounting) over any host-offload default.
- **Accumulation and launch geometry**: keep the fork's 1:1 FP32 accumulation, sliced-K routes and
  GB10 launch bounds over RTX 5090/170-SM constants.
- **Math and config fixes**: accept origin's.
- **Conflicts**: take origin for the engine/plan and test files listed above; keep the fork's README
  structure and document the new model in it.
- **Upstream (`wallawalla47`) fixes**: selectively port, as recorded in
  [`docs/tasks/20261203-upstream-sync-tasks.md`](../tasks/20261203-upstream-sync-tasks.md). The
  first 2026-12-04 triage (§6) ported none; `4441d98c8` (§9) followed, then `fe475bb02` (§10, after
  a GB10 A/B).

## 5. New in this round: Qwen4-35B-A3B presets

- `recipes/qwen4-35b-a3b-{262k-1lane,1m-1lane,1m-2lane,524k-2lane,262k-4lane-524k-pool,262k-8lane-524k-pool,exact}.toml`
- `presets/qwen4-35b-a3b-*.sh` plus `presets/_qwen4_35b_common.sh`
- `tools/download_models.sh --qwen4` and the README/preset/recipe documentation.

The artifact is a single `.infernix` file plus its own n-gram volume under
`models/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix/`. Its native window is 1,048,576 tokens; only the 10
full-attention layers keep KV, so the 1M single-lane recipe needs no YaRN. The presets mirror
`tools/run_qwen4_35b.sh` (int8 KV, 16,384 prefill chunk, A4 experts, vision, MTP + n-gram drafts,
`reasoning-effort high`) and keep the n-gram table in RAM. They keep the fork's config-file convention,
so they omit the launcher's sampling flags (equal to the model's thinking preset) and its optional
tool/thinking-preservation flags (server defaults).

## 6. Verification

- `ninja -C build-native -j "$(nproc)" infernix-serve infernix_bench` green after the merge (370
  edges, device link included).
- Focused CPU tests from the merged paths pass: `infernix_serve_options_test`,
  `infernix_tool_call_parser_test`, `infernix_qwen4_exp_call_plan_test`,
  `infernix_qwen4_exp_rope_positions_test`, `infernix_qwen4_exp_memory_plan_test` and
  `infernix_qwen4_exp_fast_paths_test` (6/6).
- The Qwen4 configuration/math CPU tests pass too (7/7):
  `infernix_qwen4_exp_prefix_state_test`, `infernix_qwen4_exp_speculative_test`,
  `infernix_qwen4_exp_ngram_hash_test`, `infernix_qwen4_exp_ngram_volume_test`,
  `infernix_qwen4_exp_expert_activations_test`, `infernix_qwen4_exp_vision_window_test` and
  `infernix_qwen4_exp_vision_rg16_test`.
- The merged dense routes pass their oracles: `infernix_ops_linear_test linear_nvfp4_a16` and
  `linear_q8_a16` both exit 0, covering the six new NVFP4 shapes and the new Q8 `n9856_k2048` shape.
- `python3 -m py_compile` passes on every converter module and test changed by the merge. The
  converter test modules themselves cannot run here: they import `torch`, which this host does not
  have installed (the configured converter virtualenv is absent). Unverified on this host, not failing.
- All seven Qwen4 recipes pass `infernix-serve --plan` on an idle GB10 (measured after the 22:14 reboot,
  no other CUDA workload resident). Plan requirement / remaining unified memory: 262K single
  62.7 / 51.2 GiB; 1M single 71.9 / 41.9; 1M two-lane 84.3 / 29.5; 524K two-lane 72.2 / 41.8;
  262K four-lane with 524K pool 66.9 / 47.2; 262K eight-lane with 524K pool 68.6 / 45.5; exact 262K
  single 63.6 / 50.4. All plans exit 0. The 1M two-lane plan was refused (84.3 GiB against 79.1
  available) while a ~35 GiB CUDA co-tenant held the pool, so its 84.3 GiB need an otherwise idle GB10.
- `tools/download_models.sh --check --qwen4` confirms the artifact (22,827,107,584 bytes),
  conversion report (645,576 bytes), and FP8 n-gram volume (20,480,462,848 bytes) at the paths the
  presets expect; the Hub's own `blobs=true` metadata lists those exact sizes, so the local files are
  the published ones.
- `qwen4-35b-a3b-262k-1lane.sh` smoke-started on port 8104: weights 21.2 GiB loaded, device model
  20.30 GiB, INT8 KV 3.01 GiB, ready in 17.2 s, capacity 262,208 tokens, listening. A live
  Chat Completions request with bundled-template `chat_template_kwargs.enable_thinking=false` returned
  `Hello!` (3 completion tokens) on port 8105. Two earlier probes with `reasoning_effort=none/off`
  returned HTTP 400 because those values are not accepted as effort strings by the bundled template;
  the successful request used the template's explicit thinking switch instead.
- Startup reporting for resident experts contradicted itself: a device-resident Qwen4 still logged
  `expert cache: no saved state yet` (no cache exists), and `RAM plan: experts 1.0 GiB` beside
  `every expert fits in RAM (0.0 GiB)`. The Program now skips the frames' warm start when the experts
  are on device, the Info plan line reports `0.0 GiB (on device)` as the Debug one already did, and the
  Host ledger reports `no expert bytes in RAM` when there are none. Rebuilt and re-started: the startup
  now logs `RAM: … free; no expert bytes in RAM`, `RAM plan: experts 0.0 GiB (on device)` and no
  expert-cache line; the focused 13-test selection still passes (12 passed, 1 skipped).
- Ported `4441d98c8` (upstream): a response that ran server-side tools reported one too few decode
  intervals per extra generation in its per-token rates (two generations of three tokens over 40 ms
  each read 16 ms/token instead of 20). `GenerationOutcome::merged_output_intervals` now carries the
  summed intervals, `output_token_intervals()` serves them to the metrics row, console sample,
  request-done record and `timings` object. Verified: `infernix_anthropic_schema_test`,
  `infernix_console_stats_test` and `infernix_metrics_contract_test` (a merged row of 6 tokens over
  80 ms reads 50 tok/s, not 62.5) pass, as do `infernix_openai_responses_test` and
  `infernix_openai_schema_test`; `docs/serving.md` describes the per-generation intervals.
- `bash -n` passes on all seven Qwen4 launchers, the shared launcher, and `tools/download_models.sh`;
  `git diff --check` passes. These local launcher/download/preset changes are not committed yet.

## 7. Ported after the merge: NVFP4 prompt-attention rescale skip (`fe475bb02`)

The remaining portable upstream change became testable after the Qwen4 work. The DFlash2 rows commit
(`d592f0fab`) cannot run on this Qwen4 artifact: its components are text, vision and MTP, with no
DFlash2 drafter, so `dflash2_` is false and the rows path is unreachable. The other candidates are
feature-scale or gated. `fe475bb02` is bit-exact: when no row moved its maximum the history factor is
exactly 1 and the rescale multiplies are skipped; this build sets no FTZ or fast-math.

- `src/ops/softmax_attention/common/causal_softmax.cuh`: `causal_warp_rescales`, the warp vote.
- `src/ops/softmax_attention/dense/causal_cache/nvfp4/tiled_mma.cuh`: the rescale loop runs under it.
- Measured with `infernix_causal_softmax_attention_bench` (d256-h24-kv4, NVFP4 KV, B=1, W=1024, cold
  L2, graph execution, 51 repetitions, six interleaved rounds, min-of-51): 8K visible keys 3,378 ± 5 µs
  before vs 3,320 ± 4 µs after (−1.7 %). 32K leaned −1.8 % but its minima scattered ±4 %, and 128K did
  not separate from the clock drift; a first round's medians for the same case moved 3.37–3.93 ms, so
  the minimum is the estimator. The claim is op-level, not end-to-end.
- `infernix_ops_attention_test softmax_attention --kv-dtype nvfp4` passes (quality mae 0.00482,
  rmse 0.00614, rel_rmse 0.0884, max_abs 0.0264), `infernix_cuda_stack_check` passes, and
  `infernix-serve` was rebuilt.

## 8. Screened-head turn boundary (2026-12-04)

A Qwen4-35B-A3B agent request degenerated into 128,000 newline tokens (4,094,654 `\n`) right after its
reasoning, at the first token of the answer/tool call; the n-gram drafter copied the newlines to the
client's 128,000-token limit. The screened LM head is approximate — a token whose row the 2-bit screen's
candidate rule drops is never rescored exactly — and it is on by the owner's speed decision ahead of its
gate (2026-10-25).

- `Qwen4ExpInstance` passes the chat template's reasoning-close token (`Frontend::output_markers()`;
  #248069 in the Qwen4-35B-A3B bundle) to the Program's options.
- `Program::screened_round` keeps the approximate head off the round that produces a request's first
  generated token and the token after the reasoning close (`screened_boundary_round`), where the answer
  or a tool call starts.
- `INFERNIX_TMP_SCREENED_TURN_BOUNDARY=0` restores the old behaviour for the A/B.
- Verified: `infernix_qwen4_exp_fast_paths_test` covers the boundary predicate; the startup debug line
  reports the bound close token (`screened head: … #248069`); a tool-call request (81 tools) and a
  reasoning request (130 reasoning tokens, then content) run normally on the patched server. The failing
  prompt itself was not reproduced (the reconstruction is 282,793 tokens against the original 299,615),
  so the rule's effect there still needs the `INFERNIX_TMP_SCREENED_TURN_BOUNDARY` A/B.

## 9. Screened verification rounds (2026-12-05)

The exact failing prompts were replayed and the boundary rule did not change the outcome: the screened
head's **verification** path is the leak. A verification round commits the drafts (n-gram copies, MTP,
trees), and it was served by the same approximate screened head as plain decode. The op's contract
guarantees the exact argmax only while its true row lies in the screen's candidate set; a draft inside
that set can therefore be accepted where the exact head would reject it, and the accepted token then
feeds the next round (the n-gram copy keeps proposing from it). Session `54bcb19f` shows the pattern:
`ngram 10,094/10,116 accepted` (99.8%) and ~630 tok/s as the answer degenerated into whitespace.

- `Program::screened_round` now uses the exact head on every verification round (`columns > 1`); the
  screened head stays on plain single-column decode and on the turn-boundary rule of §8.
- `INFERNIX_TMP_SCREENED_VERIFY=0` restores the screened verification rounds for the A/B.
- Evidence: the same 54bcb prompt (56,523 tokens) on a fresh server commits different tokens under the
  two arms (screened verification: a `mcp__comfy__set_workflow_slot` call; exact verification: a short
  text stop), which proves the screened verification changes committed tokens; the original session's
  sequence (seven prior requests) is still needed to replay the whitespace run itself.
- Cost: the screened head's MTP-3 verification gain (+3.7 % in the registry) is given up; plain decode
  keeps its +7.5 %. The registry row now scopes the fast path to plain decode.

## 10. Screened-lm-head off by default (2026-12-05)

The early-stop/whitespace degeneration was not the drafter's verification: the exact route on the same
prompt produced a coherent answer while the fast route (A4 + INT8 KV + speculation) stopped with a few
characters at the reasoning -> content boundary. The remaining approximate head on plain decode was the
`screened-lm-head` fast path, on ahead of its gate since 2026-10-25. It is now **off by default** (an
unregistered candidate, `--fast-path screened-lm-head`); the Program's boundary and verification
exclusions stay in place should it be re-enabled. The 05b436a4 prompt (42,741 tokens) on the 1M recipe
now answers coherently (`fast paths | on (12)` instead of 13); the cost is the +7.5 % plain-decode and
+3.7 % MTP-3 gains. `test_fast_paths` updated to assert the path is off by default.
