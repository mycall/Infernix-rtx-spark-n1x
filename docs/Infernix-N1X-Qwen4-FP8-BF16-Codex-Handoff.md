# Qwen4-35B-A3B FP8/BF16 on RTX Spark N1X

**Codex implementation handoff · December 29, 2026**

[mycall/Infernix-rtx-spark-n1x](https://github.com/mycall/Infernix-rtx-spark-n1x/tree/n1x-native) · `n1x-native` · Windows 11 ARM64 · 128 GB unified memory

## Implementation status · December 29, 2026

The [native guide](qwen4-fp8-n1x.md) records the implemented commands, including the separate DFlash2 companion, and the [N1X results](../bench/n1x/20261229-qwen4-fp8.json) cover FastQ and the conversion fixture. The ARM64 build and synthetic FP8 and P12 tests passed. All source files passed digest checks. The official FP8 target and table passed full verification and produced real native logits. The raw BF16 Engram and lossless P12 copy matched every row. The native FP8 server passed the smoke checks. The complete verified set is published under `$HOME/models/Qwen4-35B-A3B-FP8-N1X`. The owner requested accuracy-only checks on the shared system. Defer speed comparisons. See the native guide for the live qualification status and historical coding checks. Keep the existing FastQ launcher defaults.

## Assignment for Codex

Implement, build, run and qualify a second Qwen4 profile on the owner's N1X. Keep the working NVFP4 FastQ-RHT16 model and launch defaults intact. The new profile prioritizes accuracy for coding, reasoning, retrieval and tool use. Optimize speed within that constraint. Deliver a repeatable conversion from official weights, a local native server, verification tools, paired N1X measurements and exact reproduction commands. Continue through the full run when the hardware and weights are available.

**The first milestone is a working official FP8 model.** Preserve its routed expert codes, dense tensors and own FP8 Engram. Then test replacing only the Engram with Qwen's BF16 table stored losslessly as P12. Keep both options. Select the best evidenced configuration. A larger table alone does not establish better task accuracy. If results are inconclusive, retain the official checkpoint pairing as the default and expose the hybrid explicitly.

**Do not requantize FastQ or a GGUF.** Keep the original tokenizer, chat template and special tokens. Use the official BF16 release as the fidelity reference when available. Distinguish exact preservation of checkpoint values, arithmetic reproducibility and task success. They answer different questions.

## 1. Establish the starting point

Read the checkout's [AGENTS.md](https://github.com/mycall/Infernix-rtx-spark-n1x/blob/n1x-native/AGENTS.md), nested instructions, README, numerical acceptance policy and native refresh notes. Record the work plan, baselines and tests before changing code. Recheck these observations against the actual working tree and skip work already integrated.

| Inspected branch surface | Action |
|---|---|
| `tools/convert/__main__.py`, `official_recipes.py`, `qwen4_exp.py` | Existing recipe CLI and block-FP8 import machinery. The inspected registry has Qwen3.8 FP8 and Qwen4 NVFP4 variants, lacks `qwen4_35b_a3b_fp8`. |
| `tools/flash_next/ngram_bf16.py`, `verify_artifact.py` | Reuse, audit model-specific constants and extend to Qwen4. Check for newer P12 support before porting. |
| `src/models/qwen4_exp/{config.cpp,load.cpp,weights.h,expert_offload.h,execution/,program/}` | Trace artifact validation, model geometry, expert placement and route selection into `src/ops` and `src/runtime`. Follow actual symbols if moved. |
| `tools/run_qwen4_35b.ps1` → `tools/invoke_qwen_server.ps1` | The wrapper delegates to a shared launcher. Its Qwen4 path hardcodes FastQ filenames, INT8 KV, eight lanes and a 1,048,576-token pool. It normally adds A4 expert activations, draft pruning and an external draft path. Changing only the model directory is insufficient. |
| `bench/n1x/Test-Speed.ps1`, `Invoke-SpeedSession.ps1`, `SpeedMetrics.ps1` | Reuse the measurement code. Audit automatic server launches and model assumptions. Never benchmark FastQ accidentally under the new label. |

Run from the repository root in PowerShell 7.

```powershell
git status --short --branch
git remote -v
git rev-parse HEAD
git branch --show-current
git log -1 --format="%H %s"
git grep -n -E 'qwen4_35b_a3b_fp8|fp8_expert_b128_v1|Fp8ExpertBankSource|ngram_p12|expert-fp8|INFERNIX_EXPERTS_ON_GPU' -- tools src tests
```

Work from `n1x-native`. Preserve uncommitted changes and existing local paths. Isolate unrelated work if necessary. Leave `main`, the paused `n1x-wslc`, running services and deployed models alone. Keep changes local unless asked to publish. Use a separate model directory, cache namespace, port and build directory. Never check weights or private prompt logs into Git.

### Reconcile the two upstreams

1. Verify the remote URLs. The fork's `upstream` is [Eugene's GB10 fork](https://github.com/eugene-kamenev/Infernix-dgx-spark-gb10). [Wallawalla47/Infernix](https://github.com/Wallawalla47/Infernix) is the source for the newer FP8 work. Fetch source refs separately without repointing existing remotes. Resolve and log full SHAs. Compare the fork with both sources by feature and tests.
2. Use the [Qwen4 guide](https://github.com/Wallawalla47/Infernix/blob/main/docs/qwen4-35b-a3b.md) and [release history](https://github.com/Wallawalla47/Infernix/releases) to trace dependencies. Useful historical anchors are `f07ff163c` for FP8 support, `82581da76` for prompt kernels and `windows-2026.12.29.1` for a later reference. Verify the commits with Git. Inspect subsequent fixes, especially artifact scale counts, loader validation and long-position math.
3. Prefer targeted backports of the missing converter, codecs, loader, execution paths and tests. Compare patches before cherry-picking. Map upstream `qwen4` and `qwen4_moe_text` conventions to the fork's `qwen4_exp` family, checking configuration semantics and tensor layouts. Keep Windows ARM64, HTTP.sys and SM121a code. Do not import the x64 binaries or assume RTX 5090 kernels, cache policy and shape thresholds are portable.
4. If a full GB10 refresh is actually needed, follow the fork's merge procedure. Record the revisions, changes, exclusions and results in `docs/gb10/YYYYMMDD-changelog.md` using the actual implementation date. Preserve attribution. Document the mapping between upstream changes and local code.

## 2. Produce and prove the model files

### Inputs and storage

| Input | Purpose |
|---|---|
| [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | Required target. Pin a revision with the December 7 MTP update or a verified successor. |
| [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | BF16 reference and original Engram source. Resolve needed shards from the tensor index, including hash buffers. |
| [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | Speculative drafter. Validate tokenizer and hidden-state bindings. |
| [Upstream FP8 artifact](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-FP8-Infernix) and [P12 volume](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix) | Independent fixtures if available. The P12 file is hosted with NVFP4. Use only the specified table for that test. |

Folder to include model files is in ~\models

Inventory existing local caches first. Pin revisions and log filenames, sizes and hashes. Check free disk for inputs, staging, raw BF16 table, output and verification. Stream shards and avoid duplicate downloads. The published FP8 bundle is about 40.1 GB plus 20.5 GB for its table, or 34.5 GB for P12. These are decimal file sizes. One bundle with both alternate tables occupies about 95.1 GB before source files and temporary data. Load one table at a time.

### Converter contract

- Register `qwen4_35b_a3b_fp8`. Preserve all 40 layers × 256 routed experts, top-8 routing, 2,048 hidden width and 512 expert width. Import E4M3FN codes and 128 × 128 block scales directly. Verify scale orientation, expert order and gate/up/down bindings. Check that FP32 scale words round-trip through the required BF16 representation or reject them with tensor coordinates. Never silently round an incompatible source.
- Preserve every original target dtype, including BF16 dense projections, attention/indexer, shared experts, mixers, embeddings, final head and original control tensors. Use W8A16 for FP8 experts. Maintain the vision path. Keep Qwen4's updated MTP and DFlash2 separate from target verification. Follow upstream's Q4/Q8 MTP recipe and NVFP4/Q8 DFlash2 recipe for drafts only. Avoid inheriting Flash-Next's Q2 MTP policy.
- Support the native v3 artifact, numbered parts, conversion report and matching FP8 volume. Verify discovery starting at part one. Support the fork's companion drafter layout when bundling is unavailable. Preserve old artifact readers and flags. Record the chosen draft layout in the manifest.
- Provide a reproducible PowerShell build entry point with explicit local paths, preflight, dry run and no overwrite by default. Probe Python 3.11, PyTorch, NumPy and required packages. Support CPU conversion using `--device cpu` with bounded workers. If native Python dependencies are unavailable, use a compatible conversion host and transfer verified files. Build and serve natively on N1X.

The following is the **intended CLI after the port**. Verify against the implemented parser, adapt to the fork's supported draft layout and record the actual successful command. Set the three environment variables to local paths. Use a fresh output directory.

```powershell
$ErrorActionPreference = 'Stop'
$target = $env:QWEN4_FP8_DIR
$draft = $env:QWEN4_DFLASH2_DIR
$out = $env:QWEN4_N1X_OUT
if (!$target -or !$draft -or !$out) { throw 'Set the three model paths first.' }
New-Item -ItemType Directory -Path $out -ErrorAction Stop | Out-Null
python -m tools.convert --model "$target" --recipe qwen4_35b_a3b_fp8 `
  --components text,vision,mtp,dflash2 --source "dflash2=$draft" `
  --proposal --screen-heads --name Qwen4-35B-A3B-FP8-N1X `
  --out "$out\Qwen4-35B-A3B-FP8-N1X.infernix" `
  --ngram-out "$out\Qwen4-35B-A3B-FP8-N1X.ngram" --device cpu
if ($LASTEXITCODE) { throw 'FP8 conversion failed' }
```

Write to staging first. Validate all source-to-artifact bindings and exact target values with an independent reader. Compare all 10,240 expert records and scales, every preserved tensor and all 160,003,584 Engram rows for the expected revision. Validate compressed draft data independently from target fidelity. Report mismatch counts, first differing indices, source revision and artifact IDs. Fail on malformed geometry, missing parts, bad scales or wrong table. Byte-identical whole files are unnecessary when IDs or metadata vary.

### BF16 P12 variant

Port `tools.flash_next.ngram_p12` and matching native reader, metadata, format checks and tests if missing. Use the BF16 checkpoint to create the raw volume, then pack and verify. The upstream invocation pattern follows. Check each exit code in the wrapper and stop dependent steps on failure.

```powershell
python -m tools.flash_next.ngram_bf16 --model "$env:QWEN4_BF16_DIR" --out "$out\raw-bf16.ngram"
python -m tools.flash_next.ngram_p12 --source "$out\raw-bf16.ngram" --source-width 128 --out "$out\bf16-p12.ngram"
python -m tools.flash_next.ngram_p12 --source "$out\raw-bf16.ngram" --source-width 128 --out "$out\bf16-p12.ngram" --verify --rows all
```

Compare every unpacked BF16 word against source, including escape cases and the last block. Test direct runtime reads against independently decoded rows. Confirm hash buffers, vocabulary, row geometry and source identity. The inspected converter validates volume identity and source format. Preserve those checks. Add explicit compatible alternate-volume binding if needed, with a validated manifest or separate bound artifact. Never relabel P12 as FP8 or bypass a volume-ID mismatch. Invalidate prefix and expert caches when identities or semantics change.

## 3. Build and run on native Windows ARM64

Follow the checkout's ARM64 Native Tools Command Prompt setup. Verify the compiler, CUDA toolkit and runtime DLLs, current driver, GPU capability and vcpkg triplets. The inspected README targets CUDA 13.5 and `sm_121a`. Keep the known-good build intact. Start with this separate build in **cmd.exe** using the repository's prerequisites.

```bat
"%VCPKG_ROOT%\vcpkg.exe" install ffmpeg[core,avcodec,avformat,swscale]:arm64-windows curl[core,ssl]:arm64-windows libjpeg-turbo:arm64-windows --host-triplet arm64-windows
cmake -S . -B build-win-arm64-fp8 -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_TOOLCHAIN_FILE=%VCPKG_ROOT%/scripts/buildsystems/vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=arm64-windows -DVCPKG_HOST_TRIPLET=arm64-windows -DBUILD_TESTING=ON
cmake --build build-win-arm64-fp8 --target infernix-serve
set "PATH=%VCPKG_ROOT%\installed\arm64-windows\bin;%CUDA_PATH%\bin;%PATH%"
build-win-arm64-fp8\apps\infernix-serve.exe --help
```

Check each result. Confirm ARM64 executable and dependencies, actual SM121a device code and absence of silent CPU emulation. Build applicable test, CLI, inspection, perplexity and certification targets discovered from CMake. Run targeted Python tests, native CTest and real-model tests. Record skipped tests and reasons. Keep the same environment when starting PowerShell 7.

### Runtime and launcher changes

1. Start with plain, single-request text generation. Validate the new model loader, FP8 shapes, prefill, decode, state restoration, logits and termination before adding speculation. Preserve the numerical contract for recurrent state, accumulation, sparse attention and positional math. Audit the upstream long-position RoPE corrections before testing beyond 218K.
2. Add an explicit opt-in profile through the shared launcher or a thin separate wrapper. An example new interface is `tools/run_qwen4_35b.ps1 -Variant FP8 -ModelDirectory <dir> -Backend plain`. Expose the executable, manifest or first model part, table, optional draft path, context, pool, lanes, port and model ID. Resolve files deterministically. Fail with a useful diagnostic on conflicting inputs. No automatic FastQ fallback or hidden downloads.
3. Use loopback and a free port separate from the owner's server. Start with one lane, 32K context and a matching KV budget. Move to 262,144 once measured. Use the fork's `bf16` KV mode, exact dense weights and 16-bit-class expert activations. Inspect actual K/V dtypes. Separate plain, reproducible, lossless-reference and production profiles. Use lossless only for short reference runs where supported, with speculation off. It preserves the selected checkpoint's arithmetic and cannot restore original BF16 expert weights.
4. Remove inherited A4, Dense8 conversion, reduced-precision prompt paths, draft pruning, expert skipping, LoRA, LoopCD, forced reasoning termination and speculative shortcuts from the initial profile. Explicitly set draft pruning to zero in the child process. Keep all eight selected experts. Use the official template with preserved thinking. Match reasoning effort and sampling on both sides of every comparison. Start with high, test xhigh separately for hard coding tasks.
5. Emit an effective configuration record after loading. Include build SHA, model and volume IDs, actual dtypes, attention/experts routes, weight placement, KV allocation, draft source, speculation, memory headroom and fallbacks. Verify the model ID through the live API and complete streaming and nonstreaming chat, tool call with follow-up, cancellation and image smoke tests. Exercise native server restart and cache isolation.

## 4. Optimize N1X without reducing target precision

Change one factor at a time. Keep an independently selectable baseline for every optimization.

| Order | Experiment | Evidence required |
|---|---|---|
| 1 | GPU-accessible FP8 expert residency | Measure expert mapping, GPU budget, CPU expert calls, transfers, evictions, duplicate backing allocations and page faults under load. Aim for all 10,240 experts accessible to CUDA without per-token staging. |
| 2 | FP8 prefill and decode | Port and test upstream `expert-fp8-pair` and `expert-fp8-decode` where applicable. Profile real Qwen4 matrix sizes and verification widths. Qualify numerics independently before enabling. |
| 3 | Engram and KV placement | Compare RAM-resident versus volume-backed reads, including the fork's parallel gather. Test lossless `bf16p` alongside `bf16` if supported. Verify decoded values and handle exceptional rows explicitly. |
| 4 | Speculation | Compare plain, updated MTP and RadixArk DFlash2 with automatic draft length. Add proposal/screen heads and n-gram reuse individually. Retain full target verification and correct sampled acceptance. |
| 5 | Long sessions | Trial [Tencent DSpine2](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8) as a separate optional companion only after the core run. Test long C1 histories. Choose by measured verification cost and acceptance. |
| 6 | Scheduling | Profile graph replay, prefix-cache reuse, chunk sizes, C4/C8 batching and tail latency. Keep the reproducible route request-invariant. |

**Unified memory budgeting.** Windows GPU and CPU allocations draw on the same physical memory. Do not add the advertised dedicated and shared figures as independent pools. Check OS commit, available physical RAM, WDDM local/nonlocal budgets, CUDA free memory, peak working set, cold-load transients and steady state. Account for graph captures, workspace, KV, vision, table caching and file-backed pages. Verify that `INFERNIX_EXPERTS_ON_GPU=1` actually selects a working FP8 route. Prefer a single live copy of expert data. If pressure develops, reduce lanes, KV reservation or table residency before changing precision. Never change the owner's BIOS, power settings or memory partition automatically.

**Numerical discipline.** Decode packed operands independently. Use the repository's FP32/FP64 and exact oracles at real shapes and cast boundaries. Include scale handling, tail tiles, indexed attention, GDN updates, router ties, draft rollback, cache resume and multi-row verification. Register a fast path only after it satisfies the repository's numerical criteria and demonstrates a repeatable N1X gain. Keep request-dependent rounding out of the reproducible route.

## 5. Qualify accuracy before choosing speed

### Lock the comparison before seeing results

Use a versioned, public or synthetic task manifest with task IDs, exact tokenized prompts, expected outputs or deterministic graders, seeds, context, reasoning policy and token budgets. Keep tuning and held-out tasks separate. Use the same compatible tokenizer, tools, sampling and preserved thinking. Check raw token IDs for Unicode, non-NFC text, code, role delimiters and tool schemas. Compare the following configurations sequentially on the same N1X.

| Run | Target and table | Purpose |
|---|---|---|
| A | Existing FastQ-RHT16 production settings | Preserve the owner's actual speed and quality baseline. Also run matched plain settings where feasible. |
| B | Official FP8 target, own FP8 table, plain 16-bit-class execution | Primary reference for changes to the runtime. Check against independently produced official FP8 logits. |
| C | B with only BF16 P12 substituted | Measure the isolated Engram effect. Compare raw BF16 and P12 on identical inputs for codec parity. |
| D | B and C with qualified execution optimizations and drafting | Find the fastest validated deployment for each pairing. |
| E | Official full BF16 on a capable reference host, or precomputed trusted outputs | Measure closeness to the original model. Use short teacher-forced slices if full inference is impractical. |

If E is unavailable, state the narrower reference explicitly. Never label self-comparisons as BF16 parity. Optional UD3.5 Q8 comparisons are external benchmarks and should identify the runner, table and template.

### Evidence and decision rules

- **Artifact integrity is mandatory.** Require zero unexpected mismatches for imported target words, scales, matched table rows and lossless codecs. Test corrupt, mismatched and truncated inputs. Require the existing FastQ launcher and an unrelated shared-launcher profile to retain their previous argument behavior.
- **Arithmetic and decoding.** Compare teacher-forced next-token distributions on fixed positions, KL(reference ∥ candidate), perplexity, top-1 agreement, close-logit margins and first divergence. Use full logits in a common vocabulary and stable precision. Spot-check near layer boundaries and long cache resumes. Qualify each changed operation against the independent oracle. Test greedy verification against plain decode, investigate divergences, and require exact invariance where the route promises it. Test sampled speculation against the target distribution across seeds. A matching greedy example alone is insufficient.
- **Task accuracy.** Suggested initial suite of 60 held-out tasks with 20 executable coding/debugging tasks including C#, PowerShell and Rust, 12 multi-turn tool/JSON tasks, 12 retrieval tasks with distractors at varying positions, 10 reasoning tasks and 6 multilingual tasks. Run three paired seeds for stochastic comparisons. Use sandboxed tests and synthetic tools. Score first-pass success, successful completion, invalid calls, retries, loops, truncation and generated tokens per success. Report results by category and paired task-level confidence intervals. Expand inconclusive subsets before claiming an improvement. Use available LiveCodeBench, DeepSWE or Terminal-Bench harnesses for follow-up and identify subsets correctly.
- **Speed and reliability.** Run the same cold and warm cases at 2K, 8K, 32K, 128K and approximately 250K input tokens with room for output. Test C1 first, then C4 and C8 at shorter contexts that fit. Report actual pool and per-request context. Exercise 512K and 1M separately only when memory permits. Alternate run order, warm up, collect at least five measured short runs per configuration and distinguish small long-run samples. Record power mode, temperature and throttling. Report TTFT, prefill, per-request and aggregate decode, p50/p95 latency with sample counts, acceptance, accepted tokens per round, cache-hit ratio, peak memory and wall time per successful task. Separate fixed-work speed tests from free-running accuracy tests. Run a sustained multi-turn session with cache reuse, cancellation and restarts.
- **Selection.** Disqualify broken or unverified numerical paths. Retain the official FP8 baseline if an optimization introduces unresolved accuracy regressions. Prefer the configuration with the strongest supported held-out success, prioritizing coding and tool reliability. For comparable accuracy, select lower time per successful task and then better latency. Report uncertainty. Do not impose an estimated tokens/s target or assume P12, FP8 or a drafter improves accuracy.

## 6. Optional research after the baseline ships locally

If confirmed FP8-to-BF16 error remains material, evaluate restoring selected routed experts from the original BF16 checkpoint. Start with one layer or expert bank and measure held-out effects before adding mixed-format dispatch. Choose candidates using calibration-only activation-weighted error, routing frequency, routing changes and output divergence. Document the storage change, bank metadata, codec version, loader checks and separate CUDA paths. Measure bandwidth and memory. Never upcast FP8 and describe it as restored BF16. Keep this experiment isolated from the deliverable and defer it if evidence does not support the added complexity.

## 7. Completion checklist and return format

- [ ] Provide exact commands for dependency setup, native build, source acquisition, conversion, verification, startup, API smoke test, benchmark reproduction, shutdown and rollback. Record full Git and model revisions.
- [ ] Produce the local FP8 artifact set, report, validated table choices and portable manifest. Document the actual generated filenames, hashes and artifact/volume pairing.
- [ ] Show the native server serving the new model and loading FastQ unchanged. Include sanitized effective startup records and regression test results.
- [ ] Save scripts, concise native setup documentation, a dated changelog and machine-readable benchmark results under the repository's normal paths. Keep local weights, large traces and private data outside Git.
- [ ] Return a table of measured A–E results, a recommended default, known limitations and an explicit list of untested routes. For rollback, stop only the test process, select the untouched original executable and FastQ model directory, and use the original launcher defaults.
- [ ] If hardware, tools, disk or model access are missing, complete all independent implementation and fixture tests. Give exact blocked commands, missing prerequisites and the next runnable step. Distinguish implemented, built, launched and numerically qualified. Do not claim N1X validation without a real run.

### Primary references

- [Fork conversion guide](https://github.com/mycall/Infernix-rtx-spark-n1x/blob/n1x-native/docs/weight-conversion.md) · [Recipe registry](https://github.com/mycall/Infernix-rtx-spark-n1x/blob/n1x-native/tools/convert/official_recipes.py) · [Shared launcher](https://github.com/mycall/Infernix-rtx-spark-n1x/blob/n1x-native/tools/invoke_qwen_server.ps1)
- [N1X benchmarks](https://github.com/mycall/Infernix-rtx-spark-n1x/tree/n1x-native/bench/n1x) · [Fork numerical policy](https://github.com/mycall/Infernix-rtx-spark-n1x/blob/n1x-native/docs/maintainer/model-quality.md)
- [Upstream Qwen4 conversion and execution](https://github.com/Wallawalla47/Infernix/blob/main/docs/qwen4-35b-a3b.md) · [CLI contracts](https://github.com/Wallawalla47/Infernix/blob/main/docs/cli.md) · [Unsloth evaluation methodology](https://unsloth.ai/docs/basics/dynamic-3.0-ggufs/unsloth-dynamic-3.5-ggufs)

Use the pinned sources and actual build's help output to resolve any drift since this handoff. Treat published RTX 5090 and GB10 measurements as context only.
