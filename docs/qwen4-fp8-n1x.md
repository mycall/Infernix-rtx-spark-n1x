# Official Qwen4 35B FP8 on RTX Spark N1X

**Status on 2026-12-29** — Native build and fixture tests passed. FastQ served locally. All downloads and source hashes passed. The native FP8 target loaded with device experts and produced finite logits. The target, raw BF16 and P12 tables passed full row checks. FP8 served chat, tools and JPEG requests on the isolated loopback port. Keep `./tools/run_qwen4_35b.ps1` as the production command. The experimental profile defaults to plain FP8 with its own Engram.

See the [port record](gb10/20261229-changelog.md), [source inventory](../tools/flash_next/qwen4_35b_sources.json), [frozen diagnostic inputs](../bench/n1x/qwen4-probes.json) and [N1X measurements](../bench/n1x/20261229-qwen4-fp8.json). The handoff's combined DFlash2 command does not apply to this fork. MTP lives in the main artifact and DFlash2 uses a separate companion.

## Environment

From the repository root, use the [native Windows prerequisites](../README.md) with CUDA 13.5 and the ARM64 Visual Studio toolset. This machine already has the dependencies below. Only run the installation commands for missing dependencies in a new environment. The CPU converter uses an x64 Python 3.11 environment under Windows emulation. The engine, CUDA code, tests and HTTP.sys service are native ARM64.

```powershell
$deps = "$env:LOCALAPPDATA/infernix-native-deps"
$py = "$deps/convert311/Scripts/python.exe"
uv venv --python cpython-3.11-windows-x86_64-none "$deps/convert311"
uv pip install --python $py --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
uv pip install --python $py numpy==2.4.6 safetensors==0.8.0 pytest
uv tool install huggingface_hub
```

Use cmd.exe with Visual Studio 18 Professional. This build shares the existing ARM64 dependency tree. The vcpkg install line is for provisioning a missing tree.

```bat
call "C:\Program Files\Microsoft Visual Studio\18\Professional\Common7\Tools\VsDevCmd.bat" -arch=arm64 -host_arch=arm64
set "VCPKG_ROOT=C:\Program Files\Microsoft Visual Studio\18\Professional\VC\vcpkg"
set "DEPS=%LOCALAPPDATA%\infernix-native-deps"
"%VCPKG_ROOT%\vcpkg.exe" install ffmpeg[core,avcodec,avformat,swscale]:arm64-windows curl[core,ssl]:arm64-windows libjpeg-turbo:arm64-windows --host-triplet arm64-windows --x-install-root="%DEPS%\installed"
cmake -S . -B build-win-arm64-fp8 -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_TOOLCHAIN_FILE=C:/Program Files/Microsoft Visual Studio/18/Professional/VC/vcpkg/scripts/buildsystems/vcpkg.cmake" "-DVCPKG_INSTALLED_DIR=%LOCALAPPDATA%/infernix-native-deps/installed" -DVCPKG_TARGET_TRIPLET=arm64-windows -DVCPKG_HOST_TRIPLET=arm64-windows -DBUILD_TESTING=ON "-DPython3_EXECUTABLE=%LOCALAPPDATA%/infernix-native-deps/convert311/Scripts/python.exe"
cmake --build build-win-arm64-fp8 --parallel 16 --target infernix-serve infernix infernix-certify infernix_qwen4_exp_ngram_volume_test infernix_artifact_reader_test infernix_qwen4_exp_forward_real_test infernix-perplexity infernix_ops_offloaded_moe_test infernix_ops_elementwise_test
set "PATH=%DEPS%\installed\arm64-windows\bin;%CUDA_PATH%\bin;%PATH%"
build-win-arm64-fp8\apps\infernix-serve.exe --help
dumpbin /headers build-win-arm64-fp8\apps\infernix-serve.exe | findstr /i ARM64
cuobjdump --list-elf build-win-arm64-fp8\apps\infernix-serve.exe | findstr /i sm_121a
ctest --test-dir build-win-arm64-fp8 -R "^infernix_(artifact_reader|ple|qwen4_exp_ngram_volume|qwen4_exp_forward_real|offloaded_moe_fp8|offloaded_moe_ggml_cpu|offloaded_moe_ggml_a8_cpu|offloaded_moe_qwen4_35b)_test$" --output-on-failure
pwsh -NoProfile
```

## Acquire and prepare

Run in PowerShell 7.2 or later. The three inputs total 104.81 GB. Allow another 142 GB free for the combined conversion, plus space for the build and logs. The PLE source includes only the BF16 index, config and shards 1–11 and 33 selected by the Engram tensor names. It cannot serve as a full BF16 reference.

| Local folder under `$HOME/models` | Source | Pinned revision |
|---|---|---|
| Qwen4-35B-A3B-FP8 | [Qwen FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | `96ea0a8503cae69ab63ba4710bce595e50d2998e` |
| Qwen4-35B-A3B-PLE | [Qwen BF16](https://huggingface.co/Qwen/Qwen4-35B-A3B) | `c93e56b88723044caa5fb44d752795e41f7a0cc8` |
| Qwen4-35B-A3B-FP8-Draft | [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8` |

```powershell
$ErrorActionPreference = 'Stop'
$b = 'build-win-arm64-fp8'
$py = "$env:LOCALAPPDATA/infernix-native-deps/convert311/Scripts/python.exe"
$env:PATH = "$env:LOCALAPPDATA\infernix-native-deps\installed\arm64-windows\bin;$env:CUDA_PATH\bin;$env:PATH"
$target = "$HOME/models/Qwen4-35B-A3B-FP8"
$draft = "$HOME/models/Qwen4-35B-A3B-FP8-Draft"
$bf16 = "$HOME/models/Qwen4-35B-A3B-PLE"
$out = "$HOME/models/Qwen4-35B-A3B-FP8-N1X"
& $py -m pytest -q tests/convert/test_flash_next_recipes.py tests/test_flash_next_ngram_p12.py tests/test_flash_next_ngram.py tests/test_flash_next_tools.py tests/test_qwen4_n1x.py
if ($LASTEXITCODE) { throw 'Fixture tests failed' }
./tools/get_qwen4_fp8.ps1 -Status
# On a fresh host or after a stopped transfer, resume the missing pinned files.
./tools/get_qwen4_fp8.ps1
$build = @{Target=$target; Out=$out; Draft=$draft; BF16=$bf16; Workers=2; Python=$py}
./tools/build_qwen4_fp8.ps1 @build -DryRun
./tools/build_qwen4_fp8.ps1 @build
Get-Content "$out/manifest.json"
```

`-Status` shows `RemainingBytes` and `DonePercent` for each source. Remaining bytes exclude completed files and the live lengths of matching Hugging Face partial files. `DonePercent` is `100 × (1 − RemainingBytes / ExpectedBytes)`, rounded to three decimals with 100 reserved for zero bytes remaining. File lengths can change in bursts. Only the converter checks the source hashes.

For FP8 alone use `./tools/get_qwen4_fp8.ps1 -Source target` and `./tools/build_qwen4_fp8.ps1 -Target $target -Out $out`. Choose a fresh output path for each build. Dry run reports missing files by size. A real conversion checks every source digest (Git blob ID for small files, SHA256 for LFS), checks the shard inventory, stages beside the destination and publishes by rename only after verification. Failed staging directories remain for diagnosis. Run once per destination. A missing or damaged input must be repaired before rebuilding.

The main files are `Qwen4-35B-A3B-FP8-N1X.infernix`, any numbered parts, its `.conversion.json`, `Qwen4-35B-A3B-FP8-N1X.ngram` and `verification.json`. The optional outputs are `raw-bf16.ngram`, `bf16-p12.ngram`, `dflash2.infernix` and `dflash2-verification.json`. The manifest records the object identities and hashes for this particular conversion. IDs can vary between builds. The launcher hashes all selected files on each invocation, including dry runs. This adds a full read before startup.

The target verifier checks the 10,240 expert records and their tile scales, BF16 target tensors, resources, activation policies and 160,003,584 FP8 table rows. It shares logical parameter naming and transformations with the converter. It reads source FP8 codes and F32 scales separately from the packing path. MTP Q4/Q8 and DFlash2 NVFP4/Q8 checks reconstruct source codes at the stored scales and report MSE. They do not prove optimal scale selection or speculative sampling correctness. The auxiliary proposal head and screens are counted separately and remain unqualified. The existing frontend normalizes the six think/tool marker flags to non-special in the tokenizer resource. Source files remain untouched. Raw token IDs, native chat formatting and special-token behavior still need a live FP8 cross-check.

```powershell
$model = "$out/Qwen4-35B-A3B-FP8-N1X.infernix"
$table = "$out/Qwen4-35B-A3B-FP8-N1X.ngram"
& $py -m tools.flash_next.verify_artifact --model $target --artifact $model --ngram $table --ngram-rows all --qwen4-fp8 --report "$b/recheck.json"
if ($LASTEXITCODE) { throw 'FP8 verification failed' }
& $py -m tools.flash_next.ngram_bf16 --model $bf16 --out "$out/raw-bf16.ngram" --verify --rows all
if ($LASTEXITCODE) { throw 'BF16 verification failed' }
& $py -m tools.flash_next.ngram_p12 --source "$out/raw-bf16.ngram" --source-width 128 --out "$out/bf16-p12.ngram" --verify --rows all
if ($LASTEXITCODE) { throw 'P12 verification failed' }
```

## Run and roll back

```powershell
./tools/run_qwen4_35b.ps1 -Variant FP8 -ModelDirectory $out -DryRun
./tools/run_qwen4_35b.ps1 -Variant FP8 -ModelDirectory $out -Backend plain
```

The FP8 defaults select loopback port 18012, model ID `qwen4-35b-fp8`, high reasoning, vision, 32,768 context and pool, one lane, GPU experts, no persistent expert state or draft pruning, and no drafting. The fork's `bf16` KV mode stores BF16 keys and FP16 values. `-Lossless` uses BF16 values too and requires plain decoding. Test `-Reproducible` separately. Neither flag can recover BF16 experts from FP8.

Select one of `-Table FP8`, `-Table BF16` or `-Table P12` and optionally `-Residency ram`. Alternate IDs end in `-BF16` or `-P12`. Test `-Backend mtp` or `-Backend dflash2` only after qualifying plain. Use `-Executable`, `-ModelDirectory`, `-Port`, `-ModelId`, `-Context`, `-Pool`, `-Lanes` for explicit overrides. A DFlash2 `-DraftPath` must match the manifest. The launcher never downloads a model or falls back to FastQ.

For manual smoke testing, use a second PowerShell 7 window at the repository root. Stop the foreground test with Ctrl+C in its own window. Roll back by running the original command `./tools/run_qwen4_35b.ps1` with no flags. Leave an already running owner service alone.

```powershell
$smoke = New-Item -ItemType Directory build-win-arm64-fp8/manual-smoke
./bench/n1x/Test-Qwen4Chat.ps1 -Root http://127.0.0.1:18012 -Model qwen4-35b-fp8 -OutDir $smoke.FullName
```

## Reproduce the comparison

Each harness invocation owns one child server on 18013, checks the API ID and expert format, saves startup and request evidence locally, and kills only its own process tree in cleanup. Use fresh output directories. Stop on a failed check. The short run alternates inventory and fixed counting after smoke. Cold first samples are included. The control retains FastQ's INT8 pool and lanes even in plain A16 mode.

```powershell
./bench/n1x/Invoke-Qwen4Check.ps1 -Variant FastQ -Measure -OutDir "$b/A"
./bench/n1x/Invoke-Qwen4Check.ps1 -Variant FastQ -Backend plain -Measure -OutDir "$b/A-plain"
./bench/n1x/Invoke-Qwen4Check.ps1 -Variant FP8 -Backend plain -Measure -OutDir "$b/B"
./bench/n1x/Invoke-Qwen4Check.ps1 -Variant FP8 -Table BF16 -Measure -OutDir "$b/C-raw"
./bench/n1x/Invoke-Qwen4Check.ps1 -Variant FP8 -Table P12 -Measure -OutDir "$b/C"
```

The real-model CTest registration skips without an artifact and tokens. Use the native forward test via these commands for the four frozen probes. The script computes per-prompt perplexity on next tokens and FP64 log-softmax over the entire vocabulary for KL(reference ∥ candidate), top-1 agreement, minimum margin and first differing top token. The last row contributes to distribution comparisons only. The reference directory must hold the same probes. Require zero differing FP32 words between raw and packed tables.

```powershell
$a = "$HOME/models/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix"
& $py -m tools.flash_next.qwen4_logits --artifact "$a/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix" --ngram "$a/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram" --out "$b/logits-A"
if ($LASTEXITCODE) { throw 'A failed' }
& $py -m tools.flash_next.qwen4_logits --artifact $model --ngram $table --out "$b/logits-B"
if ($LASTEXITCODE) { throw 'B failed' }
& $py -m tools.flash_next.qwen4_logits --artifact $model --ngram "$out/raw-bf16.ngram" --out "$b/logits-C-raw" --reference "$b/logits-B"
if ($LASTEXITCODE) { throw 'C failed' }
& $py -m tools.flash_next.qwen4_logits --artifact $model --ngram "$out/bf16-p12.ngram" --out "$b/logits-C" --reference "$b/logits-C-raw" --exact
if ($LASTEXITCODE) { throw 'P12 parity failed' }
```

Compare the dumps with an independent CPU forward from the pinned FP8 checkpoint. This uses the same frozen token IDs in every run. It measures distribution drift, not solution quality. There are 71 logit rows and 67 next-token labels across four fragments.

```powershell
$probes = Get-Content -Raw bench/n1x/qwen4-probes.json | ConvertFrom-Json
foreach ($case in $probes.cases) {
    & $py -m tools.flash_next.reference --model $target --tokens ($case.tokens -join ',') --reference-points --a16-experts --threads 3 --out "$b/ref-$($case.id).npz"
    if ($LASTEXITCODE) { throw "Reference failed for $($case.id)" }
}
foreach ($variant in 'A','B','C-raw','C') {
    & $py -m tools.flash_next.qwen4_logits --compare-to-oracle $b --out "$b/logits-$variant"
    if ($LASTEXITCODE) { throw "Comparison failed for $variant" }
}
```

### Historical coding retries

The [December 5 results](../bench/n1x/20261205-qwen4-loop-livecodebench.csv) record 41/60 stock and 35/60 step-40 loop passes. Step 40 recovered three failures and lost nine passes. The [smaller suite](../bench/n1x/20261205-qwen4-loop-quality.csv) also records a stock failure on HumanEval/163. Those measurements used a different build and deployment settings. The new comparison uses plain A16 on each arm, with the existing FastQ INT8 KV and the experimental FP8 BF16 KV configurations. It compares profiles. Weight precision is not the only difference.

The [collector](../bench/n1x/qwen4_retry.py) requests LeetCode 3720, 3795, 3737 and 3811 in that order. The first three were stock failures. The last is a regression control that passed stock but failed with step 40. There are 44, 44, 42 and 33 tests respectively. Use one sample per task with the original xhigh request, seed 42, temperature 1, top-p 0.95, top-k 20, and 28,672 completion tokens. Failures and the regression control were intentionally selected. Do not extrapolate these four outcomes to a full suite or use them for a default change.

Reuse the existing local `profiles/bench/qwen4-loop/lcb60` fixtures. To rebuild them in a fresh checkout, place the [pinned test6.jsonl](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test6.jsonl) there and run `python -m bench.n1x.qwen4_loop_livecodebench prepare` with Python 3.11 and EvalScope 1.10.0. Preparation verifies the dataset digest. Each replay verifies the prompt hashes and test counts against the tracked CSV. Keep all answer files local. Use fresh output directories.

```powershell
$loop = "$b/qwen4-loop-v22"
$base = "$a/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix"
hf download sliderforthewin/Looped-Qwen4-35B-A3B ckpt_best.safetensors ckpt_best.json --revision 1574631bdf25566d969a65292cc41234da4228c8 --local-dir $loop
& $py -m tools.convert --model $base --components loop --recipe loop_adapter --source "loop=$loop/ckpt_best.safetensors" --out "$loop/v22.infernix" --device cpu
if ($LASTEXITCODE) { throw 'v2.2 conversion failed' }
$retry = @{ Backend='plain'; CollectCodingAnswers=$true }
./bench/n1x/Invoke-Qwen4Check.ps1 @retry -Variant FastQ -OutDir "$b/retry-fastq"
./bench/n1x/Invoke-Qwen4Check.ps1 @retry -Variant FastQ -LoopAdapter "$loop/v22.infernix" -OutDir "$b/retry-loop"
./bench/n1x/Invoke-Qwen4Check.ps1 @retry -Variant FastQ -LoopAdapter "$loop/v22.infernix" -LoopCD -OutDir "$b/retry-cd"
./bench/n1x/Invoke-Qwen4Check.ps1 @retry -Variant FP8 -OutDir "$b/retry-fp8"
```

The collector saves JSON only. Run the separate [grader](../bench/n1x/qwen4_grade_retry.py) inside an isolated sandbox with no network, credentials or access to valuable files. It executes generated Python using the historical EvalScope extractor and six-second per-case judge. Use `python bench/n1x/qwen4_grade_retry.py --out build-win-arm64-fp8/retry-fastq` for each results directory. This test uses no multilingual LoRA. The separate `Test-Qwen4LoopLora.ps1` checks help for LoRA options that the parser accepts but the current help omits.

### Checking a shared failure

FastQ plain and three-pass v2.2 both missed LeetCode 3795 at seed 42. Each eligible query subtracts exactly its specified amount once from a selected index. Having sufficient total capacity does not establish that a subset reaches the target. For example, two decrements of two cannot remove three. The focused rerun uses seeds 42, 29 and 47 and the same 44 tests. Count every seed once, including truncations. Keep the original single sample separate.

The [Rapid-MLX NVIDIA implementation](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B/blob/530c6552a55d083732ba68adbd2fd38b2708559a/vllm_looped_qwen4_exp/modeling_looped_qwen4_exp.py) maintains the state of all three core passes. At the layer 27 exit it selects the first, second or third stack independently for each token before layer 28. The native Op follows this schedule, including vLLM's default thresholds. It does not skip computation on the first two exits. The [published layers](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B/blob/530c6552a55d083732ba68adbd2fd38b2708559a/vllm_looped_qwen4_exp/layers.py) apply one plus the norm weights of the `cross_pass_mixers` export. Use the pinned `loop_sidecar.safetensors` and adjacent JSON. The pre-folded PyTorch export uses different names and gains. Native projections widen the ten BF16 matrices to FP32 exactly. The adapter selects Auto with three passes and cannot be combined with LoopCD. Use the isolated build only.

```powershell
$rapid = "$b/rapid-review"
hf download rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B loop_sidecar.safetensors loop_sidecar.json --revision 530c6552a55d083732ba68adbd2fd38b2708559a --local-dir $rapid
& $py -m tools.convert --model $base --components loop --recipe loop_adapter --source "loop=$rapid/loop_sidecar.safetensors" --out "$rapid/rapid-auto.infernix" --device cpu
if ($LASTEXITCODE) { throw 'Rapid-MLX conversion failed' }
ctest --test-dir $b -R '^infernix_loop_stack_test$' --no-tests=error --output-on-failure
$check = @{Backend='plain'; CollectMiss=$true; CollectSanity=$true}
./bench/n1x/Invoke-Qwen4Check.ps1 @check -Variant FastQ -Quality pilot -OutDir "$b/check-stock"
./bench/n1x/Invoke-Qwen4Check.ps1 @check -Variant FastQ -LoopAdapter "$loop/v22.infernix" -OutDir "$b/check-v22"
./bench/n1x/Invoke-Qwen4Check.ps1 @check -Variant FastQ -LoopAdapter "$rapid/rapid-auto.infernix" -OutDir "$b/check-rapid"
./bench/n1x/Invoke-Qwen4Check.ps1 @check -Variant FP8 -Quality pilot -CollectCodingAnswers -OutDir "$b/check-fp8"
```

Pass `--suite miss` to the offline grader for these directories. For the additional [sanity set](../bench/n1x/qwen4_sanity.json), use `-CollectSanity` and grade with `--suite sanity`. It needs the local December fixtures `fix.json` and `lcb.json` under `$env:LOCALAPPDATA/infernix-bench/titus-v22`. The manifest pins the prompt and test hashes, without publishing hidden tests. HumanEvalFix Python/24, /116 and /140 were stock failures and v2.2 successes in the [publisher's per-task logs](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/tree/1574631bdf25566d969a65292cc41234da4228c8/eval_v22). The local historical results suggested Python/125, LeetCode 3714 and AtCoder abc396_c. These six checks use one seed per task and 8,192 completion tokens. They cannot reproduce the publisher's suite average.

### Synthetic pilot and held-out tasks

The [task manifest](../bench/n1x/qwen4_tasks.json) defines 10 pilot and 50 held-out tasks. It covers code tracing, two-turn tools, exact retrieval, reasoning and language. The pilot includes 3 seeds per task. A separate post-hoc reasoning diagnostic accepts one Markdown bold wrapper around the exact value. It is unavailable for the first production FastQ capture, which omitted answer text. The primary score keeps the original rule. The grader checks the stripped final answer exactly, validates tool arguments and counts truncations as failures. It does not run generated code. Compare the same split and keep all three seeds together when resampling tasks. The pilot compares production FastQ and plain FP8 with the same client sampling parameters. Use `-Backend plain` for FastQ in a separate plain comparison.

```powershell
./bench/n1x/Invoke-Qwen4Check.ps1 -Variant FastQ -Quality pilot -OutDir "$b/fastq-pilot"
./bench/n1x/Invoke-Qwen4Check.ps1 -Variant FP8 -Backend plain -Quality pilot -OutDir "$b/fp8-pilot"
& $py bench/n1x/qwen4_paired.py "$b/fastq-pilot/quality.jsonl" "$b/fp8-pilot/quality.jsonl"
```

### Evidence and remaining gates

| Run | N1X result |
|---|---|
| A FastQ production settings | 6/6 fixed and 6/6 inventory. Fixed median 0.245 s, 701.04 server tokens/s (370.58–816.47). Inventory median 1.487 s, p95 3.918 s. |
| A FastQ plain A16 | 6/6 fixed and 6/6 inventory. Fixed median 1.630 s, 81.16 server tokens/s (79.24–82.04). Inventory median 1.972 s, p95 4.392 s. |
| B official FP8 | 10,240 experts, 1,424 tensors and 160,003,584 rows checked with zero mismatches. Native load used 34.35 GiB device and 0.95 GiB pinned. |
| C raw BF16 and P12 | All 160,003,584 raw and P12 rows matched. P12 logit parity pending. |
| D optimized FP8 | Companion conversion checked. Speculation, placement comparisons and speed trials pending. |
| E full BF16 | No independent reference available. |

A used the isolated native build with downloads active, a balanced power plan and one client. The first production measurement preceded the metadata and GDN preparation changes. The second used the updated build. Production used DFlash2, A4, xhigh and n-gram reuse. Plain used A16 and high. The fixed output was identical on all trials and every proposed token was accepted on the production counting prompt. This workload cannot establish general decode speed. Inventory included prefix hits. The observed peak temperatures were 66.33 and 70.71 °C respectively. Minimum free memory sampled by nvidia-smi was 115 and 124 MiB in its 6 GiB segment. UMA headroom, process peaks and throttling need independent measurement.

Both streaming modes and synthetic tool follow-up worked. The template rejected reasoning effort `none`, so smoke uses `high`. PNG returned `invalid_media` on this build. A JPEG request after disconnecting an active stream passed. This checks service recovery without measuring server-side cancellation latency. FastQ's 67 next-token positions were finite, with perplexities 965.39 (Unicode), 3.20 (Rust), 1974.61 (tool delimiters) and 9.20 (reasoning). These short fragments are diagnostics only.

The four CPU FP8 reference probes compare model distributions at 71 positions. FastQ matched the reference top choice at 65/71 positions and native FP8 at 67/71. Position-weighted mean KL in nats fell from 0.13258 to 0.03571. The largest FP8 divergence was 0.7168 on Unicode. These inputs are fragments, including role and JSON delimiters. For an observed-token label, drop the final row from each fragment. FastQ got 29/67 and FP8 30/67, differing only at the JSON separator following `name`. Both scored 15/20 on code and 10/17 on reasoning. This does not measure end-to-end reasoning success.

| Plain A16 profile | 3720 | 3795 | 3737 | 3811 control | Total |
|---|---|---|---|---|---|
| FastQ | Pass | Fail | Pass | Pass | 3/4 |
| FastQ v2.2 | Pass | Fail | Pass | Pass | 3/4 |
| FastQ v2.2 + LoopCD | Pass | Fail | Pass | Fail | 2/4 |
| Official FP8 | Pass | Fail | Pass | Pass | 3/4 |

### Matched pilot

The plain profiles tied at 20/30 strict passes on 10 tasks with three seeds each (11, 29, 47). Both solved the two reasoning tasks on every seed but wrapped the answers in Markdown bold. That gives 0/6 strict and 6/6 on the secondary content check for both. Both passed every tool, retrieval and language trial. Both missed all three PowerShell trials, with one truncation on FastQ and three on FP8. On C# FastQ alone passed seed 11 and FP8 alone passed seed 47. The original production FastQ profile scored 21/30 with three truncations. Its reasoning answer text was unavailable for rescoring.

All ten paired task averages matched between plain profiles, so resampling those tasks always gives a zero difference. This cannot rule out a difference on new tasks. Repeating seeds measures variation within a task. The 50 held-out tasks remain unused.

### Focused coding checks

LeetCode 3795 requires exact sums. For example, a single decrement of 2 cannot zero a value of 1. All three FP8 answers and two Rapid-MLX answers checked only the total available decrement. Rapid-MLX at seed 29 tracked reachable sums with a bitset and passed all 44 tests. The FP8 seed 42 answer is shared with the four-task replay above. Count it once.

The Windows sandbox used the cached EvalScope 1.10.0 extractor and test utility, with only logging and timestamp imports supplied separately. Its self-check passed valid, wrong and timeout cases. Regrading the four archived stock answers reproduced the three failures and one pass. The machine is shared. Only correctness is compared. Safety timeouts are inconclusive. To disable an already queued speed run, create an empty file named `<OutDir>.no-timing` next to its output directory. The earlier FastQ measurements are historical only.

Before promotion, complete the paired held-out task study and sampled speculation tests, long-context and cache-resume checks, concurrent serving and memory telemetry. No 218K+ positional qualification, BF16P KV, DSpine2, A8, paired FP8 prompt kernels or tuned FP8 decode is claimed. No default change is justified.
