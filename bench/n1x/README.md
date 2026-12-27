# N1X branches and measurements

Use `n1x-native`, the default branch, for the [Windows ARM64 build](../../README.md#native-windows-arm64-build-on-n1x)
and [native serving](../../docs/serving.md#native-windows-arm64-serving-on-n1x).
`main` mirrors the GB10 upstream. The paused `n1x-wslc` branch preserves the
[WSLC setup](#hc4-w4dense-with-dflash2-on-n1x-under-wslc) and its history.

- [Windows loopback serving, idle CPU and GPU measurements, and chat latency](20261227-idle.md)

## Refreshing from upstream

```powershell
git clone --branch n1x-native https://github.com/mycall/Infernix-rtx-spark-n1x.git
cd Infernix-rtx-spark-n1x
git remote add upstream https://github.com/eugene-kamenev/Infernix-dgx-spark-gb10.git
```

For each refresh, start with a clean working tree in PowerShell 7. Fast-forward
the local mirror and merge the same upstream revision into the native branch.

```powershell
git fetch upstream main &&
git switch main &&
git merge --ff-only upstream/main &&
git switch n1x-native &&
git merge upstream/main
```

Resolve conflicts and finish the merge before checking ancestry with
`git merge-base --is-ancestor upstream/main n1x-native`. Exit code zero confirms
the sync. Verify the native build and affected tests before publishing.
Leave `n1x-wslc` out of routine syncs.

## Preserved experiments

The original N1X branch started at `f65e1a77`. The November 22–23 measurements
used `ad1f9f94` on an RTX Spark N1X.

- [Uncached 25K to 200K prefill with 4,096- and 8,192-token chunks](20261124-long-prefill.md)

- [Explore worker effort, tool-prefix caching and mixed-load prefill sizes](20261123-worker-tuning.md)

- [Two-worker admission, context retention and preemption on N1X](20261123-admission-experiments.md)

- [Same-image 8 versus 96 GiB partition comparison](20261123-partition-comparison.md)

- [Native 262K context at 8 GiB versus qwen38fn-best history](20261123-native-context.md)

- [Inventory task history versus qwen38fn-best](20261122-n1x-best-results.csv)
- [Concurrency and prefix-cache results](20261123-n1x-drafter-grid-summary.csv)
- [Live drafter switch and lane-cap trials](20261123-n1x-mixed-live-measurements.csv)
- [DFlash2 K3 versus K5](20261123-n1x-dflash-k3-k5-results.csv)

The single-session historical inventory follow-ups took 5.17 and 5.30 s on the selected Infernix recipe, versus 5.19 and 6.73 s on qwen38fn-best. The engines used different quantization, cache settings and completion lengths. These results describe that task on the earlier revision.

Extract `tar -xzf bench/n1x/benchmark-history.tar.gz` at the repository root to restore the original ignored `profiles/bench` runs, including commands, prompts, HTTP responses, traces and intermediate failures. Historical scripts retain their original machine paths. The complete isolated experiment is preserved in `dual-trial-ad1f9f94.patch` against its original revision, including the alternate cache boundary. Dual residency remains an experiment. The serving launcher runs DFlash2 alone.

The original WSLC build recipe, GPU-memory probe source and output, build and launch logs, and first completion are in `wslc-bringup.tar.gz`.

[Qwen profile comparison and native DS4 retest](20261129-qwen-profile-comparison.md)

[N1X branch performance review and four-client comparison design](20261129-performance-review.md)

## Current-model speed matrix

Disposable HC4 and FastQ speed tests use a 1,048,576-token INT8 KV pool.
Run `.\bench\n1x\Test-Speed.ps1 -ContextTokens 250000 -Concurrency 4` from the
repo root to exercise four near-full histories. For two clients, use `-ContextTokens 250000 -Concurrency 2`.
The per-client limit is 262,144 tokens. The benchmark runs its short controls first.

For the CUDA 13.5 four-client comparison, start with a fresh server and run
`.\bench\n1x\Test-Speed.ps1 -CachePairs -ContextTokens 250000 -Concurrency 4 -Repeats 2`.
Each repeat measures four new histories and then replays those same histories.
The early archive identifier varies by pair and client and is deterministic across
engines. Starting another invocation against the same resident server can reuse it.
Use the recorded initial cache hits to interpret each phase. Each phase gets its own
summary row. Paired group wall time ends when the last client finishes. Earlier
measurements also included the time to finish any in-flight observer request.
The scores also record continuation TTFT and per-group Infernix prefill,
decode, speculative and batch counters. Missing snapshots or a changed server start
time leave the counter record empty. Local runs write one-second adapter samples to
`gpu.csv` and the minimum sampled free memory to `gpu-summary.json`.
Paired runs check the published port and CUDA version declared by the local WSLC
image. A source build uses the CUDA 13.5.0 development and runtime images.
The prior n1x-ai image declares CUDA 13.0.2 and is excluded from this comparison.

To run FastQ-RHT16 after downloading its complete split artifact and n-gram,
use the main `n1x` checkout. It includes the FastQ kernels and the later
long-context EOS fix. Download the main `.infernix` and its adjacent
`.infernix.part-0001` and `.infernix.part-0002` files into one directory.
The HC4 n-gram on the comparison machine has the same SHA-256 as the published
FastQ n-gram, `7545c15eb5db85e8ec8cec79777fdf68083b5321ce2046dd4e149fd75c81b366`.
Pass that existing table to the runner to save a 27.13 GiB download.

```powershell
$stem = 'Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix'
$fastqArtifact = "$env:USERPROFILE/models/$stem-FastQ-RHT16/$stem-FastQ-RHT16.infernix"
$fastqNgram = "$env:USERPROFILE/models/$stem-HC4-W4Dense/$stem.ngram"
.\bench\n1x\Test-Speed.ps1 -Profile infernix-fastq -FastQModelPath $fastqArtifact -FastQNgramPath $fastqNgram -ContextTokens 250000 -Concurrency 2
```

The text benchmark uses embedded MTP with automatic draft depth, expert A4
activations, the draft head, a 1,048,576-token INT8 KV pool and 12,288-token
prefill chunks. It uses 4 GiB each for the n-gram and host context caches.
It uses the upstream draft expert pruning threshold of 0.10. Pass
`-ExactDraftExperts` for the 0.0 control on a fresh disposable FastQ server.
For a four-client comparison with the new HC4 default, pass
`-ContextTokens 250000 -Concurrency 4 -KvCapacity 1048576` to FastQ and
record peak dedicated memory. FastQ's headroom at this size still needs measurement.
The disposable session follows the same cleanup path as HC4.

Use PowerShell 7.2+, the .NET 11 SDK and runtime, and a sibling `n1x-ai` checkout containing commit `38cd442` (override with `-N1xAi`). Run one profile at a time. A local mutex serializes benchmark runs, and local measurements check for listeners on the other standard comparison ports (8000, 8001, 8081). Use the same N1X partition, power settings and background load for both profiles, with a freshly started server for each run. The [N1X launch recipe](#hc4-w4dense-with-dflash2-on-n1x-under-wslc) builds and stages the Infernix service. The stock comparison profile uses the 96 GiB partition. Start the comparison profile before its run.

```powershell
.\bench\n1x\Test-Speed.ps1 -Profile infernix-hc4 -ContainerName infernix-n1x-hc4-256k -OutDir "$env:LOCALAPPDATA/infernix-bench/current-hc4"
.\bench\n1x\Test-Speed.ps1 -Profile qwen38fn-best -ContainerName n1x-qwen38fn-best -OutDir "$env:LOCALAPPDATA/infernix-bench/current-best"
```

With the default HC4 endpoint on port 8001, a refused connection starts a disposable WSLC session. The runner builds the current checkout, stages the local n-gram, starts the daily launcher, and waits for the model. After measurement or a handled failure it releases the session and deletes its private storage and swap VHDX. Build and server logs stay with the results. If the host loses power or the runner is force-killed, `session.json` identifies the private session and temporary storage directory for recovery. The next disposable run builds again. To repeat with an exact saved image, pass `-ImageArchive <tar>` containing the `infernix:n1x` tag. The session loads that image and records its ID with the command line. The supplied archive belongs to the caller. A reachable server is reused. For an existing server, supply the actual container name for image and command provenance. Use `-Root` for a different endpoint or `-PrepareOnly` for an offline workload extraction and client build. Every invocation needs a new output folder. The script leaves both checkouts and the serving configuration untouched.

For the native Windows DS4 comparison, start the sibling checkout with `..\ds4-dfm-rs\ds4-n1x.ps1 start -Profile qwen38fn-best` from the engine root. Run `.\bench\n1x\Test-Speed.ps1 -Profile ds4-native`, then stop that server with `..\ds4-dfm-rs\ds4-n1x.ps1 stop -Profile qwen38fn-best`. This profile uses port 8081 and runs the same short inventory, fixed-output and long-context workloads. Use `-ShortOnly` on any profile for the inventory and counting retest. The model ID is shared with vLLM. The score files identify the selected backend, and local native runs capture the listener executable and command line. The native Windows host exposes generation and health endpoints. Its client calibrates the periodic archive text with small one-token chat requests, then checks the actual initial prompt usage against the target (within eight tokens) on every measured history. Calibration time is outside group timing; short shared prefixes may be cached. Native runs omit the vLLM cache salt. Missing native scheduler metrics are recorded separately from task scores.

The long-context client targets `net11.0` for all three profiles. The short inventory and counting workloads run in PowerShell. The defaults run six short inventory workflows and six exact 128-token counting controls, then 32K and 250K initial prompts at one and two clients. Each long group runs two three-turn histories. Each cell repeats twice. Compare correct/planned first, then median complete workflow seconds and follow-up seconds in `summary.csv`. Compare identical-output end-to-end rates across servers in `scores.jsonl`. The server decode column requires server timings. Scores and raw responses include token counts, cache reuse, long first-token times and failed groups. Missing group scores appear under `unscored_tasks`. A partial or failed run exits nonzero after writing its results.

Compare the first short request separately from subsequent requests. The pinned long client salts vLLM histories and the archived Infernix adaptation omits that field. Check observed cached tokens before comparing cold prompt latency. Wall time for a group that dropped a history cannot establish a speed advantage. Model loading, disk I/O during startup, and quality outside these tasks require separate evidence.

On November 29 the two HC4/DFlash2 host directories contained 97.18 GiB in file lengths, including the 27.13 GiB source n-gram. A staged WSLC n-gram can consume additional storage. The N1X host had no such named volume at inspection. For the retention decision, compare the current profile's fully correct workflow time on the context sizes and concurrency you use against that footprint. The [later same-partition comparison](20261123-partition-comparison.md#two-profiles-at-96-gib) and [long admission experiments](20261123-admission-experiments.md#full-histories) provide the historical controls.

## HC4-W4Dense with DFlash2 on N1X under WSLC

The [PowerShell launcher](../../tools/run_wslc_hc4_dflash2.ps1) uses a local ARM64 CUDA 13.5
image containing `infernix-serve` and a WSLC volume containing
`Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram`. It looks for the HC4-W4Dense model and
the Infernix DFlash2 companion in their respective directories under `$env:USERPROFILE\models`.
Use `-ModelsDirectory` or `-Image` to override those defaults.

```powershell
wslc build -f Dockerfile.n1x -t infernix:n1x .
.\tools\prepare_wslc_hc4_ngram.ps1
.\tools\run_wslc_hc4_dflash2.ps1
Invoke-RestMethod http://127.0.0.1:8001/health
```

This profile serves the native 262,144-token context with three DFlash2 drafts per round. Prompt, reasoning and final output share that window. A client that omits its output limit can generate until the remaining context is exhausted or the model stops. The launcher reserves 4 GiB of guest RAM and defaults to four concurrent requests sharing the 1,048,576-token INT8 KV pool, sized for four full context windows on the 96 GiB partition. Use `-KvCapacity` to size the shared pool, `-MaxContext` to size each window, or `-DefaultMaxTokens` to set a smaller default completion budget.

The N1X launcher defaults to 4,096-token prefill chunks. Use `-PrefillChunk 8192` to reproduce the [long-prompt comparison](20261124-long-prefill.md).

The N1X launcher enables `--fast-path preemption` so workers can grow their KV allocations as they generate.
It uses 4 GiB of pinned host memory for prefix reuse and allows up to 300 seconds for preparation and admission.
The longer deadline lets a worker wait through a cold prefill. To recreate an existing n1x-ai service with its configured profile, run
`.\n1x.ps1 recreate -Profile infernix-hc4` and then `.\n1x.ps1 wait -Profile infernix-hc4`.
See the [worker admission measurements](20261123-admission-experiments.md)
and [host prefix-cache comparison](20261123-partition-comparison.md).

The daily profile uses eager CUDA launches. After the November 24 upstream sync, captured
graphs passed the previously failing seeded sampling check but missed one four-client
inventory reply. Eager execution passed every inventory turn. See the
[N1X comparison](../../docs/gb10/20261124-changelog.md#cuda-graph-replay).
The endpoint becomes available after the model loads and warmup completes.

## Qwen4 loop and LoRA matrix on native Windows

Use the rebuilt native server with both loop and LoRA support and the Python environment for the [LiveCodeBench study](qwen4_loop_livecodebench.py). Point `-CodingFixtures` at its prepared folder containing `plan.json` and the frozen `task-*.json` files. Point `-LoraDirectory` at the PEFT directory with `adapter_config.json` and `adapter_model.safetensors`.

```powershell
.\bench\n1x\Test-Qwen4LoopLora.ps1 -CodingFixtures <prepared-study> -LoraDirectory <peft-folder> -Python <python-exe>
```

The runner launches stock, three-pass loop, LoRA at scale 0.8, and loop plus LoRA one at a time. Each arm warms up before scoring the same four Han-gate prompts and two LiveCodeBench tasks. The default task indices are 21 (stock pass, loop fail in the earlier study) and 28 (loop pass, stock fail). The four Han IDs are initial screening fixtures. Use `-HanIds` for known leakage cases, `-PlanOnly` to verify and save the fixtures without inference, and `-Repeats 2` to repeat with the profile order reversed.

The output contains a frozen request plan, launch arguments, raw replies, server logs, per-request metrics, and `summary.csv` with the coding verdicts. The existing LiveCodeBench judge executes generated Python. Use its assessment environment for the run.
