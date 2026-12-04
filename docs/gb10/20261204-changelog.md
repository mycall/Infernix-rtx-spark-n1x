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
