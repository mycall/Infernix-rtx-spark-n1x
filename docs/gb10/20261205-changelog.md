# Trained Qwen4-35B-A3B recurrent adapter on N1X

Implementation commit `d105b2cff687a0c87756a7552aab768226784027` on `feat/n1x-qwen4-loop` changes 62 files with 2,232 insertions and 266 deletions from native fork base `6cd1c99e1cf831aa4169b7b962da82fba8942218`. From fork `origin/main` at `e643708142bbde0aeefc40db12c93b7391413b7f` the cumulative implementation range changes 163 files with 6,398 insertions and 658 deletions, including earlier N1X work. The companion results commit adds the handoff, this report, five CSVs and the evaluation runner. The [implementation plan](../Infernix-N1X-Qwen4-Loop-Handoff.md) identifies the upstream references, fixed inputs, gates and test order.

| Subsystem | Changes |
|---|---|
| Conversion | A. The step-40 recipe reads the pinned checkpoint, validates 684 projection tensors and writes the 46 active FP32 tensors as an independent v3 companion. M. The converter CLI selects it with `--components loop --recipe loop_adapter`. |
| Engine, model and runtime | M. Public options select the adapter and pass count. The Qwen4 loader binds its immutable weights, the Program budgets its workspace and visit-specific histories, and prefix persistence includes the companion identity and pass count. A. The visit schedule and trained entry/mixer composition share the same physical model weights. |
| Native Ops | A. The entry and four mixer operations consume BF16 streams at the FastQ boundary and perform adapter math with FP32 weights. M. Recurrent replay sizes its launch from the number of stored histories for the configured head geometry. |
| Native tools | M. CLI, server and the PowerShell launcher forward the adapter and pass count. Plain, MTP and DFlash2 all retain the target's PLE volume. |
| Tests | A. Converter checks, independent numerical fixtures for the native Ops and schedule, and direct comparison of packed DFlash2 features. M. Public-engine tests cover speculative verification, lane isolation, cached and cold requests, and recovery. |

The integrated `cuda-kernel-toolkit/` is excluded from the subsystem inventory. For future GB10 syncs, preserve 48-SM launch and sliced-K choices, FP32 tensor-core accumulation, packed integer emulation and FMA ordering where the Op oracle depends on it. Adapt incoming mathematical and loader fixes to native parameter binding. Retain device-resident MoE on the unified-memory target and its optional SSD/host path. Preserve Grace CPU worker sizing on GB10 and the native Windows launch profile on N1X. Decode is bandwidth-sensitive on unified LPDDR5X. Compare speculation under the actual machine power setting.

## Upstream review

The configured GB10 upstream advanced five commits from the fork point `e6437081` to `e6d92df8`. The RTX 5090 port changes automatic expert placement on discrete GPUs, and the subsequent two commits restore x86 CPU expert routes and complete W4A8 ISA dispatch. The N1X A/B explicitly sets device-resident experts on both arms. One commit contains shared tool-decoder errors per request and handles quoted closing tags. The remaining commit corrects the lazy tool-grammar tests, a BF16 packed-attention test threshold and a PLE test synchronization race. These five commits add no trained recurrent-depth implementation. The tested branch already contains the Qwen4 chat-template and DFlash2 changes and the earlier generated-text loop fixes. [Five incoming commits](https://github.com/eugene-kamenev/Infernix-dgx-spark-gb10/compare/e643708142bbde0aeefc40db12c93b7391413b7f...e6d92df80cdb3fac9c4ab8a9e21b98e1fe79245a)

The loop reference repository, iamwavecut/ninfer-all, still points to the pinned A3B specification and FP64 reference at `009f86c4`. The review found no new reference math to port. The benchmark branch stayed at its native base plus the local implementation. [Pinned NInfer source](https://github.com/iamwavecut/ninfer-all/tree/009f86c484dd9d476e5b521b500a85e8d0a31fb8)

The original Wallawalla47/Infernix main reached `15e2e171`. Its dense Qwen3.8-27B loop implementation exposed two relevant failures. Verification above 64 columns could change reduction order. Grouped prefill could skip the loop entry and mixers. The A3B stack Op here processes at most 64 columns at a time and compares a 65-column case to solo execution. Both ordinary and layer-major A3B prefill use the model's visit schedule. Wallawalla47's separate 35B work changes hyper-connection prefill and makes its A4 option select prompt-only W4A4 experts with A16 decode and verification. A future N1X port would need fresh stock and trained baselines under those semantics. [Dense loop PR](https://github.com/Wallawalla47/Infernix/pull/96) · [Width and grouped-prefill fixes](https://github.com/Wallawalla47/Infernix/commit/60b300cd74b26f2bdaffa495273ab75a90d55edb) · [35B prompt route](https://github.com/Wallawalla47/Infernix/commit/77f8e925e5) · [Hyper-connection changes](https://github.com/Wallawalla47/Infernix/commit/4447dd0dd6fdbc9bc7626ee507016bd5455d5575)

The original Neroued/ninfer project published a Qwen4-35B DFlash2 performance report and model-card evaluation and fixed a mid-replay frontier in its Qwen3.5 session. These are additional reference points for speculative recovery. The trained A3B reference for this port remains iamwavecut/ninfer-all. [DFlash2 report revision](https://github.com/Neroued/ninfer/commit/22fefbb3784a7416c15b3995a0c1365311b95777) · [Replay correction](https://github.com/Neroued/ninfer/commit/716484630e701f6bdfa6e564da0bfa27bb52e655)

## Reproduce the N1X configuration

Native Windows ARM64, RTX Spark N1X, CUDA 13.5, driver 621.47, 98,304 MiB dedicated GPU partition and 30.5 GiB visible to Windows. Both series used ECO Mode and the Balanced Windows base scheme. The owner turned off Energy Saver after the first timing series. Each timing pair used a single setting.

```powershell
$targetDir = "$HOME/models/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix"
$target = "$targetDir/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix"
$loopDir = "$HOME/models/Looped-Qwen4-35B-A3B"
$adapter = "$loopDir/Qwen4-35B-A3B-step40-loop.infernix"
python -m tools.convert --model $target --components loop --recipe loop_adapter --source "loop=$loopDir/ckpt_best.safetensors" --out $adapter --name Qwen4-35B-A3B-step40-loop --device cpu
.\tools\run_qwen4_35b.ps1 -LoopAdapter $adapter
```

Use a Python 3.11 interpreter with the converter dependencies. For a stock arm, omit `-LoopAdapter`. For the stock forward path with the sidecar attached, add `-LoopPasses 1`. The [serving guide](../serving.md) covers the launcher. Qualification used the following model files.

| Artifact | SHA-256 or source identity |
|---|---|
| FastQ-RHT16 target | `11e5b915d432205b1a76aac680c97e7da5ddd4d6abbdef428eea839381493cd2` |
| Causal DFlash2 companion | `01870ba6643d6c598c0bb59166dd32f068f335130176d2ae4e1776e7e7d2f4b1` |
| PLE volume, source ETag | `ded0b4e794a18c9898ad0d84d99000a34668087658c66c6e7fef42ca856365e9` |
| Step-40 source | `ba5ee7d8219bcbca4ae50aa15405a8ff9cdf52abfd52511e089ec7565721e20f` |
| Converted loop companion, 51,261,440 bytes | `8c52816fe557a0b28c40f77fb288acc00eee6029bf5d19134fde17a60bbaba51` |

## Exact-route checks

The first build exposed an existing FastQ width-dependent calculation at the first physical block and rejected the new 54-history speculative commit. After repairing projection and recurrent routes, all block taps and logits from the stock W4A16 decode test matched the solo row bit-for-bit at batch widths 1–8. The replay fold passed its two- and three-pass independent reference cases on the GPU.

The corrected reproducible route can produce different tokens than an older build. Dense projections, hyper-connections, Gated DeltaNet and shared experts now use the solo row's reduction order for batched A3B decode and verification. Some projections require one column per call. The serving timings below use the launcher's A4 route. The exact-route tests measure token identity.

With INT8 KV, A16 expert inputs, n-gram proposals disabled and the PLE volume present, trained plain, MTP and DFlash2 generated the same 64 token IDs for a short greedy prompt and a long seeded sampled prompt. Concurrent execution and restoration of a shared 1,400-token prefix reproduced the isolated plain answers. Both drafters exercised a rejection following an accepted draft.

| Reproducible three-pass test | Greedy accepted / proposed | Sampled accepted / proposed |
|---|---:|---:|
| Bundled MTP | 43 / 74 | 27 / 139 |
| Causal DFlash2 | 50 / 86 | 26 / 241 |

Forced pressure in a two-lane engine exercised snapshot restoration and ledger replay. An early replay counted only its final 319 recomputed positions. Counting the actual state-frontier increments reported all 1,343 positions for plain and 1,341 for DFlash2. Both requests completed with the same 600 output tokens as their solo runs. Another run reached 2,944 prompt tokens and six generated tokens before pausing; the previous replay changed output token 23. Replaying the original wide prompt-call boundaries and using single-column arithmetic for the generated history recovered all 32 solo tokens.

The follow-up matched stock and trained invariant tests passed for all three backends. Forced preemption passed for plain, bundled MTP and DFlash2 with snapshot and ledger restoration, including 1,340 recomputed positions for MTP. The default scheduler paused after the 2,944-token prompt and six output tokens. A separate interleaved-scheduling run paused at prompt position 128 with zero output tokens. Both restored the 32-token solo continuation. An offloaded SSD-expert run reproduced the walked request while the concurrent decoding lane diverged from its solo run.

The SSD failure also occurred on an isolated request repeated on a warm engine. A stale host read ticket could still reference a ring slot after it had been reassigned. The fix retains the requested expert bytes for each reader and validates ticket identity on reuse. Both native host-tier byte tests passed, and both the repeated short request and the two concurrent requests matched their isolated continuations after the repair. The final stock and trained A16 plain/MTP/DFlash2 invariance tests also passed. All scored N1X requests kept their experts on the GPU, so they did not exercise the SSD ticket path.

The width-invariance repair also changed the initial A16 chunk-size result. Same-width stock, sidecar-one-pass and frozen older logits remained byte-identical at chunk 4. With the repaired decode kernels, all eight rows stayed finite and both arms matched top-1 on seven rows, but mean KL rose to 0.040102 stock and 0.049693 trained. The excess of 0.009591 nats exceeded the prespecified 0.0015-nat screen. The initial passing screen and the subsequent failure both apply to their respective builds.

The cause was a short prefill using different projection, hyper-connection and shared-expert arithmetic from incremental decode even when both used the same direct GDN recurrence. After matching the exact A16 route below the eight-token recurrence crossover, stock and trained logits were byte-identical to their respective scalar references at every width from two through seven. The separate chunk-4 and chunk-1 runs also matched in every vocabulary entry at all eight positions for each arm, with zero KL and zero maximum difference. Same-build stock and sidecar one-pass share SHA-256 `34c56ebf3c2513539c01005855d34e13b1da161f5071816445e31be77665e2d8`. Their chunk-4 values intentionally differ from the old stock executable. Mean NLL on the seven scored next tokens was 5.16387 stock and 5.14907 trained. All five DFlash2 features passed again at six prefill positions and one decode position. The A4 shipping profile bypasses this A16 correction. Short A16 prefill throughput was not measured.

The preliminary distribution screen used 256 four-token draws for plain and each MTP arm and 128 for each DFlash2 arm, with fast W4A4 enabled. None of the five drafting comparisons rejected equality, but both temperature controls failed to distinguish 0.8 from 1.0 at the prespecified threshold. The combined test reported 15 failures, including those controls, greedy mismatches on the fast route and proposal-head acceptance of 23.7% against a 25% fixture threshold. The exact A16 greedy and seeded checks above use a different contract. The small-sample A4 screen alone is insufficient to qualify the sampled distribution.

## Matched serving performance with Energy Saver on

All 92 requests completed. The cold 37-token coding prompt and its repeat each generated 64 tokens. The long repository fixture produced 7,691 actual input tokens and 16 output tokens. The concurrent group sent eight distinct requests before any completed, totaling 328 input and 512 output tokens. Each stock/candidate comparison matched the request body, actual input, output, computed prefill and prefix reuse. All runs computed the full prompts and recorded zero preemptions. The short repeat measures a warmed engine with zero reused tokens. The full launcher admitted these workloads at 262,144 maximum context, 524,288 requested KV capacity, concurrency eight and prefill chunk 16,384. The largest individual prompt exercised here was 7,691 tokens.

Each cell gives stock / trained end-to-end wall time in milliseconds, from first send through final response. Pair 1 ran stock first, pair 2 ran trained first. Both plain pairs included the sidecar-one-pass short control between the two measured arms. Each arm started a fresh server with the same A4 settings and the same request order. Full request counts, TTFT, prefill and decode rates, acceptance, clocks, memory and startup are in the [paired rows](../../bench/n1x/20261205-qwen4-loop-eco.csv).

| Workload | Plain pair 1 | Plain pair 2 | DFlash2 pair 1 | DFlash2 pair 2 |
|---|---:|---:|---:|---:|
| Short, first request | 898 / 1,327 | 833 / 1,331 | 439 / 675 | 441 / 688 |
| Short, repeat | 793 / 1,287 | 772 / 1,314 | 488 / 607 | 513 / 589 |
| Long prompt | 2,167 / 3,785 | 2,057 / 3,890 | 2,033 / 3,587 | 2,018 / 3,523 |
| Eight concurrent | 2,211 / 3,846 | 2,198 / 3,923 | 2,435 / 3,888 | 2,344 / 3,946 |

With DFlash2 the three-pass short repeat retained 86–92% of stock decode throughput (131.3 vs 153.1 and 134.9 vs 146.7 tokens/s). It accepted 48/62 draft tokens against stock's 44/75 in both pairs. The first short request retained 65% in both pairs. Long-prompt TTFT rose from 1.90–1.91 s to 3.35–3.41 s. Eight concurrent requests took 60–68% longer with the trained adapter. Plain three-pass wall time rose 48–89% across these matched workloads. The plain sidecar-one-pass control was 0–6% quicker than stock in four short comparisons. Two pairs characterize the spread observed here.

DFlash2 startup took 16.7–16.9 s stock and 22.5–22.7 s trained. Sampled whole-GPU peak usage rose from 34,414–34,458 MiB to 40,199–40,500 MiB. The server's peak Windows working set rose from 11.10 to 12.18 GiB. At 80% or greater reported GPU utilization, median SM clocks were 2,415/2,359 MHz for stock/trained in pair 1 and 2,450/2,382 MHz in pair 2. Every three-pass wall-time comparison was slower in both orders.

## Validation with Energy Saver off

Windows reported AC power and a zero system power-saver flag. The repeat completed all 92 requests, with the same prompt and output counts, eight-way overlap, zero prefix reuse and zero preemptions. Each cell gives stock / trained group wall time in milliseconds. [Full Energy Saver-off measurements](../../bench/n1x/20261205-qwen4-loop-eco-saver-off.csv)

| Workload | Plain pair 1 | Plain pair 2 | DFlash2 pair 1 | DFlash2 pair 2 |
|---|---:|---:|---:|---:|
| Short, first request | 805 / 1,360 | 790 / 1,455 | 410 / 814 | 439 / 700 |
| Short, repeat | 794 / 1,328 | 773 / 1,324 | 426 / 603 | 446 / 599 |
| Long prompt | 2,093 / 4,011 | 2,076 / 3,863 | 1,944 / 3,438 | 1,961 / 3,823 |
| Eight concurrent | 2,380 / 4,179 | 2,283 / 4,071 | 2,402 / 3,938 | 2,324 / 3,870 |

Three passes cost 67–92% more wall time with plain decoding. With DFlash2 the extra wall time was 59–99% on the first short request, 34–42% on its repeat, 77–95% on the long prompt and 64–67% on the eight-way group. Warm stock decode rose to 168–177 tokens/s. Trained decode reached 130–131 tokens/s with the same 48/62 draft acceptance as before. Relative to the Saver-on series, the stock repeat finished about 13% sooner in both orders. Trained repeat time changed by −0.6% and +1.7%. The plain one-pass sidecar control varied from 5.3% faster to 3.0% slower than stock.

DFlash2 loaded median SM clocks in stock / trained order were 2,333 / 2,418 MHz and 2,457 / 2,359 MHz. Peak sampled device usage was 34,036–34,118 MiB stock and 39,929–39,948 MiB trained. Peak process working sets were 11.10 and 12.18 GiB. Startup took 15.9–16.4 s and 21.8–22.4 s. Power mode stayed fixed within each pair. The server executable changed between the two series (`d67da952` with Saver on, `10ab0db8` with it off) to repair preemption recovery. Neither series preempted, but the comparison across settings cannot isolate the effect of the Windows toggle. Both settings and execution orders show the same wall-time penalty.

| DFlash2 short repeat, wall ms | Energy Saver on | Energy Saver off | Off relative to on |
|---|---:|---:|---:|
| Stock, pair 1 | 488 | 426 | 12.8% faster |
| Stock, pair 2 | 513 | 446 | 13.0% faster |
| Trained, pair 1 | 607 | 603 | 0.6% faster |
| Trained, pair 2 | 589 | 599 | 1.7% slower |

## Scored workloads with Energy Saver off

The quality run used the normal DFlash2 launcher, ECO Mode, fresh servers and one request at a time. Both arms used the same six HumanEval problems, one prediction per problem, seed 42, temperature 1, top-p 0.95, top-k 20, xhigh effort, 4,096 output tokens and a 300-second deadline. The two inventory replays allowed 1,024 tokens per turn and required the exact ready response, tool name, SKU and final inventory answer. The order was stock then trained for A and trained then stock for B. [Task-level scores, times and tokens](../../bench/n1x/20261205-qwen4-loop-quality.csv)

| Workload | Stock solved | Trained solved | Stock / trained request seconds | Stock / trained output tokens |
|---|---:|---:|---:|---:|
| HumanEval | 5/6 | 6/6 | 34.55 / 49.06 | 5,719 / 5,210 |
| Inventory | 2/2 | 2/2 | 10.02 / 18.54 | 549 / 714 |
| All eight | 7/8 | 8/8 | 44.57 / 67.60 | 6,268 / 5,924 |

All correct answers arrived within the deadline. No request reached its output cap. The trained adapter rescued HumanEval/163, for which the stock answer failed execution test 1. The task asks for even digits in a range. For `(10, 14)`, the stock code returns `[10, 12, 14]` and the trained code returns the required `[]`. This answer took 10.19 s and 1,610 output tokens stock versus 7.53 s and 783 tokens trained. It also finished HumanEval/78 faster. It took longer on the other six tasks, with the largest absolute increase on HumanEval/132 (15.50 to 25.23 s). There were no paired losses in this sample. Across all attempts, including the stock failure, request time per solved task was 6.37 s stock and 8.45 s trained. Including grading and replay harness time, the two batches took 176.56 s and 263.42 s, or 25.22 and 32.93 s per solved task. Server startup is reported separately in the timing study.

The trained B evaluation wrapper exited 5 after Windows denied replacement of its progress file. EvalScope had written all three predictions, all three execution reviews and its dataset report. Each review records the expected task ID and a passed execution result. The table uses those original grades. A previous grading sequence interrupted by the power change is excluded from the comparison. Its completed stock A arm passed all three coding tasks but omitted the required tool call in the first inventory session. The formal Saver-off stock replay passed that session. This single sample per task supports an opt-in choice for difficult coding where an extra solve is worth the time. The measured tool results favor stock on latency.

With one discordant problem, the two-sided exact McNemar p-value on HumanEval is 1.0. That run alone cannot establish a repeatable accuracy gain. The owner selected an independent, difficulty-stratified 60-problem competition-coding evaluation to test the claim. [Frozen LiveCodeBench protocol](../Infernix-N1X-Qwen4-Loop-Handoff.md#harder-coding-evaluation)

## Published LiveCodeBench reference

The step-40 author's H100/FP8 run with LoopCD off gained 11 solves, from 29/60 to 40/60, with 14 rescues and three regressions. Mean generated output fell from 13,378 to 12,670 tokens per attempt (−5.3%). Aggregate generation throughput also fell, from 2,495 to 1,121 tokens/s. The harness defines throughput as total generated tokens divided by the wall time of one batched generation call. Those rounded figures imply about 322 s stock and 678 s trained for the batch, or 2.11× as long. These are derived batch times. The scorecard gives no per-request latency for that suite. The often-cited 14.5% token reduction used LoopCD at 0.15, a different arm. [Published scorecard](https://github.com/jasontitus/loopedqwen/blob/2ac91104ec0111e3b2aa83e70d04c7cb790f2b05/docs/SCORECARD_QWEN4_35B.md) · [Upstream generation and metrics](https://github.com/jasontitus/loopedqwen/blob/2ac91104ec0111e3b2aa83e70d04c7cb790f2b05/scripts/vllm_eval_v4_six_arm.py#L758-L820)

Both studies used the v6 installment, xhigh effort, top-p 0.95, top-k 20, a 28,672-token cap and stop-only execution grading. Reconstructing the author's fixed-seed selector on the pinned v6 file yields 15 easy, 18 medium and 27 hard problems. Twenty of its 60 IDs overlap the N1X selection, which has 20 of each difficulty. The author's harness used temperature 0.6, seed 42 plus the problem index, its own execution grader and concurrent H100 generation. N1X used temperature 1, seed 42, the EvalScope grader and one active FastQ/DFlash2 request. Different samples, prompts, sampling and arithmetic limit attribution of any difference between the studies. [Qwen4 evaluation launcher](https://github.com/jasontitus/loopedqwen/blob/2ac91104ec0111e3b2aa83e70d04c7cb790f2b05/scripts/runpod_qwen4_35b_smart.py) · [Problem selection and sampler](https://github.com/jasontitus/loopedqwen/blob/2ac91104ec0111e3b2aa83e70d04c7cb790f2b05/scripts/vllm_eval_v4_six_arm.py#L403-L420)

The separate NInfer RTX 3090 test used a 37-token prompt, 256 greedy output tokens, four DFlash2 drafts and UD-IQ4_XS weights. Three passes retained 68–74% of stock decode throughput. Our 37-token short-repeat test generated 64 tokens with automatic DFlash2 drafting. It retained 73–78% with Energy Saver off and 86–92% with it on. On the first short request the corresponding ratios were 51–58% and 65%. Those are fixed-output decode rates. Solved problems per unit time also depends on output length and correctness. [NInfer 3090 measurements](https://github.com/iamwavecut/ninfer-all/blob/009f86c484dd9d476e5b521b500a85e8d0a31fb8/docs/looped-qwen.md#looped-qwen4-35b-a3b)

## N1X LiveCodeBench results

Both arms completed all 60 requests on the same Windows ARM64 executable (`10ab0db8`) in ECO Mode with Energy Saver off. One stock hard answer hit the 28,672-token cap. All 60 trained answers and the other 59 stock answers stopped normally. Times below are summed request wall times, including the failed or capped attempts. Startup, time between requests and offline grading are excluded.

| Difficulty | Stock output | Trained output | Output change | Stock request seconds | Trained request seconds |
|---|---:|---:|---:|---:|---:|
| Easy (20) | 12,487 | 25,553 | +104.6% | 74.06 | 272.04 |
| Medium (20) | 97,117 | 98,588 | +1.5% | 648.72 | 1,073.25 |
| Hard (20) | 155,724 | 133,722 | −14.1% | 934.62 | 1,370.55 |
| All (60) | 265,328 | 257,863 | −2.8% | 1,657.41 | 2,715.84 |

Mean generated tokens per problem fell from 4,422 to 4,298. Mean time rose from 27.6 to 45.3 s, and median time rose from 12.7 to 24.9 s. The aggregate output rate measured from request send to final reply retained 59.3% of stock. At those rates, matching stock elapsed time would require about 41% fewer output tokens. Token savings came from the hard stratum, while the trained arm used twice as many tokens on easy problems. The author also found lower token use alongside higher generation time. Our observed wall-time ratio was 1.64× on sequential N1X requests versus approximately 2.11× implied for the author's concurrent H100 batch.

| Difficulty | Stock solved | Trained solved | Trained rescues | Trained losses | Both solved | Neither solved |
|---|---:|---:|---:|---:|---:|---:|
| Easy | 20/20 | 15/20 | 0 | 5 | 15 | 0 |
| Medium | 14/20 | 15/20 | 2 | 1 | 13 | 4 |
| Hard | 7/20 | 5/20 | 1 | 3 | 4 | 12 |
| All | 41/60 | 35/60 | 3 | 9 | 32 | 16 |

Accuracy fell from 68.3% to 58.3%. The two-sided exact McNemar test on the 12 discordant pairs gives p = 0.146 at the prespecified 0.05 threshold. Three passes rescued LeetCode 3720, LeetCode 3737 and AtCoder abc393_e. Nine previously passing answers failed. Among the 20 IDs shared with the author, local scores were 12 stock and 9 trained. The published scorecard gives aggregate scores, so it cannot identify which of those 20 upstream answers passed. Each arm took one sample per prompt. [All 120 grades and request measurements](../../bench/n1x/20261205-qwen4-loop-livecodebench.csv)

Stock spent 40.42 request seconds and 6,471 generated tokens per correct solve, versus 77.60 s and 7,368 tokens for three passes. Three passes took longer on 49 of 60 problems. The largest increase was 140.0 s on LeetCode 3781 and the largest saving was 55.9 s on AtCoder arc192_e. Stock recorded 13 wrong answers, three execution errors, one test-case timeout, one missing fenced solution and one generation cap. Three passes recorded 21 wrong answers, three execution errors and one test-case timeout. All 120 generation requests finished within the 900 s deadline.

The larger sample reverses the six-problem HumanEval pilot. The published direction carries over for output tokens and elapsed time. The published coding accuracy gain did not carry over. Keep stock DFlash2 as the daily N1X profile and retain three passes as an explicit option. The difference between studies leaves three separate questions open: cross-runtime loop arithmetic, sensitivity to the FastQ/A4 deployment, and the effects of sampling and grading.

### What differs in the implementation

The author's evaluation launcher selects the Alesha v3 export of step 40. Native conversion uses the v1 export of that step. Comparing the two released files after mapping the mixer names, flattening the four streams and adding one to the v1 norm offsets gave exact FP32 equality for all 46 active tensors (12,812,288 values). The native converter separately verified that all projection LoRA B matrices are zero. Both runtimes use the previous core exit for the four mixers and the same pass and remaining-pass gate rows. [Author's evaluation launcher](https://github.com/jasontitus/loopedqwen/blob/2ac91104ec0111e3b2aa83e70d04c7cb790f2b05/scripts/runpod_qwen4_35b_smart.py#L317-L352) · [Released checkpoints](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/tree/7b08957d6bf36562a825e3c248285c37f6c361b6) · [Author's loop schedule](https://github.com/jasontitus/loopedqwen/blob/2ac91104ec0111e3b2aa83e70d04c7cb790f2b05/vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen4_exp.py#L948-L1002)

The author's own stock and mathematically equivalent one-pass adapter control scored 29 and 24 on the same 60 problems. That five-solve spread illustrates the sensitivity of this particular evaluation. It does not estimate the uncertainty of the N1X paired result. [Published one-pass control](https://github.com/jasontitus/loopedqwen/blob/2ac91104ec0111e3b2aa83e70d04c7cb790f2b05/docs/SCORECARD_QWEN4_35B.md)

Reweighting the observed N1X easy, medium and hard pass rates to the author's 15/18/27 mix gives 61.75% stock and 52.50% trained. The original equally weighted rates were 68.33% and 58.33%. The difficulty mix moves both levels substantially and leaves the stock lead at 9.25 percentage points. This descriptive calculation holds the N1X rates fixed within each difficulty. The individual problems, prompts and sampling still differ. It does not replace either observed score.

There is a difference at the entry to each extra pass. Let `n` be the previous state after per-stream normalization and learned gain. Native code uses `n × RMS(anchor) / RMS(n)` as specified by the checkpoint's `s_hat_mode=rms_match` and the independent NInfer reference. The published vLLM entry uses `n × RMS(anchor)`. Both use per-stream RMS matching for the low-rank delta. With the released weights and eight identical synthetic BF16 input pairs, a CPU evaluation of the native formula and the author's PyTorch module gave different BF16 values at 108 of 65,536 coordinates for the first extra pass and 88 for the second. Relative L2 differences were 0.00490% and 0.00474%. All four mixer formulas produced identical BF16 outputs on the shared test inputs at both pass indices. This checks the formulas in isolation. It leaves the effect on downstream logits and coding scores open. [vLLM entry and mixers](https://github.com/jasontitus/loopedqwen/blob/2ac91104ec0111e3b2aa83e70d04c7cb790f2b05/vllm_looped_qwen38/vllm_looped_qwen38/layers.py#L255-L268) · [NInfer reference](https://github.com/iamwavecut/ninfer-all/blob/009f86c484dd9d476e5b521b500a85e8d0a31fb8/tools/reference/qwen4_exp_loop.py)

Individual losses also have observable causes at grading time. On LeetCode 3811 the trained code added one to every reversed alphabet index, giving `'a'` the value 27. Its explanation claimed 26. The stock code returned the correct value. On AtCoder abc395_b the trained answer ended with a fenced example output. EvalScope extracted the example as the submission. These examples distinguish an algorithmic error from a formatting failure in the primary results.

### Regrading the saved answers

The author’s extractor and execution grader were run locally on all 120 saved completions. The native API had already separated reasoning from the final answer, so the extractor received the final-answer body. The original stop requirement and all tests were retained. EvalScope gave 41/60 stock and 35/60 trained. The author’s grader on Windows gave **37/60 stock and 30/60 trained**, with three trained rescues, ten losses, 27 both correct and 20 both incorrect. Switching graders kept the stock lead. This sensitivity check required zero new model generations. [Author's extraction and grading code](https://github.com/jasontitus/loopedqwen/blob/2ac91104ec0111e3b2aa83e70d04c7cb790f2b05/scripts/eval_public_coding.py)

All nine changed verdicts went from pass to fail and returned at 12.00–12.12 s. The author's grader budgets 12 s for the entire submission and launches a separate Python process per standard-input case. EvalScope uses six seconds per case. This makes the alternate result sensitive to Windows process startup and host load. The affected stock answers were abc393_f, abc392_c, abc395_f and abc390_e. The affected trained answers were abc387_a, abc392_c, LeetCode 3751, abc393_e and abc390_e.

### Interventions during N1X reasoning

Each native request received a 21,504-token thinking budget within the 28,672-token total limit. The shipping launcher's `--reasoning-loop conclude` can also insert a 25-token instruction that closes the thinking phase early. The answer continues and can still finish with a normal stop. Matching each saved completion's output count to its server log showed 26 stock and 29 trained interventions from repeated reasoning. One further stock answer received the 25-token instruction on exhausting its thinking budget. The author’s harness sets the generation cap and has no corresponding repeated-reasoning guard in the published sampling call. Matching the total token cap and requested effort therefore left a material protocol difference. [Author's sampling configuration](https://github.com/jasontitus/loopedqwen/blob/2ac91104ec0111e3b2aa83e70d04c7cb790f2b05/scripts/vllm_eval_v4_six_arm.py#L748-L772) · [N1X serving behavior](../serving.md) · [All 120 regrades and guard events](../../bench/n1x/20261205-qwen4-loop-livecodebench-diagnostics.csv)

The guard fired on 0 easy, 8 medium and 18 hard stock answers, and 3 easy, 9 medium and 17 hard trained answers. Of the nine trained losses, four triggered it in both arms, three only in the trained arm, and two in neither. All three trained rescues triggered it in both arms. The guard responds to text the model has already generated, which makes its activation a consequence as well as a potential influence on the answer. These logs establish intervention frequency. Testing its effect on correctness would require new generation under matched controls.
