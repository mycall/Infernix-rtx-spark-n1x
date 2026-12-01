# Choosing a Qwen3.8-Flash-Next profile on N1X

HC4 is the measured Infernix baseline for the 96 GiB partition at CUDA 13.5. The November 29 n1x-ai benchmark used image `sha256:fa6b9db199f1d4e2ab7e99b669d1e312b3ce62c7909ca84a50c2ad19064a3819`; its saved image ID matches the local image whose metadata declares `CUDA_VERSION=13.0.2`. That run is historical and excluded from the keeper decision under the CUDA 13.5 minimum. Earlier vLLM runs also lack qualification at the required version. FastQ awaits a matched run. Weight representation, draft implementation, cache policy, generated lengths and server scheduling all contribute to the numbers below.

| Workload | n1x-ai vLLM | Infernix HC4 | DS4 native Windows |
| --- | --- | --- | --- |
| Short inventory at 96 GiB, six runs each | 6/6, median 7.667 s including setup, 5.590 s follow-up | 6/6, median 8.060 s including setup, 4.869 s follow-up | No matched 96 GiB result |
| Two simultaneous 250K histories, three tasks per client at 96 GiB | 6/6 in 201.65 s | 3/6 in 109.41 s under the historical 30 s admission timeout | No matched result |
| Short inventory at 64,000 MiB, November 29 | Stock profile requires 98,304 MiB | 6/6, median 8.353 s including setup and 2.358 s follow-up | Four fresh server starts, 2/6 correct on each |
| Fixed 128-token control at 64,000 MiB | No matched result | 6/6 exact, median server decode 85.30 tok/s | 6/6 exact on each start. The first two median server decode rates were 54.35 and 57.28 tok/s |

The archived 96 GiB results used matching tasks and partition, with each engine's own artifact and caching. Infernix completed the near-full group sooner after dropping a client's history. At 8 GiB, increasing its deadline to 300 s brought the score to 6/6 in 1,045.41 s. The current daily launcher has additional changes. The historical live vLLM image also differs from the current pin. [Matched 96 GiB comparison](20261123-partition-comparison.md#two-profiles-at-96-gib) · [Admission experiments](20261123-admission-experiments.md#full-histories)

## Infernix after the upstream sync

Both disposable sessions used checkout `b269066a`, image `baa993629996`, driver 621.24 and the 64,000 MiB partition. On the first start all three inventories and three counting controls passed. Their median workflow and follow-up times were 8.34 and 2.36 s, with 84.71 tok/s median server decode. Both 1K histories completed all six tasks in 21.80 s. After shutdown the runner deleted the private VHDX. A second fresh session loaded the identical image and ran the full matrix.

| Initial tokens | Active clients | Correct / planned, each repeat | Group seconds, first / second |
| ---: | ---: | ---: | ---: |
| 32,000 | 1 | 6/6, 6/6 | 41.36 / 20.64 |
| 32,000 | 2 | 6/6, 6/6 | 18.16 / 17.94 |
| 250,000 | 1 | 6/6, 6/6 | 207.77 / 194.62 |
| 250,000 | 2 | 6/6, 6/6 | 1,051.52 / 1,038.10 |

Each group had two histories with three tool tasks apiece. Even the one-client groups processed both histories. The 250K two-client initial selections reused 25,664 tokens per request. Time to first token ranged from 83.99 to 186.65 s across those four requests. That profile paid a large latency cost to alternate two near-full histories in the shared context pool. Short follow-ups generated 142 tokens on the six full-matrix trials, and the first setup took 11.21 s. Differences in cache reuse and completion lengths matter when comparing these results with the archived 96 GiB measurements.

The first and second Infernix result directories are `%LOCALAPPDATA%\infernix-bench\provision-check-082003` and `hc4-full-b269066a-20261129`. The second private disk and the temporary image export were removed after the full run.

## Native DS4 retest

On driver 621.24 with 64,000 MiB dedicated, the native CUDA server used the prepared AutoRound W4A16 hybrid target and DFlash2 profile. Both launches served the two archived inventory inputs, alternating for six trials, interleaved with the exact counting control. The HC4 session was downloading CUDA layers in the background. Throughput reflects those host conditions. No concurrent Infernix inference ran.

In both starts trials 1 and 3 passed. The other four reached the final request after selecting the correct tool and SKU, then returned empty final text. First-attempt scoring counts each as a failure. Complete workflow times for the two successes were 22.28 and 7.56 s on the first start, and 20.52 and 7.13 s on the second. The first success included cold setup. Fixed-output decode ranged from 54.06 to 55.34 tok/s and from 55.80 to 57.61 tok/s, respectively. The runner exited nonzero on each start and saved all scores.

The two records on this machine are under `%LOCALAPPDATA%\infernix-bench\ds4-native-084625` and `ds4-retest-085153`. The first run's TCP listener lookup reported PID 0. Its metadata was corrected using the DS4 process and command line observed while serving. The retest recorded the native process directly.

Two further starts reproduced the same short result and passed all counting controls. The four starts together scored **8/24 inventory workflows and 24/24 counting controls**. Those are repeated measurements on two archived inputs. A third-start long-context harness assumed the underlying backend's token-count endpoint was exposed. The Windows host allowlists only health, models and the two OpenAI completion routes. Calibration failed before scoring, including 404s at 32K and transport failures at 250K. Its 48 unscored tasks are excluded from model accuracy. The corrected fourth-start client calibrated the repeating text on short one-token public chat requests and validated actual initial usage in the measured requests. Long-context timing excludes those calibration probes. Runs are under `ds4-full-20261129` and `ds4-calibrated-20261129` in the same results root.

| Native DS4 initial tokens | Active clients | Correct / planned, each repeat | Group seconds, first / second |
| ---: | ---: | ---: | ---: |
| 32,000 | 1 | 6/6, 6/6 | 101.95 / 34.15 |
| 32,000 | 2 | 6/6, 6/6 | 28.21 / 28.56 |
| 250,000 | 1 | 6/6, 6/6 | 671.46 / 694.54 |
| 250,000 | 2 | 0/6, 0/6 | 16.02 / 336.80 (failed groups) |

The native model served each 250K history alone. The initial selections in the serial groups reused 423 tokens apiece. For the 32K two-client groups both histories reused 31,999 tokens on each initial selection. At 250K with two clients, the server reported KV exhaustion and context-size errors for all four initial requests across two groups. The remaining eight planned tasks never ran. Those errors terminated the streams without usage, which the first version of the adapter surfaced as a null-reference error. The server log is saved with the corrected-calibration run. The adapter now preserves explicit stream errors and diagnoses missing usage. A synthetic SSE check reproduced the explicit error path. The shorter failed-group wall time is unsuitable as a speed metric.

Across the corrected full matrix, DS4 passed 36/48 long tasks, 2/6 inventories and 6/6 fixed controls. Infernix passed 48/48, 6/6 and 6/6 on the same boot. For this full run, fixed decode medians were 55.90 tok/s for DS4 and 85.30 for Infernix. Each backend served alone. Initial cache hits and short answer lengths differed. These measurements favor Infernix over native DS4 for this mix on the 64,000 MiB partition. The 96 GiB timings below describe the tested configurations. A three-way ranking under the CUDA minimum remains open.

## Disk decision

The fresh 96 GiB runs matched the partition and scored workload. Their GPU KV
pools differed substantially. vLLM reported 730,605 tokens with its 15 GiB KV
budget, while HC4 allocated 262,144 tokens, shared across clients. Both profiles
passed 12/12 tasks across the two concurrent 250K groups. The median group times
were 191.32 s for vLLM and 1,006.34 s for HC4. These timings compare the deployed
configurations. They do not isolate engine performance at equal KV capacity.
HC4 reused only 25,664 tokens on each 250K continuation in its first repeat.
The focused 524,288-token HC4 retest held the 4 GiB host prefix cache and
262,144-token per-request limit fixed. It completed both groups 6/6 in
188.50 and 17.66 s. The first selections reused 0 and 25,664 tokens in the
first group, and 249,994 each in the second. Across both groups every
continuation reused at least 250,191 tokens. The first group's continuation
TTFT was 0.26–0.39 s, down from 163–166 s with the smaller pool.
The first group was close to both vLLM's zero-initial-hit repeats (191.73 and
190.91 s). Benchmark order and initial cache residency differed, so the
small wall-time difference does not establish a cold speed lead.
The warm second repeat shows the value of retaining both histories.
Results are under `%LOCALAPPDATA%\infernix-bench\hc4-96-kv524288-154620`.

On this host the dedicated native `qwen38fn-best-native` GGUF pair totals 120.89 GiB in file lengths. The two Infernix host directories total 97.18 GiB. A provisioned Infernix session also stages a 27.13 GiB n-gram copy until teardown. File lengths exclude image layers, caches and filesystem allocation effects. The n1x-ai W4A16 source target, DFlash2 checkpoint and FP8 PLE source directories total 70.14, 1.12 and 48.67 GiB respectively and serve as conversion inputs for the native route. Keep the assets required by the chosen profile when evaluating removal of derived copies.

These tests measure exact tool use, retrieval, format compliance and fixed-output speed. They do not establish a broad coding or reasoning accuracy ranking.
