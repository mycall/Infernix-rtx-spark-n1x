# Long-prompt prefill on RTX Spark N1X, November 24, 2026

On this N1X, 8,192-token prefill chunks beat the daily 4,096 setting on both passes at 25K, 50K and 100K. The gain diminished with length. At 200K, 8,192 took 3.75 and 2.03 extra seconds to deliver the first word. This experiment did not reproduce increasing throughput with prompt length.

| Prompt | Client first content, 4,096 (s) | Client first content, 8,192 (s) | Paired change in client tok/s | Engine prompt tok/s, 4,096 | Engine prompt tok/s, 8,192 |
| --- | --- | --- | --- | --- | --- |
| 25K | 13.36 / 14.07 | 11.91 / 11.85 | +12.2% / +18.8% | 1919 / 1821 | 2154 / 2169 |
| 50K | 26.16 / 27.33 | 25.22 / 25.99 | +3.7% / +5.2% | 1959 / 1876 | 2032 / 1972 |
| 100K | 52.29 / 53.70 | 51.70 / 52.19 | +1.1% / +2.9% | 1960 / 1908 | 1982 / 1964 |
| 200K | 106.26 / 104.57 | 110.01 / 106.60 | -3.4% / -1.9% | 1930 / 1961 | 1864 / 1924 |

Each cell gives pass 1 / pass 2. Client throughput divides actual prompt tokens by wall time from sending the request to receiving its first nonempty content delta. The paired change divides the 8,192 rate by the 4,096 rate for the same prompt. Engine timing runs from admission to first token commit. [Per-request results](20261124-long-prefill.csv)

## Workload and controls

The N1X ran driver 621.24, an 8 GiB GPU partition, ARM64 WSLC, CUDA 13.5 and the merged image `22d602a92207`. Both servers used the HC4-W4Dense artifact, DFlash2 K3, eager execution, INT8 KV, 262,144-token context and KV pool, eight configured lanes, one active request and the daily 4 GiB host prefix cache. Both startup logs reported experts on device, a 66.83 GiB model allocation and 3.29 GiB of KV. The command lines differed only in prefill chunk size.

The client generated deterministic inspection logs with a color near the midpoint, calibrated their sizes before timing and asked for the color with greedy sampling and thinking disabled. Pass 1 went from 25K to 200K. Pass 2 used new texts and went from 200K to 25K. Paired prompts matched in SHA-256, engine prompt count and expected output. All 16 requests returned the correct word, counted two completion tokens, and reported zero cached prompt tokens. This is a synthetic retrieval task with one concurrent client.

Each setting had one server start, including the engine's normal startup warmup. All 4,096 runs preceded all 8,192 runs. While requests were active, the server's periodic prefill samples averaged 1,726 versus 1,532 MHz and 60 versus 68 °C, respectively (80 and 79 samples). Power averaged 28.2 versus 25.7 W. The two passes show the observed spread at each length. They cannot separate chunk-size effects from clock or thermal differences between server runs.

The comparison is between two Infernix configurations on the same N1X. Basalt was not timed here. Basalt's Flash-Next auto-prefill policy sizes chunks to amortize streamed expert weights. The N1X runs used device-resident experts. For a worker that also reuses conversation prefixes, the [earlier N1X test](20261123-worker-tuning.md#prefill-chunk-size) records the cache-hit cost of widening the chunk.

## Reproduction

Use the local merged image and mounted artifacts described in the [N1X serving guide](../../docs/serving.md#hc4-w4dense-with-dflash2-on-n1x-under-wslc). Start one benchmark container, wait for its listening log, run both passes, then stop it before starting the other width. Node.js v22.23.4 ran the [client](long-prefill.mjs). Its trial argument is zero-based. The CSV numbers passes from one.

```powershell
$width = 4096  # repeat the block with 8192
$name = "infernix-prefill-$width"
.\tools\run_wslc_hc4_dflash2.ps1 -Image infernix:n1x-resync-b67e16f1 -Name $name -Port 8134 -PrefillChunk $width
wslc logs -f $name 2>&1 | Select-String 'listening on http' | Select-Object -First 1
node bench/n1x/long-prefill.mjs http://127.0.0.1:8134 0 25 50 100 200
node bench/n1x/long-prefill.mjs http://127.0.0.1:8134 1 200 100 50 25
wslc stop $name
```
