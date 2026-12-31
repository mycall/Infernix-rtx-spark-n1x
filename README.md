# Infernix

A from-scratch C++20/CUDA single-GPU inference engine tuned for **NVIDIA RTX Spark N1X** and built for **native Windows ARM64** with CUDA 13.5 and the `sm_121a` GPU target. Based on [Infernix](https://github.com/Wallawalla47) and [NInfer](https://github.com/Neroued/ninfer).

For the official Qwen4-35B-A3B FP8 import and optional BF16 P12 table, see the
[N1X build, qualification status and rollback instructions](docs/qwen4-fp8-n1x.md).
Running `tools/run_qwen4_35b.ps1` without options still selects FastQ.

## Features

- **Native `sm_121a` Execution**: Retuned CUDA kernels (`NVFP4 A4` TMA, `1:1` FP32 Tensor Core accumulation, 24 MiB L2 CTA rasterization) with unified-memory MoE residency and streaming Per-Layer Embedding (PLE) n-gram tables.
- **OpenAI & Anthropic HTTP Server**: `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, and `/v1/decide` with streaming, reasoning controls, tolerant tool-call recovery, and constrained decoding (JSON Schema, regex, GBNF, choice grammars).
- **Multimodal Vision**: Built-in vision encoder support via `--vision`.
- **Speculative Decoding**: Multi-Token Prediction (`--spec mtp`), DFlash2 companion drafting (`--spec dflash2 --draft-model`), and n-gram copy drafting.
- **LoRA Adapters**: Runtime Hugging Face PEFT LoRA loading via `--lora <dir|adapter_model.safetensors>` with adjustable strength via `--lora-scale <float>` (supports `Qwen4ExpForCausalLM` `lm_head` adapters and Inkling 2).
- **Hybrid Prefix Cache & Quantized KV**: Content-addressed 64-token KV + GDN/conv state snapshots across GPU, host RAM, and disk, with 7 KV cache formats (`bf16`, `fp8`, `int8`, `k8v4`, `nvfp4`, `k4v2`, `vq2`).

## Supported Models

| Model | Architecture | Artifact / Download | Notes |
|---|---|---|---|
| **Qwen3.8-Flash-Next** | `Qwen4ExpForCausalLM` | [eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ](https://huggingface.co/eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ) | `FastQ-RHT16` (`69.999 GiB`), `--vision`, `--expert-a4-activations`, PLE n-gram volume, MTP. |
| **Qwen4-35B-A3B** | `Qwen4ExpForCausalLM` | [eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix) | `FastQ-RHT16` (`21.2 GiB`), `--vision`, `--expert-a4-activations`, PLE n-gram volume, MTP, DFlash2. |
| **Qwen4-35B-A3B (Dense8)** | `Qwen4ExpForCausalLM` | [eugene-kamenev/Qwen4-35B-A3B-NVFP4-Dense8-Infernix](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-Dense8-Infernix) | `Dense8` (`21.8 GiB`), `--vision`, W4A16 two-term A4R experts, PLE n-gram volume, MTP, DFlash2. |
| **Qwen4-35B-A3B DFlash2** | `Qwen4ExpForCausalLM` (draft) | [eugene-kamenev/Qwen4-35B-A3B-Dflash2-Infernix](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-Dflash2-Infernix) | Companion DFlash2 draft artifact (`525 MiB`) for `Qwen4-35B-A3B` via `--spec dflash2 --draft-model`. |
| **Inkling 2 Mini** | — | [wallawalla47/Inkling-2-Mini-Infernix](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix) | Pre-converted `.infernix` artifact. |
| **NemoChonk-Nano-95B-A7B-Preview** | `NemoChonkForCausalLM` | [agostino-code/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix](https://huggingface.co/agostino-code/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix) | NVFP4 / MXFP4 MoE (`53.5 GiB`, 2 parts), `--vision` (Pixtral + Mistral3 `patch_merge`), FP8 KV & indexer (`PromptPv8`), FP16 GDP, MTP, DFlash2, SuffixAutomaton n-gram, `262K` context (`./tools/download_models.sh --nemochonk-nano`). |
| **NemoChonk-Nano-95B-A7B DFlash2** | `NemoChonkForCausalLM` (draft) | [eugene-kamenev/NemoChonk-Nano-95B-A7B-DFlash2-Infernix](https://huggingface.co/eugene-kamenev/NemoChonk-Nano-95B-A7B-DFlash2-Infernix) | Companion 5-layer NVFP4+Q8 DFlash2 draft artifact (`717.4 MiB`) for `NemoChonk-Nano-95B-A7B-Preview` via `--draft-model` (auto-attached by `./presets/nemochonk-nano-fast.sh`). |
| **Qwen3.5 / Qwen3.6 / Qwen3.8** | `Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM` | [huggingface.co/wallawalla47](https://huggingface.co/wallawalla47) | Dense and MoE checkpoints. |

Other `.infernix` artifacts for **Qwen3.5**, **Qwen3.6**, and **Qwen3.8** can be found at [https://huggingface.co/wallawalla47](https://huggingface.co/wallawalla47).

## Quick Start

### Native Windows ARM64 build on N1X

Use the ARM64 Native Tools Command Prompt for Visual Studio with the ARM64 MSVC toolset,
Windows SDK, CMake, Ninja and CUDA 13.5 installed. Set `VCPKG_ROOT` to a bootstrapped
vcpkg checkout. From the repository root, run these commands in that prompt.

```bat
"%VCPKG_ROOT%\vcpkg.exe" install ffmpeg[core,avcodec,avformat,swscale]:arm64-windows curl[core,ssl]:arm64-windows libjpeg-turbo:arm64-windows --host-triplet arm64-windows
cmake -S . -B build-win-arm64 -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_TOOLCHAIN_FILE=%VCPKG_ROOT%/scripts/buildsystems/vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=arm64-windows -DVCPKG_HOST_TRIPLET=arm64-windows -DBUILD_TESTING=ON
cmake --build build-win-arm64 --target infernix-serve
set "PATH=%VCPKG_ROOT%\installed\arm64-windows\bin;%CUDA_PATH%\bin;%PATH%"
build-win-arm64\apps\infernix-serve.exe --help
```

The Windows build links the linear CUDA kernels separately to limit device-link memory.
The server loads both CUDA images during startup alongside the model weights.

The server takes Windows paths for the model shards, template and n-gram file. Give the
first `.infernix` file as the model argument and keep its `.part-*` files in the same
directory.

### Start a model

From PowerShell 7 with the arm64-windows dependency directory and CUDA bin directory on PATH, run one of these launchers from the repository root.

```powershell
.\tools\run_qwen4_35b.ps1
.\tools\run_qwen38_fn.ps1
```

Run one launcher at a time. Both default to DFlash2, listen at `http://127.0.0.1:18002/v1`, and advertise `infernix-fastq`. The Qwen4 launcher defaults to xhigh reasoning. The Flash-Next launcher defaults to NVIDIA FP4 Local FastQ-RHT16 with medium reasoning. Both use model directories under `~\models` and allow up to 262,144 tokens per request. See [native N1X serving](docs/serving.md#native-windows-arm64-serving-on-n1x) for files and overrides.

## Qwen4-35B-A3B performance on RTX Spark N1X

These are observed native DFlash2 serving sessions. Both snapshots had one request running and none waiting. The ECO-Silent + Energy Saver session reported 15–25 W, with 65–75 W measured at the wall. The last 10 requests had different cache-hit rates and batch sizes, so these snapshots describe the workloads observed under each profile.

| Power profile | Window | Requests completed in session | TTFT | Cached | Prefill (tok/s) | Decode (tok/s) | Batch | DFlash2 acceptance | Accepted per round | N-gram acceptance | N-gram rounds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Performance Boost | Session | 237 | 1.6 s | 95.1% | 3,530 | 106.0 | 1.14 | 59.0% | 1.65 | 78.0% | 3,441 |
| Performance Boost | Last 10 | 237 | 2.0 s | 96.1% | 4,310 | 149.6 | 1.40 | 57.4% | 1.66 | 78.9% | 205 |
| ECO-Silent + Energy Saver | Session | 256 | 1.6 s | 94.9% | 3,560 | 106.9 | 1.14 | 58.8% | 1.64 | 78.2% | 3,664 |
| ECO-Silent + Energy Saver | Last 10 | 256 | 1.6 s | 89.5% | 3,760 | 108.9 | 1.16 | 55.5% | 1.42 | 84.7% | 112 |

See the [paired throughput comparison](docs/gb10/20261204-changelog.md) for tests with prompts through 10,240 tokens.

[Upstream recipes, LoRA and Linux benchmarks](https://github.com/eugene-kamenev/Infernix-dgx-spark-gb10/blob/cdb0b6a2b/README.md)

## Documentation
**User Guides**
- [CLI Guide](docs/cli.md)
- [HTTP Serving & API Reference](docs/serving.md)
- [Serving Recipes](recipes/README.md)
- [Launch Presets](presets/README.md)
- [Qwen3.8-Flash-Next Guide](docs/qwen3_8-flash-next.md)
- [Weight Conversion Guide](docs/weight-conversion.md)
- [Perplexity & Quality Evaluation](docs/perplexity.md)

**Engineering & Architecture**
- [Performance Overview](docs/performance.md)
- [Upstream optimization roadmap](docs/gb10_roadmap.md)
- [Engine Architecture](docs/maintainer/engine-architecture.md)
- [Numerical Acceptance Policy](docs/maintainer/model-quality.md)
- [Documentation Map](docs/README.md)

## Credits

- **[Infernix](https://github.com/Wallawalla47)** ([Wallawalla47](https://github.com/Wallawalla47)) — base engine, `.infernix` v3 artifact format, hybrid prefix cache, and `Qwen3.8-Flash-Next`
- **[NInfer](https://github.com/Neroued/ninfer)** ([Neroued](https://github.com/Neroued)) — original C++/CUDA engine and artifact architecture
- **[Strata](https://github.com/Niko1221/Strata)** ([Niko1221](https://github.com/Niko1221)) — single-GPU `Qwen3.8-Flash-Next` execution
- [IST-DASLab](https://github.com/IST-DASLab) (`llmq`), HyperQuant, Four Over Six, the Qwen team, and NVIDIA
