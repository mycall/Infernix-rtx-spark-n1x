# Infernix

A from-scratch C++20/CUDA single-GPU inference engine retuned for the **NVIDIA DGX Spark** (`NVIDIA GB10`, `sm_121a`, 128 GB unified LPDDR5X, 64-bit Linux `aarch64`), based on [Infernix](https://github.com/Wallawalla47) and [NInfer](https://github.com/Neroued/ninfer).

The N1X supports a [native Windows ARM64 build](#native-windows-arm64-build-on-n1x). For WSLC, see [N1X setup and serving](docs/serving.md#hc4-w4dense-with-dflash2-on-n1x-under-wslc) and [benchmark history](bench/n1x/README.md).

## Features

- **Native `sm_121a` Execution**: Retuned CUDA kernels (`NVFP4 A4` TMA, `1:1` FP32 Tensor Core accumulation, 24 MiB L2 CTA rasterization) with unified-memory MoE residency and streaming Per-Layer Embedding (PLE) n-gram tables.
- **OpenAI & Anthropic HTTP Server**: `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, and `/v1/decide` with streaming, reasoning controls, tolerant tool-call recovery, and constrained decoding (JSON Schema, regex, GBNF, choice grammars).
- **Multimodal Vision**: Built-in vision encoder support via `--vision`.
- **Speculative Decoding**: Multi-Token Prediction (`--spec mtp`), DFlash2 companion drafting (`--spec dflash2 --draft-model`), and n-gram copy drafting.
- **Hybrid Prefix Cache & Quantized KV**: Content-addressed 64-token KV + GDN/conv state snapshots across GPU, host RAM, and disk, with 7 KV cache formats (`bf16`, `fp8`, `int8`, `k8v4`, `nvfp4`, `k4v2`, `vq2`).

## Supported Models

| Model | Architecture | Artifact / Download | Notes |
|---|---|---|---|
| **Qwen3.8-Flash-Next** | `Qwen4ExpForCausalLM` | [eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ](https://huggingface.co/eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ) | `FastQ-RHT16` (`69.999 GiB`), `--vision`, `--expert-a4-activations`, PLE n-gram volume, MTP. |
| **Qwen4-35B-A3B** | `Qwen4ExpForCausalLM` | [eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix) | `FastQ-RHT16` (`21.2 GiB`), `--vision`, `--expert-a4-activations`, PLE n-gram volume, MTP, DFlash2. |
| **Qwen4-35B-A3B DFlash2** | `Qwen4ExpForCausalLM` (draft) | [eugene-kamenev/Qwen4-35B-A3B-Dflash2-Infernix](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-Dflash2-Infernix) | Companion DFlash2 draft artifact (`525 MiB`) for `Qwen4-35B-A3B` via `--spec dflash2 --draft-model`. |
| **Inkling 2 Mini** | — | [wallawalla47/Inkling-2-Mini-Infernix](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix) | Pre-converted `.infernix` artifact. |
| **Qwen3.5 / Qwen3.6 / Qwen3.8** | `Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM` | [huggingface.co/wallawalla47](https://huggingface.co/wallawalla47) | Dense and MoE checkpoints. |

Other `.infernix` artifacts for **Qwen3.5**, **Qwen3.6**, and **Qwen3.8** can be found at [https://huggingface.co/wallawalla47](https://huggingface.co/wallawalla47).

## Quick Start

### Prerequisites

Ubuntu 24.04 LTS (`aarch64`), CUDA 13.0, GCC 13.3:

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake ninja-build pkg-config \
  libavformat-dev libavcodec-dev libavutil-dev libswscale-dev \
  libcurl4-openssl-dev
```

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

The server takes Windows paths for the model shards, template and n-gram file. Give the
first `.infernix` file as the model argument and keep its `.part-*` files in the same
directory.

This is the tested FastQ-RHT16 launch in the same command prompt. It serves four lanes
on loopback with a 262,144-token per-request limit.

```bat
set "MODEL_DIR=%USERPROFILE%\models\Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16"
set "INFERNIX_EXPERTS_ON_GPU=1"
set "INFERNIX_DRAFT_EXPERT_PRUNE=0.10"
build-win-arm64\apps\infernix-serve.exe "%MODEL_DIR%\Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16.infernix" ^
  --model-id infernix-fastq --chat-template tools/chat_templates/qwen3_8.jinja ^
  --expert-a4-activations --spec mtp --draft-tokens auto --lm-head-draft ^
  --ngram-volume "%MODEL_DIR%\Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram" ^
  --ngram-residency volume --ngram-cache-mib 256 --ngram-draft-tokens 31 --ngram-min-match 8 ^
  --kv-dtype k8v4 --max-context 262144 --kv-capacity 524288 --fast-path preemption ^
  --host-context-mib 256 --max-concurrency 4 --prefill-chunk 16384 --pending-timeout-ms 300000 ^
  --preserve-thinking --restore-tool-reasoning --reasoning-effort medium --reasoning-loop conclude ^
  --tolerant-tool-calls --default-max-tokens 32768 --ram-free-mib 2048 --host 127.0.0.1 --port 18002
```

From PowerShell 7, launch Qwen4-35B-A3B with the dependency PATH set as above:

```powershell
.\tools\run_native_fastq.ps1
```

The coding profile serves `infernix-fastq` at `http://127.0.0.1:18002/v1` with DFlash2 and xhigh reasoning using the bundled Qwen4 template. The launcher reads the target and companion from their named directories under `~/models`. Use `-Backend mtp` for the built-in drafter, `-DraftPath` for a different companion location, or `-ModelDirectory` for the target directory. Pointing `-ModelDirectory` at the Qwen3.8 Flash-Next directory above selects its MTP profile. The Qwen4 profile allows 262,144 tokens per request; the [paired throughput comparison](docs/gb10/20261204-changelog.md) measured prompts through 10,240 tokens.

### Build

```bash
cmake -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121a
ninja -C build-native -j "$(nproc)" infernix-serve infernix_bench
```

> [`Dockerfile`](Dockerfile) is untested; native host builds are recommended.

### Run

Start the server with any `.infernix` artifact:

```bash
./build-native/apps/infernix-serve /path/to/model.infernix \
  --chat-template tools/chat_templates/qwen3_8.jinja \
  --host 0.0.0.0 --port 8000
```

Or launch the `Qwen3.8-Flash-Next` (`FastQ-RHT16`) or `Qwen4-35B-A3B` (`FastQ-RHT16`) preset via [`tools/run_server.sh`](tools/run_server.sh) or [`tools/run_qwen4_35b.sh`](tools/run_qwen4_35b.sh):

```bash
./tools/run_server.sh fastq
./tools/run_qwen4_35b.sh
SPEC_BACKEND=dflash2 ./tools/run_qwen4_35b.sh
```

See [Qwen3.8-Flash-Next Guide](docs/qwen3_8-flash-next.md) and [HTTP Serving](docs/serving.md) for concurrency queueing (`--pending-timeout-ms`, `--max-pending-requests`), PLE cache sizing (`--ngram-cache-mib`), and `INFERNIX_DRAFT_EXPERT_PRUNE`.

## Performance Snapshot (`NVIDIA GB10`)

Measured on `Qwen3.8-Flash-Next` (`FastQ-RHT16`, `int8` KV cache, `68.8 GiB` GPU weights, `~14–16s` startup):

| Benchmark | Result |
|---|---|
| **`llama-benchy` (`pp2048 tg128 @ d0`, `c1 / c2 / c4`)** | `107.2` / `155.1` / `220.0 tok/s` |
| **Greedy decode (`c1`, real prompts, MTP)** | `101.6–122.5 tok/s` (`76.9–82.0%` acceptance) |
| **`262K` NIAH Gate (`2048` needles)** | **PASS (`2048/2048`)** at `163.4–365.6 tok/s` |
| **`tool-eval-bench` (`HC4-W4Dense`)** | **99 / 100** (`68` passed, `0` partial, `1` failed) |

## Documentation

Notice: Correct documentation for DGX Spark is in progress. Join the [Discord channel](https://discord.gg/4c5ZJ8rjtw) if you have a question.


**User Guides**
- [CLI Guide](docs/cli.md)
- [HTTP Serving & API Reference](docs/serving.md)
- [Qwen3.8-Flash-Next Guide](docs/qwen3_8-flash-next.md)
- [Weight Conversion Guide](docs/weight-conversion.md)
- [Perplexity & Quality Evaluation](docs/perplexity.md)

**Engineering & Architecture**
- [Performance Overview](docs/performance.md)
- [GB10 Optimization Roadmap](docs/gb10_roadmap.md)
- [Engine Architecture](docs/maintainer/engine-architecture.md)
- [Numerical Acceptance Policy](docs/maintainer/model-quality.md)
- [Documentation Map](docs/README.md)

## Credits

- **[Infernix](https://github.com/Wallawalla47)** ([Wallawalla47](https://github.com/Wallawalla47)) — base engine, `.infernix` v3 container, hybrid prefix cache, and `Qwen3.8-Flash-Next`
- **[NInfer](https://github.com/Neroued/ninfer)** ([Neroued](https://github.com/Neroued)) — original C++/CUDA engine and artifact architecture
- **[Strata](https://github.com/Niko1221/Strata)** ([Niko1221](https://github.com/Niko1221)) — single-GPU `Qwen3.8-Flash-Next` execution
- [IST-DASLab](https://github.com/IST-DASLab) (`llmq`), HyperQuant, Four Over Six, the Qwen team, and NVIDIA
