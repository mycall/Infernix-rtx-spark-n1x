# Native Windows ARM64 FastQ server on N1X, November 30, 2026

The native branch starts from N1X `deedd6850`. Its two selective Windows file-I/O backports end at `06fee6609`. The working-tree server port was tested on that revision. Relative to fork `origin/main` at `c2031fc4a`, the branch has 42 commits of its own. Before this entry, the difference from that base covered 113 files, 4,337 insertions and 983 deletions. The server-port edits relative to HEAD covered 44 files, 898 insertions and 248 deletions. The integrated `cuda-kernel-toolkit/` is excluded from the inventory.

| Subsystem | Change on the native branch |
| --- | --- |
| Build and product | M. CMake checks the native ARM64 host target, passes the host ISA to MSVC and nvcc, and resolves ARM64 FFmpeg, curl and JPEG dependencies. The README gives the build and model launch. |
| Core and artifact | A/M. Win32 overlapped reads supply the artifact and direct-read queue. CPU placement uses process affinity and OS efficiency classes. Host-load accounting and NVML loading use Windows APIs. |
| Ops | M. BF16, Q4 and Q8 launches use the Windows tensor-map descriptor path. Staged eager launches have one buffer per stream. Referencing the NVFP4 promotion settings in template arguments lets MSVC compile the CUDA host stubs. CPU experts use ARM64 NEON and Windows CPU-feature detection. |
| Models and runtime | M. The Qwen4 volume-backed n-gram cache uses portable atomic byte updates. Expert trace files and cost records use Windows path and process APIs. |
| Serving and templates | M. The server uses Windows socket, console and logging APIs. Jinja range operations use unsigned distances and checked slice arithmetic. Tests cover Windows socket options, CPU placement and integer range boundaries. |

During future syncs, preserve the Spark GPU's 48-SM schedules, FP32 accumulation, packed instruction workarounds, sliced-K choices and speculative decoding configuration. The native port uses the existing UMA full-device expert plan and K8V4 decode path. Windows supplies the CPU topology and file services. Linux configurations and cross-platform performance remain unqualified by this run.

## Qualification

The build used CUDA 13.5.37, MSVC 19.52, FFmpeg 9.1, libjpeg-turbo 3.2.1 and curl 8.23.0. The server and dependency DLLs are ARM64. vcpkg used x64 MSYS tools during the FFmpeg build. Native device and file I/O checks passed. Eleven selected CTest entries passed across topology, CPU experts, Jinja, HTTP, quantized linear operators, tensor-map staging and BF16 grouped convolution.

FastQ-RHT16 loaded 68.37 GiB of GPU weights and allocated 5.51 GiB for KV. The server started with four lanes, a 262,144-token request limit, 524,288 requested KV slots and 12,288-token prefill chunks. Buffered and streamed chat matched the WSLC answer. A 12,438-token request recovered the expected word from the start of the prompt.

Three sequential fixed-128 counting trials each generated 128 tokens, matched the reference text exactly and finished at the length limit. All reported zero cached prompt tokens. Client elapsed times were 0.863, 0.386 and 0.389 seconds at the user's lower-clock setting.

At a 12,288-token prefill chunk, llama-benchy 0.4.0 exercised approximately 2,048, 6,144 and 10,240 input tokens with one, two and four clients. Three batches per case produced 63 successful 128-token outputs on both native Windows and WSLC. Native mean time to first token was 4.1–14.8% lower across the nine cases. Aggregate decode throughput was higher in seven cases and lower in two (−0.9% at 2,048 tokens with two clients and −3.9% at 10,240 with four). GPU clocks were not matched between platforms.

The native FastQ launch now uses 16,384-token prefill chunks. A single request followed by four concurrent requests exercised 17,039–17,040 input tokens each and recovered the expected words with zero cached tokens. The smallest sampled driver-reported free GPU memory was 11.9 GiB. Maximum context and sustained four-client load remain unmeasured.

In a sequential native comparison (12,288 first, then 16,384), each chunk setting served the same three measured prompts at each length after one warmup. All answers matched and cached tokens were zero. At 16,039 input tokens, the larger chunk reduced prefill from two steps to one and mean time to first token from 4.254 to 4.167 seconds. At 17,039 tokens, both sizes used two steps and mean time to first token was 4.524 and 4.500 seconds respectively. GPU clocks were unconstrained.
