# Llama CUDA prefill on Windows, 1 December 2026

This benchmark follows #228. It uses a Ryzen 7 9800X3D and RTX 4080
SUPER with driver 610.88. The CUDA toolkit used for the native DLL
is 13.3 and the profiler is Nsight Systems 2026.1.3. The baseline
uses the inference source at `24c590f`, which also backs the v0.2.1
release, and llama.cpp b12893.
Rbitnet and llama.cpp use F32 KV, and Ollama 0.40.19 uses its default
F16 KV as confirmed by its runner log. The context is 2,048 tokens.
Each case uses a warm model and a cold prefix and requests 64 greedy
output tokens from one HTTP client. Ollama clears the KV by unloading
and reloading the model outside the measured interval. The input and
output token counts are checked. The benchmark records HTTP timings
and measures time to first streamed content on separate cold-prefix
requests. Ollama streams NDJSON. Rbitnet and llama.cpp stream SSE.

[Per-request measurements](measurements.csv) include both latency
series and, where captured, whether the streamed text matches the
corresponding nonstreamed response. The initial 1B baseline has no
text comparison field. VRAM is the observed device-wide peak above
the idle sample for the mode, in MiB. It includes other device
activity and is not a measurement of private allocations.

The Llama 1B reference uses a Q4_K_M GGUF with SHA-256
`3f5a22426976ab26cfe84dba63c1d08391717abb1af893e10f1b2968d862dcc1`.
The Llama 8B reference uses the Q4_K_M model from the local Ollama
manifest, SHA-256
`667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29`.

## Llama 1B baseline

20 HTTP and 20 SSE observations per case. The parent ticket's long
case is 1,024 input tokens. Latencies below are in milliseconds.

| Engine / mode | Prefill p50 | HTTP p50 | HTTP p95 | First content p50 | First content p95 | Decode tok/s p50 | VRAM delta (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp | 29.3 | 253.8 | 303.6 | 70.6 | 98.1 | 355.4 | 1,371 |
| Rbitnet serial | 2,133.0 | 2,315.3 | 5,134.5 | 2,154.2 | 4,946.3 | 397.5 | 2,865 |
| Rbitnet SIMT blocks | 827.0 | 1,007.4 | 1,022.0 | 846.4 | 861.0 | 400.0 | 1,209 |
| Rbitnet Tensor Cores | 454.5 | 647.8 | 881.8 | 476.1 | 652.8 | 383.2 | 1,694 |

At 633 input tokens, the Tensor Core path reproduced the earlier
result at 268.5 ms prefill and 446.5 ms HTTP p50. At 64 input tokens,
it measured 31.0 ms prefill and 186.6 ms HTTP p50. The 1,024-token
reference would require at most 304.5 ms HTTP p50 to pass the parent
ticket's 1.20× target against this llama.cpp run.

## Llama 8B baseline

The 1,024-token case uses 20 HTTP and 20 SSE observations per engine
or block mode. The slow serial control uses three observations of each
kind, so its p95 is omitted. Latencies are in milliseconds.

| Engine / mode | Prefill p50 | HTTP p50 | HTTP p95 | First content p50 | First content p95 | Decode tok/s p50 | VRAM delta (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp | 124.7 | 823.8 | 861.4 | 145.4 | 151.5 | 105.1 | 5,567 |
| Rbitnet serial | 10,213.0 | 10,926.6 | — | 10,301.8 | — | 92.4 | 6,227 |
| Rbitnet SIMT blocks | 5,624.0 | 6,344.1 | 7,707.5 | 5,596.2 | 5,766.6 | 92.1 | 11,976 |
| Rbitnet Tensor Cores | 2,578.5 | 3,294.7 | 3,403.7 | 2,589.1 | 2,621.2 | 91.8 | 5,646 |

At 64 input tokens, block-prefill medians were 350.5 ms SIMT and
181.0 ms Tensor Cores. The 1.20× target on the 1,024-token case is
988.6 ms HTTP p50 against this llama.cpp run.

## Ollama cross-check

Both models use the same GGUF blobs as the other engines, verified
against the model-layer digests in the local Ollama manifests.
The long case uses 20 HTTP and 20 streaming observations per model.
The short cross-check uses three of each and reports medians.
The parent threshold uses the F32 llama.cpp runs above.

| Model / prompt | Prefill p50 | HTTP p50 | HTTP p95 | First content p50 | First content p95 | Decode tok/s p50 | VRAM delta (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1B / 64 | 83.3 | 236.1 | — | 115.7 | — | 495.8 | 1,283 |
| 1B / 1,024 | 116.7 | 276.7 | 298.7 | 145.0 | 237.9 | 464.5 | 1,286 |
| 8B / 64 | 110.7 | 654.8 | — | 137.9 | — | 125.5 | 5,161 |
| 8B / 1,024 | 212.6 | 760.0 | 780.4 | 242.0 | 249.2 | 122.6 | 5,239 |

## Nsight attribution

The 1,024-token SIMT and Tensor Core captures use a one-output request
so their kernel totals primarily measure prefill. These are profiled
kernel durations, separate from the HTTP latency observations above.

| Mode | Q4_K projections | Q6_K projections | Attention |
|---|---:|---:|---:|
| SIMT | 661.4 ms (80.0%) | 117.1 ms (14.2%) | 46.1 ms (5.6%) |
| Tensor Cores plus SIMT | 326.2 ms (73.3%) | 70.1 ms (15.7%) | 45.9 ms (10.3%) |

The compensated Tensor Core Q4_K kernel alone was 297.6 ms (66.9%).
On the 8B, the Q4_K projections made up 82.7% of the SIMT capture
and 76.2% of the Tensor Core capture. The remaining Q6_K projections
made up 14.6% and 18.0%, and the attention partials 2.4% and 5.2%.
Q4_K projections are the first optimization target. The serial 1B
graph trace window caught only part of the 1,024-token prefill, so it
is not used for a total-time comparison.

In the Tensor Core traces, `resident_rope_kv` accounted for 0.38 ms
on 1B and 1.16 ms on 8B. Device copies from the first prefill kernel
onward took about 0.33 and 1.26 ms, primarily host to device. The
8B trace also captured initial model uploads outside this window.
The host waited at eight stream synchronizations during prefill
(380 ms on 1B and 2,367 ms on 8B). Those waits overlap GPU work
and cannot be added to GPU kernel time.

## Historical projection ablation

At `90ad471`, we compared the existing Tensor Core mode with the
experimental cuBLAS fast-TF32 path for Q4_K projections. Both modes
ran from the same extracted Windows candidate with ten repetitions
per case. The reference Tensor Core path remained enabled for other
quantizations such as Q6_K. Nonzero cuBLAS projection counters
confirmed execution of the intended mode.

| Model / prompt | Tensor prefill p50 | cuBLAS prefill p50 | Tensor HTTP p50 | cuBLAS HTTP p50 |
|---|---:|---:|---:|---:|
| 1B / 64 | 30.0 ms | 40.0 ms | 177.3 ms | 193.5 ms |
| 1B / 1,024 | 436.5 ms | 377.0 ms | 616.1 ms | 554.5 ms |
| 8B / 64 | 179.0 ms | 265.0 ms | 842.3 ms | 929.3 ms |
| 8B / 1,024 | 2,559.0 ms | 2,474.5 ms | 3,268.5 ms | 3,182.7 ms |

The longer case improved by 13.6% on 1B and 3.3% on 8B for prefill.
Median decode throughput on those cases changed from 402.5 to 405.1
tok/s and from 92.6 to 93.1 tok/s respectively. The short case slowed
on both models, which motivated restricting the experimental kernel
to full 128-token blocks.

The follow-up rebuilt the native DLL with that guard and ran three
repetitions per case against the same Rust binary and Tensor Core
control. The short case held its prefill median on both models. The
cuBLAS counters totalled 5,376 on 1B and 10,752 on 8B, matching the
seven timed or warmup requests at 1,024 tokens and zero cuBLAS work
at 64 tokens.

| Model / prompt | Tensor prefill p50 | cuBLAS prefill p50 | Tensor HTTP p50 | cuBLAS HTTP p50 |
|---|---:|---:|---:|---:|
| 1B / 64 | 30.0 ms | 30.0 ms | 183.8 ms | 172.4 ms |
| 1B / 1,024 | 457.0 ms | 380.0 ms | 651.4 ms | 565.6 ms |
| 8B / 64 | 184.0 ms | 184.0 ms | 854.6 ms | 859.2 ms |
| 8B / 1,024 | 2,588.0 ms | 2,497.0 ms | 3,311.3 ms | 3,207.1 ms |

At 1,024 tokens the decode medians were 383.2 versus 392.6 tok/s on
1B and 92.2 versus 91.8 tok/s on 8B. HTTP median latency is still
2.23× llama.cpp on 1B and 3.89× on 8B. These timings document the
historical cuBLAS experiment.

The 8B cuBLAS capture attributed 1,599.8 ms (60.6% of GPU kernel
time) to dequantizing Q4_K weights to F32, 406.3 ms (15.4%) to
cuBLAS GEMM and its reductions, and 481.0 ms (18.2%) to the
remaining compensated Q6_K projections. An implementation that
unpacks Q4_K within the matrix multiplication avoids the separate
F32 materialization responsible for most of this cost.

Using the difference between HTTP and prefill medians as a rough
estimate of the remaining request time leaves a prefill budget of
about 119 ms on 1B and 279 ms on 8B at the parent thresholds. On 8B,
the Q6_K projections alone exceeded that budget in the trace.
Re-profile Q6_K after improving Q4_K, then check the target against
the full request again.

## Automatic selection and correctness

On the initial extracted candidate, `RBITNET_CUDA_PREFILL=auto`
used the Tensor Core path on eligible blocks. For the 1,024-token
case its HTTP medians were 615.2 ms on 1B and 3,279.9 ms on 8B,
close to the forced Tensor Core medians of 616.1 and 3,268.5 ms.
It also preserved the 64-token prefill median to within 1 ms.

For serial, auto and the original cuBLAS candidate, both models
matched the serial greedy output and finish reason on 15-, 64-, and
1,024-token prompts. A 32-token budget, explicit stop sequence and
SSE cancellation followed by another request all passed. Automatic
selection still needs validation on hardware without TF32 Tensor
Cores before promotion.

A separate 128-token Llama 1B request used the same outputs with
auto Tensor Cores, auto with Tensor Cores forced off, paged KV,
and a tight managed CUDA budget. With caps of 797, 800 and 808
MiB the native allocator reported one refusal, the block counter
stayed at zero, and 143 resident CUDA graph replays served each
request. With a cap of 820 MiB, auto used one block and recorded
80 Tensor Core projections. This tests the managed allocator;
broader device pressure and older GPU hardware are separate cases.

Teacher-forced logits on the follow-up DLL exceeded the existing
per-logit tolerance on both models with fast TF32 cuBLAS at 128
input tokens, where the experimental path first runs. The control
using compensated Tensor Cores passed 72 positions per model,
including the 127-, 128- and 129-token boundaries. The same 72
positions passed with `NVIDIA_TF32_OVERRIDE=0` and nonzero cuBLAS
counters on both models. The HTTP greedy checks alone do not
qualify the fast TF32 variant. The override disables TF32 inside
cuBLAS. [cuBLAS compute types](https://docs.nvidia.com/cuda/archive/13.3.1/cublas/#cublascomputetype-t)

With TF32 disabled in cuBLAS, the three long-case HTTP runs gave
614.3 ms on 1B and 3,312.4 ms on 8B. The 1B decode median fell to
333.3 tok/s against the 383.2 tok/s control. The 8B HTTP median
was effectively unchanged from its 3,311.3 ms Tensor Core control.
This precision variant did not meet the parent performance criteria.

## Windows CUDA archive

The [Windows candidate](https://github.com/azerothl/Rbitnet/actions/runs/46626222167/artifacts/15476670522)
was built by CI at `90ad471`. The CI test checks the archive layout
and runs a CPU HTTP request after removing the native library.
The local candidate ran from an isolated Windows directory with a
restricted PATH and no explicit library setting. A Llama 1B request
generated tokens and recorded 53 native CUDA graph replays. With the
library removed, CPU inference on the same GGUF generated tokens and
recorded zero replays.

## Reproduce

Make a local manifest using the `models`, `rbitnet`, `llama_gpu`,
`cuda_quant_library`, `threads` and `context` fields described in
[BENCHMARKS.md](../../BENCHMARKS.md). Match the model IDs, quantization
and tokenizers above. Set `ollama_url` and `ollama_pid` when using an
isolated Ollama instance. Run the benchmark and collect optional
Nsight profiles separately from the latency samples. The harness
uses the Python packages `requests` and `psutil`.

```powershell
python scripts/benchmark_llama_cuda_prefill.py --manifest local.json --output target/llama-prefill --modes llama.cpp serial simt tensor --nsys path/to/nsys.exe --profile-modes simt tensor
```

For the numeric gate, put the candidate's CUDA runtime libraries on
`PATH`, set `RBITNET_CUDA_QUANT_LIB` to the native DLL, and set
`RBITNET_TEST_GGUF` and `RBITNET_TOKENIZER` to the corresponding
model files. Set `RBITNET_CUDA_TENSOR_TEST=1` and run
`cargo test -p bitnet-core --lib --release optional_real_tensor_prefill_teacher_forcing_matches_simt -- --nocapture --test-threads 1`.

The historical fast-TF32 cuBLAS variant is available at [the measured
revision `8068e0c`](https://github.com/azerothl/Rbitnet/tree/8068e0c).
Use that revision and `RBITNET_CUDA_TENSOR_TEST=cublas` to reproduce its
numerical rejection. The current candidate uses the compensated Tensor
Core and SIMT paths.
