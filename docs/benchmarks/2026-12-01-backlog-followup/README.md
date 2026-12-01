# Rbitnet backlog follow-up, 1 December 2026

The measurements use a Windows 11 release build of `7050751` on a Ryzen 7
9800X3D with 16 Rayon workers. Its Git tree matches `da9112d` on `main`.
All requests used a single local HTTP client and greedy decoding. Each server
process ran a warmup. The receipts include the exact prompt texts, binary,
model and tokenizer hashes, samples, token counts and output hashes.

## BitNet prefix reuse and eviction

The [BitNet receipt](bitnet-prefix.json) covers the official Microsoft
I2_S GGUF with two radix leaves and two execution snapshots. The prompt pair
from #208 shares the long prefix and has different suffixes. The second
prompt took 4,546 ms with reuse disabled and 113 ms with a cache hit.
Three repeats of the same long prompt took a median of 4,407 ms with reuse
disabled and 31 ms with warm reuse. All JSON and SSE outputs and token counts
matched, including the request after cancellation.

After two unrelated prefixes, the previously warm prompt missed on both
eviction cycles and hit again on its immediate repeat. Working set was
3.49–3.51 GB through the churn. These observations apply to this bounded
BitNet workload. The working set includes the whole process.

## Q4_K activation quantization and worker-band timing

The [Llama receipt](llama-q4k.json) uses Llama 3.2 1B Instruct Q4_K_M.
The primary comparison alternated baseline, Q8_K, Q8_K and baseline
processes, with two repetitions per prompt in each process. The profiler
and direct band writes were separate three-repetition runs.

| Variant | 86-token prefill | 86-token decode | 405-token prefill | 405-token decode |
|---|---:|---:|---:|---:|
| Baseline | 1,267 ms | 581.5 ms | 5,878 ms | 1,020 ms |
| Q8_K activations | 1,187.5 ms | 904 ms | 5,879 ms | 951.5 ms |
| Pool timing enabled | 1,312 ms | 588 ms | 5,645 ms | 1,006 ms |
| Direct writes to output bands | 1,123 ms | 528 ms | 5,723 ms | 1,065 ms |

On the long prompt, both paths generated the same 32 tokens, and Q8_K
improved median decode throughput by 7.2%. On the short prompt the baseline
stopped at 18 tokens while Q8_K produced different text and ran to the
32-token limit. The parity requirement of #202 therefore fails. The
experimental option stays off by default.

The #203 counters recorded median times outside the earliest-to-latest
worker interval of 65.4 ms and 118.3 ms for the short and long requests.
This aggregates dispatch and return costs and includes any profiled
projection during prefill. It cannot attribute the time to worker wakeups,
barriers, CPU contention or copies. Direct band writes preserved the outputs
and were 4.4% slower at decoding the long prompt. These runs do not establish
an improvement from a new wait policy.

## BitNet decode and batched CUDA prefill

The [CPU/CUDA receipt](bitnet-cpu-cuda.json) uses the same server binary,
NVIDIA RTX 4080 SUPER, driver 610.88, 6,144 MiB offload limit and the native
DLL built from the same CUDA sources. GPU utilization outside the run was
16–18% with about 2.6 GiB in use. These are the calibrated 61- and 381-token
prompts from #195, whereas the older #197/#198 tests used 70 and 390 tokens.
Each cell is the median of three requests after one warmup, with 32 greedy
tokens per request.

| Variant | Short prefill | Short decode | Long prefill | Long decode | Long GPU GEMV calls |
|---|---:|---:|---:|---:|---:|
| CPU AVX2 | 633 ms | 987 ms | 21,558 ms | 9,978 ms | 0 |
| CPU AVX-512 | 778 ms | 1,259 ms | 4,890 ms | 1,071 ms | 0 |
| CUDA packed I2_S | 936 ms | 797 ms | 7,371 ms | 1,417 ms | 86,520 |
| CUDA packed I2_S batch | 398 ms | 786 ms | 3,261 ms | 1,132 ms | 6,510 |

All variants returned the same text and token counts on each prompt. The
CPU AVX2 long-prompt results were highly dispersed (4,476–35,804 ms
prefill). They do not establish the targeted CPU speedup in #195. AVX-512
decoded the short prompt at 25.42 tok/s. The packed CUDA path reached 40.15
tok/s and issued 19,320 native I2_S GEMVs on that short prompt.

Batched CUDA preserved parity and reduced the long prefill by 2.26× and
the number of GEMVs by 13.29× in this session. The number of bytes
transferred was unchanged between packed variants. The exact older
prompt protocol and idle GPU condition still require validation.

The [eight-turn CPU receipt](bitnet-eight-turn.json) records prefix reuse
with a 4,096-token capacity. The first seven conversation turns stayed
above 20 tok/s. The last fell to 2.23 tok/s at 1,786 prompt tokens. The
last agent step reached 23.33 tok/s with 1,304 ms of prefill, but the
first two steps fell below the harness threshold. This does not satisfy #188.

## Qwen3.5 native MTP assets

The [GGUF header inventory](qwen35-gguf-mtp-inventory.json) comes from the
first 16 MiB of each candidate file at `8d43d97`. The two files report
`qwen35`, width 2,560 and EOS 248046. The serialized token and merge
arrays match byte for byte. The main GGUF has 32 blocks and 426 tensors.
The separate Q4_0 head declares one NextN layer and has 17 tensors, with
its NextN projection shaped 5120 × 2560 at block 32. These observations
validate asset layout and tokenizer compatibility for #200. Execution
and candidate verification still require the native path.
