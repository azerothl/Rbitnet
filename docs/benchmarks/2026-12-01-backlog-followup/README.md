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
