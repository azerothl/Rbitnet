# Qwen4 35B A3B CUDA prefill profile

Windows x64, Ryzen 7 9800X3D, RTX 4080 SUPER 16 GB, driver 610.88.
Unsloth UD-IQ2_XXS, llama.cpp b13001 and Rbitnet mode 110 from
[the Tensor Core experiment](../2026-12-18-qwen4-tensor/README.md).
The baseline DLL is from ac70188. Both DLLs target sm_89 and use the same
Rust server. The [fixture, prompts and HTTP flags](../2026-12-18-qwen4-prefill/README.md)
are unchanged. [Results](results.json) contain hashes and all measured samples.

## Nsight Systems 2026.1.3

Launch each server separately with the following prefix, setting a
different output stem per server and waiting for readiness before warmup.

```text
nsys profile --trace=cuda --sample=none --cpuctxsw=none --duration=23 --export=sqlite -o STEM
```

Request one output token on the 64-token warmup, then one output token
on each of three 1024-token prompts. Wait 650 ms before each request.
No prefix cache reuse. Use the last three kernel bursts separated by
over 100 ms. Count copies starting within the burst plus 200 ms on
each side to include uploads before the first kernel. Loading is excluded.
Copy values are [calls, bytes, GPU milliseconds]. Kernel times sum GPU
durations per request, then take the median. Independent medians do
not add exactly. GPU time excludes host work and launch gaps.

| GPU operation, ms | Before | After |
| --- | ---: | ---: |
| Routed IQ gate/up and down | 317.83 | 302.94 |
| Shared Q8 gate/up and down | 70.49 | 45.01 |
| Router score computation | 26.73 | 11.92 |
| DeltaNet recurrence including gate preparation | 53.58 | 36.40 |
| Causal convolution | 10.32 | 9.50 |
| Dense Q8_0 MMA | 73.48 | 72.73 |
| Attention partials | 36.57 | 36.34 |
| All GPU kernels | 727.62 | 658.34 |
| Explicit copies | 2.88 | 2.85 |

After tuning, 44.11 MiB H2D, 1.30 MiB D2H and 582.38 MiB D2D took
1.87, 0.06 and 0.91 ms respectively. This excludes implicit memory
traffic inside kernels and CPU synchronization. Copy elimination alone
cannot account for most of the gap.

The llama.cpp trace spent 63.14 ms in IQ mul_mat_q (types 16, 17,
18 and 22), 9.41 ms in gdn_single and 155.12 ms in all GPU kernels.
These are approximate counterparts with different batching and fusion.
The largest remaining target is routed IQ multiplication. Compare
per-expert occupancy, weight decoding and memory traffic before
changing precision. Attention partials are another candidate.

## Changes and checks

* Limit routed dot loop unrolling to two blocks. Process four tokens
  with one weight row in the router and shared expert, preserving the
  original per-token accumulation order.
* Precompute decay and sigmoid once per head and token in packed
  scratch for 128-wide DeltaNet heads with at least 16 tokens.
* Use one warp per block for narrow dense Q8_0 projections and unroll
  four groups. The trace shows no substantial isolated Q8_0 gain.
* Full-vocabulary SHA-256 at 60 fixed-history positions matched the
  respective pre-change hashes in both modes 110 and 000. This checks
  preservation of each mode, not equivalence between modes.

## Separate HTTP comparison without tracing

One warmup, three repetitions per input. Synthetic order before, after,
llama.cpp. Chat order after, before, llama.cpp. One request at a time,
2048 context, no MTP, greedy. The CUDA test executable was compiled
during the sweep and run separately. Treat small differences as noise.

| Input | Output | Engine | Prefill ms | Input tok/s | Decode tok/s | HTTP ms |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 64 | 64 | Before | 76.0 | 842.1 | 86.6 | 823.8 |
| 64 | 64 | After | 74.0 | 864.9 | 89.0 | 798.8 |
| 64 | 64 | llama.cpp | 78.0 | 820.6 | 127.9 | 619.1 |
| 512 | 64 | Before | 398.0 | 1286.4 | 88.3 | 1135.8 |
| 512 | 64 | After | 356.0 | 1438.2 | 89.4 | 1087.6 |
| 512 | 64 | llama.cpp | 136.1 | 3762.2 | 124.8 | 678.5 |
| 1024 | 64 | Before | 785.0 | 1304.5 | 88.8 | 1519.4 |
| 1024 | 64 | After | 702.0 | 1458.7 | 87.6 | 1445.9 |
| 1024 | 64 | llama.cpp | 236.8 | 4323.4 | 122.3 | 762.6 |
| 420 | 128 | Before | 354.0 | 1186.4 | 83.3 | 1899.8 |
| 420 | 128 | After | 310.0 | 1354.8 | 86.3 | 1818.3 |
| 420 | 128 | llama.cpp | 123.3 | 3405.3 | 122.9 | 1201.0 |
| 414 | 128 | Before | 346.0 | 1196.5 | 85.2 | 1856.3 |
| 414 | 128 | After | 308.0 | 1344.2 | 86.3 | 1798.8 |
| 414 | 128 | llama.cpp | 119.8 | 3456.5 | 123.3 | 1192.2 |
| 470 | 128 | Before | 380.0 | 1236.8 | 84.2 | 1916.3 |
| 470 | 128 | After | 337.0 | 1394.7 | 85.2 | 1848.1 |
| 470 | 128 | llama.cpp | 131.0 | 3587.5 | 123.2 | 1199.9 |

The 1024-token median improved by 11.8% in throughput. Across nine
chat requests the median prefill fell from 354 to 310 ms, compared
with 123.52 ms for llama.cpp. All 18 Rbitnet response texts matched
the baseline byte for byte. All 24 standalone CUDA checks passed.
The core suite passed 287 tests with seven ignored.
