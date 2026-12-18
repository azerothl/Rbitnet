# Qwen4 35B A3B routed MMQ with a 512-token chunk limit

Windows, RTX 4080 SUPER 16 GB, driver 610.88, CUDA sm_89,
Unsloth Qwen4-35B-A3B UD-IQ2_XXS, same two GGUF shards and tokenizer.
Use the [wide prefill settings](../2026-12-18-qwen4-wide/README.md)
with the following additional process setting.

```powershell
$env:RBITNET_QWEN4_CUDA_MMQ_TILE = '16'
```

The default remains 8. This opt-in requires both routed DP4A projections,
the default grouped layout and at least 256 resident tokens. Short chunks,
single-stage MMQ and the expert MMA path keep their existing layout.
The tile width counts assignments to one expert, independent of the prompt
batch limit. The schedule uses 16-bit indices within a chunk of at most
4096 assignments. The warp reduction preserves the order of sums for each token.

## Nsight Systems 2026.1.3

Median GPU kernel time in ms across three 1024-token prompts with one
generated token, separate from the HTTP throughput runs. CUDA tracing only.
Requests separated by 650 ms, split on GPU idle gaps over 100 ms.
Each column uses its own median. The IQ comparison includes llama.cpp
mul_mat_q types 16, 17, 18 and 22 only. Fusion, packing and reduction
boundaries differ, so use HTTP to compare complete engines.

| Trial | Gate/up | Down | Combined MMQ | Schedule |
| --- | ---: | ---: | ---: | ---: |
| wide, 8/8 at a06b512 | 83.44 | 88.30 | 171.74 | 1.10 |
| mm16, 16/16 | 77.00 | 91.02 | 168.00 | 1.40 |
| mm16b, 16/16 with reduced unrolling and four resident CTAs targeted | 89.71 | 98.42 | 186.96 | 1.65 |
| mm16c, 16/8 | 81.41 | 85.15 | 166.56 | 2.58 |
| llama.cpp b13001 IQ | | | 65.71 | |

Gate/up uses up to 168 registers per thread at 16 columns versus 96 at 8.
Limiting the kernel to 128 registers and reducing unrolling slowed it down.
The mixed version rebuilds the schedule before down. Its additional scheduling
cost consumes part of the MMQ savings. Other baseline kernels include dense
Q4_K and Q6_K (46.93 and 25.69 ms), attention partials (41.71 ms)
and the recurrent DeltaNet block (38.71 ms).

## HTTP

Context 2048, F32 KV, single request, no prefix reuse, temperature 0,
64 generated tokens. Rbitnet hybrid used 40/40 expert layers and 414 dense
projections on GPU. llama-server used -ngl 999 -fit off -ot per_layer_token_embd=CPU
-fa on -np 1. Input length 1024 ran as 512 + 511 + one scalar token on
Rbitnet. Throughput uses the respective engine counters. Wall time includes HTTP.

First sweep, median prefill tokens/s over three runs after a short warm-up.

| Input | wide | mm16 | mm16b | mm16c | llama.cpp |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 928 | 889 | 853 | 901 | 851 |
| 512 | 1918 | 1925 | 1896 | 2008 | 3204 |
| 1024 | 1896 | 1921 | 1918 | 2024 | 4207 |
| 1536 | 1908 | 1910 | 1885 | 1967 | 4543 |

All three variants matched the 8-column full-vocabulary digest across
60 teacher-forced positions at both 256 and 512 chunk limits
(`f870264f44670e4cefbcc203103c047e8529c0b5f04c4f577c3ac05a95691a59`).
All 12 output hashes per variant matched Rbitnet's baseline in the sweep.
This checks parity within the quantized profile. The two engines produced
different completions on the longer prompts.

Confirmation after a 1024-token warm-up, median of seven runs with
1024 input tokens. llama.cpp used explicit -ub 512. The 16/8 variant
is retained as an opt-in. The gain is small and may vary with GPU load.
Decode code is unchanged.

| Trial | Prefill tok/s | Decode tok/s | Wall ms |
| --- | ---: | ---: | ---: |
| wide | 1980.7 | 85.0 | 1279.2 |
| mm16 | 1988.3 | 85.7 | 1268.3 |
| mm16c | 2027.7 | 87.1 | 1251.4 |
| llama.cpp | 4336.3 | 120.4 | 772.1 |

[HTTP sweep](mmresults.json) · [Confirmation](mmconfirm.json) · [Nsight kernel sums per request](mmmetrics.json)
