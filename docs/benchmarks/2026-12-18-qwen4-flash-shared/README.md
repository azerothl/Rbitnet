# Qwen4 grouped-query FlashAttention and shared experts

## Configuration

Use the [direct MMA 16 settings](../2026-12-18-qwen4-iq-prepack/README.md)
with the rebuilt CUDA DLL. No new environment variables are required.
The comparison uses the same server with the DLL from 381c425 and the
candidate. Local Windows sm_89 build, RTX 4080 SUPER 16 GB, driver
610.88. Both servers read the same two Unsloth Qwen4-35B-A3B UD-IQ2_XXS
shards. Rbitnet hybrid used 40/40 expert layers and 414 dense projections
on the GPU. llama.cpp b13001 used
`-ngl 999 -fit off -ot per_layer_token_embd=CPU -fa on -np 1 -ub 512`.
Both used a 2048-token context, F32 KV, temperature 0, no prefix reuse,
single request concurrency and a 512-token chunk limit. Rbitnet processes
1024 tokens as 512 + 511 + a final scalar token.

## Implementation

* For 256-dimensional heads with an integral number of groups of eight
  query heads per KV head, a 128-thread CTA handles eight queries at
  the same position. It reads a causal tile of up to 256 keys and values
  shared by the eight heads. Scores and softmax stay on chip. After the
  first 256 positions the existing split-KV merge combines per-tile
  maxima, denominators and numerators in FP32. Earlier positions still
  divide probabilities before the value product. Segments with fewer
  than 16 queries and other head layouts use the previous paths.
* In the MMQ path for 2048-wide layers with a 512-wide shared expert,
  one warp processes eight tokens and four Q8_0 weight rows. Two pairs
  of gate/up rows or four adjacent down rows reuse each activation.
  A warp shuffle tree preserves the previous reduction order. The
  final short tile reads valid inputs and masks inactive writes.
* The existing attention and FFN scratch layouts remain unchanged.
  No additional persistent model buffers are required.

## GPU profiling

Nsight Systems CUDA activity, three 1024-token prompts with one generated
token after warm-up, 650 ms separation, 100 ms GPU idle gap threshold.
Each column is a median of per-request sums in ms. Attention includes
dense, split, fallback and merge kernels, excluding projections and
output gating. Shared includes the two batched projections. The baseline
trace comes from the earlier [dense and DeltaNet run](../2026-12-18-qwen4-dense-delta/README.md).
The HTTP baseline below was measured again.

| Trial | Attention | Shared expert | Routed MMA | All kernels |
| --- | ---: | ---: | ---: | ---: |
| dxd, 381c425 | 35.55 | 40.05 | 120.90 | 344.03 |
| fla, four query heads, two rows x eight tokens | 14.64 | 26.44 | 121.10 | 309.26 |
| flb, eight heads, two rows x sixteen tokens | 10.22 | 30.04 | 120.44 | 305.03 |
| flc, eight heads, four rows x eight tokens | 9.99 | 19.14 | 119.69 | 295.28 |

[Per-request CUDA kernel times, counts and transfers](flmetrics.json)

## HTTP results

Median of seven 1024-token prompts with 64 generated tokens after
a 1024-token warm-up. Prefill and decode use engine-specific timers.
Wall time includes HTTP. The engines may generate different text.

| Engine | Prefill tok/s | Decode tok/s | HTTP wall ms |
| --- | ---: | ---: | ---: |
| 381c425 | 2579.3 | 90.3 | 1115.2 |
| Candidate | 2917.4 | 90.5 | 1065.5 |
| llama.cpp | 4582.8 | 125.5 | 736.2 |

The candidate took 349–352 ms for prefill versus 394–399 ms before.
A separate sweep reversed the Rbitnet order and used a short warm-up,
three repetitions per length and 64 generated tokens. Median prefill
rates in tokens/s follow.

| Input | 381c425 | Candidate | llama.cpp |
| ---: | ---: | ---: | ---: |
| 64 | 941.2 | 955.2 | 901.8 |
| 512 | 2509.8 | 2723.4 | 4057.7 |
| 1024 | 2566.4 | 2909.1 | 4666.6 |
| 1536 | 2513.9 | 2965.3 | 4954.2 |

[Per-request timings, memory readings and hashes](flresults.json)

## Validation

Each variant matched the 60-position full-vocabulary digest at chunk
limits 256 and 512 before profiling. The final build also matched at
128. Direct MMA SHA-256 was
`ad19341557caee7f33fae8fe60595ebe8133fc5d21f3393c7707ba0348935a5a`.
The FP32 activation profile matched its reference at 512
(`09a52a3ea69b1b4974d065b3a5ab482b8d72d07c8ab0b8e17997626502767203`).
All 19 candidate completions matched the previous Rbitnet output for
their respective prompt.
