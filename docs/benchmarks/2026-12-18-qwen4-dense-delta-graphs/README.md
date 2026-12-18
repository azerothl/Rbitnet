# Qwen4 dense MMA and DeltaNet prefill

## Changes

The Qwen4 one-pass 64-token Q4_K and Q6_K MMA kernels alternate between
two shared activation buffers. Each block stages the next group while
computing the current group. The barrier before consuming the current
group also protects the previous buffer from premature reuse. The other
callers retain single buffering.

For four-tap DeltaNet convolution on chunks of at least 16 tokens, each
thread computes eight consecutive outputs of one channel. The first
window reads the previous history. Later windows read the packed input.
A separate launch updates history after all readers finish. The arithmetic
order and recurrent state update are unchanged.

## Measurements

Same [CUDA Graphs configuration](../2026-12-18-qwen4-decode-graphs/README.md)
for both DLLs, with graphs enabled, direct expert MMA 32, dense MMA 1,
512-token chunks and 40/40 expert layers on GPU. The baseline is 659a7a8.
Windows RTX 4080 SUPER 16 GB, driver 610.88, CUDA 13.3 sm_89.
Both engines used the same Unsloth Qwen4-35B-A3B UD-IQ2_XXS shards,
2048 context, F32 KV, temperature zero, one concurrent request and no
prefix reuse. llama.cpp b13001 used
`-ngl 999 -fit off -ot per_layer_token_embd=CPU -fa on -np 1 -ub 512`.

Each engine ran one warmup at each length then seven cycles of the
three lengths. Each measured request generated 64 tokens. Rates use
reported token counts divided by median engine phase time. HTTP time is
the median client duration. Output text and timing boundaries may differ
between engines. See [individual requests](dd-final.json).

| Prompt | Engine | Prefill tok/s | Generation tok/s | HTTP ms |
| ---: | --- | ---: | ---: | ---: |
| 512 | Previous | 2892.7 | 136.8 | 657.1 |
| 512 | New | 2959.5 | 138.2 | 647.2 |
| 512 | llama.cpp | 3832.6 | 125.5 | 699.2 |
| 1024 | Previous | 3002.9 | 138.5 | 819.5 |
| 1024 | New | 3200.0 | 137.0 | 798.4 |
| 1024 | llama.cpp | 4466.5 | 124.3 | 771.7 |
| 1536 | Previous | 3167.0 | 137.3 | 967.0 |
| 1536 | New | 3247.4 | 137.0 | 955.5 |
| 1536 | llama.cpp | 4863.6 | 122.1 | 889.2 |

A separate seven-run 1024-token check ran the new DLL first. It reached
3292.6 tok/s versus 3029.6 for the previous DLL. The gain varies with
run order and input length. HTTP prefill includes work outside GPU kernels.

## GPU profile

Nsight Systems, five 1024-token requests after a 64-token warmup, new
then previous. Median summed kernel ms across the 512 and 511 token chunks,
excluding the final scalar token, copies and idle time. Total is the median
of per-request sums. See [repeated traces](dd-repeat.json).

| Operation | Previous ms | New ms |
| --- | ---: | ---: |
| Q4_K MMA | 20.560 | 19.953 |
| Q6_K MMA | 14.971 | 14.070 |
| Q8_0 MMA | 17.145 | 17.298 |
| Activation packing | 6.477 | 6.503 |
| Convolution including history | 8.829 | 1.131 |
| DeltaNet recurrence | 24.846 | 25.042 |
| DeltaNet RMS and sigmoid | 3.787 | 4.016 |
| Routed expert MMA | 89.290 | 89.182 |
| All kernels | 256.381 | 248.130 |

[Exploratory traces](dd-profile.json) use graph1 for the baseline, dda
for four recurrent rows per warp and 32-token Q8 tiles, ddb for 8-token
Q8 tiles and narrower Q6 tiles with Q4 double buffering, and ddc for the
selected build. Wider recurrence and both alternative Q8 widths were
slower. The final build keeps the original two rows and Q8 tile of 16.

## Validation

The real-model qwen4_prefill_digest test matched all 60 teacher-forced
positions against the previous MMA digest at 128, 256 and 512 tokens and
the separate FP32 digest at 512. The HTTP output hashes matched between
Rbitnet builds at all lengths. A local launcher smoke test returned HTTP
200 with 618 prompt and 16 output tokens. Only sm_89 was tested.
