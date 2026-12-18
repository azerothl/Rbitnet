# Qwen4 hyperconnection, router and shared expert fusion

Use the [previous Down configuration](../2026-12-18-qwen4-prefill-graphs-down/README.md)
with the rebuilt DLL. No new environment variables are needed. The test
used direct MMA 32, dense MMA 1, the IQ pipeline and decode CUDA Graphs.
Prefill graphs were disabled for measurements.

## Changes

* For the 260 by 8192 Q8_0 hyperconnection projection with four streams
  and at least 128 tokens, normalization also packs symmetric Q8 activations
  in MMA lane order. A warp computes a 16 by 16 tile, applies SiLU to the
  compact output and writes injection coefficients directly. The last
  input is duplicated only in packed scratch for partial tiles. Small
  batches and two-pass refinement keep the original projection.
* The F32 router reuses four rows and eight tokens per warp. Each lane
  visits the original columns and the reduction keeps the original tree.
* Shared Down stages its results in block-local storage. Threads combine
  the routed contributions in slot order before adding the weighted shared
  result. This removes a separate reduction and an intermediate global write.
  A further experiment applying the result directly to the four residual
  streams slowed the combined operation and was discarded.

## Nsight Systems

Median GPU kernel durations in ms across five 1024-token requests after
warmup. The window covers chunks of 512 and 511 tokens and ends before
the scalar token. It excludes transfers and gaps. Each row is a separate
median. [Profile data](hfd-repeat.json) includes subtotals.

| Operation | Previous | New |
| --- | ---: | ---: |
| Hyperconnection normalization, Q8 packing, narrow projection and activation | 26.311 | 20.640 |
| Router scores | 10.155 | 4.706 |
| Shared expert plus routed reduction | 22.652 | 21.701 |
| All GPU kernels | 230.722 | 218.528 |
| Kernel launches | 3219 | 2825 |

## HTTP comparison

Windows RTX 4080 SUPER 16 GB, driver 610.88, CUDA 13.3 sm_89.
Unsloth Qwen4-35B-A3B UD-IQ2_XXS, same two shards, 2048 context,
F32 KV, 512-token chunk limit, temperature zero, one concurrent request,
no prefix reuse. Rbitnet hybrid used 40/40 expert layers on GPU. Previous
DLL from df0e470. llama.cpp b13001 used
`-ngl 999 -fit off -ot per_layer_token_embd=CPU -fa on -np 1 -ub 512`.

One warmup per length then seven cycles with 64 generated tokens.
Token rates divide token counts by median engine durations. HTTP is
the client median. Engine timing boundaries and outputs can differ.
See [individual measurements](hf-final.json).

| Prompt | Variant | Prefill tok/s | Generation tok/s | HTTP ms |
| ---: | --- | ---: | ---: | ---: |
| 512 | Previous | 3261.1 | 137.6 | 630.1 |
| 512 | Fused | 3390.7 | 137.6 | 623.8 |
| 512 | llama.cpp | 4096.8 | 124.8 | 678.0 |
| 1024 | Previous | 3494.9 | 137.9 | 767.8 |
| 1024 | Fused | 3631.2 | 138.2 | 755.6 |
| 1024 | llama.cpp | 4619.3 | 123.9 | 769.6 |
| 1536 | Previous | 3563.8 | 137.3 | 908.6 |
| 1536 | Fused | 3692.3 | 137.3 | 895.4 |
| 1536 | llama.cpp | 4928.9 | 122.1 | 878.6 |

A second seven-run check at 1024 tokens in reverse order measured
3644.1 tok/s for the fused DLL versus 3471.2 for the previous DLL.
These changes target prompt processing. Decode rates varied little.

## Validation

The 60-position full-vocabulary digest matched the previous MMA result
at 128, 256 and 512 token chunk limits. The FP32 control matched its
separate reference at 512. All eight Qwen4 tests including the native
hyperconnection and real model tests passed with prefill graphs enabled.
Rbitnet response hashes agreed at each length across DLLs. A Windows
launcher smoke test returned HTTP 200 for 618 input and 16 output tokens.
Only sm_89 was tested.
