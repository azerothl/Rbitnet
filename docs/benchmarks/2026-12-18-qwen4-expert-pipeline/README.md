# Qwen4 routed expert double buffering

Use the [previous dense and DeltaNet settings](../2026-12-18-qwen4-dense-delta-graphs/README.md)
and set `RBITNET_QWEN4_CUDA_IQ_PIPELINE=1` before server startup.
The option defaults to off. It targets direct expert MMA with 16 and
32 token tiles on SM80 or later. Prepacked lookups and weight addresses
without four-byte alignment retain their existing paths.

Two shared buffers alternate between asynchronous copies of compressed
IQ weights plus routed Q8 activations and computation by four warps.
Alternating IQ block starts use the neighboring halfword within each
aligned pair of blocks. The last block reads its extra halfword from
the preceding block. No additional persistent model weights are required.

## HTTP runs

Windows RTX 4080 SUPER 16 GB, driver 610.88, CUDA 13.3 sm_89.
Same Unsloth Qwen4-35B-A3B UD-IQ2_XXS shards, 2048 context, F32 KV,
temperature zero, concurrency one and no prefix reuse. Rbitnet used
hybrid with 40/40 expert layers on GPU, direct MMA 32, dense MMA 1,
CUDA Graphs enabled and 512-token chunks. Previous DLL from aa014cd.
llama.cpp b13001 used
`-ngl 999 -fit off -ot per_layer_token_embd=CPU -fa on -np 1 -ub 512`.

Each engine warmed up at each length then completed seven cycles with
64 generated tokens per request. Rates divide reported token counts by
the median phase times. Wall time is the client median. Engine timing
boundaries and generated text may differ between engines.
See [individual requests](ep-final.json).

| Prompt | Engine | Prefill tok/s | Generation tok/s | HTTP ms |
| ---: | --- | ---: | ---: | ---: |
| 512 | Previous | 3011.8 | 137.0 | 641.3 |
| 512 | Pipeline | 3261.1 | 140.0 | 623.5 |
| 512 | llama.cpp | 3795.5 | 126.2 | 688.0 |
| 1024 | Previous | 3220.1 | 137.6 | 794.5 |
| 1024 | Pipeline | 3447.8 | 138.8 | 766.1 |
| 1024 | llama.cpp | 4516.0 | 123.9 | 783.3 |
| 1536 | Previous | 3213.4 | 135.0 | 953.5 |
| 1536 | Pipeline | 3506.8 | 138.2 | 909.0 |
| 1536 | llama.cpp | 4776.7 | 124.5 | 885.8 |

A separate seven-run check at 1024 prompt tokens ran the new DLL first.
It reached 3494.9 tok/s versus 3282.1 for the previous DLL. The pipeline
only changes prefill. Generation fluctuates between runs.

## CUDA profile and validation

[Nsight Systems traces](epa-repeat.json) compare the same DLL with
the flag off and on. Median summed GPU kernel ms over five 1024-token
requests after warmup, covering the 512 and 511 token chunks, excluding
the final scalar token. Each median is independent. Gate and Down are
subtotals of qwen4_expert_mma. The trace includes IQ types 16, 17, 18 and 22.

| Operation | Off | On |
| --- | ---: | ---: |
| Gate/Up | 58.286 | 44.591 |
| Down | 30.904 | 28.960 |
| All routed MMA | 90.054 | 73.244 |
| All kernels | 248.106 | 232.219 |

The real-model qwen4_prefill_digest test matched the reference over 60
teacher-forced positions at chunk limits 128, 256 and 512. The 512-token
FP32 control passed its separate digest. Rbitnet output hashes agreed
at all tested prompt lengths. A launcher smoke test returned HTTP 200
for 618 input and 16 output tokens. Only sm_89 was tested.

## Rejected DeltaNet experiment

A separate prototype used TF32 WMMA to project the incoming recurrent
state and compute intra-block key/query products for eight tokens.
It propagated corrections within the block before writing the updated
state. With the pipeline enabled and the same 512-token chunk limit,
all 60 top choices matched but only 6 full logit vectors were identical.
Across 60 x 248320 finite values the mean absolute difference was 0.2369
and the maximum was 5.8736. The prototype failed the exact digest check.
It was excluded from the runtime and all performance results above.
