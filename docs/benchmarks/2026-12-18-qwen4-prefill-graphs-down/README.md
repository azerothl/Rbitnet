# Qwen4 routed Down and prefill CUDA Graphs

Start from the [expert pipeline profile](../2026-12-18-qwen4-expert-pipeline/README.md).
Keep `RBITNET_QWEN4_CUDA_IQ_PIPELINE=1` for the Down changes.
The separate experimental `RBITNET_QWEN4_CUDA_PREFILL_GRAPHS=1` option
captures the batched feed-forward network including the router, routed
experts and shared expert. Its default is off. CUDA Graphs for single-token
generation remained enabled in all Rbitnet runs.

Down loads a contiguous 64-row region of IQ weights in aligned 16-byte
copies, keeps both 256-element blocks together, and pads the shared Q8 rows
to reduce bank conflicts. A block barrier protects the weights before reuse.
Weights without 16-byte alignment use direct MMA.

Prefill graphs are independent of KV positions and recurrent state.
Each worker caches two shapes per layer, indexed by token count parity.
The key compares the actual chunk length, workspace layout, input and
scratch pointers, weights, quantization tables and expert configuration.
Changing keys triggers recapture. Chunks below 128 and scalar FFN calls
bypass capture. Graph launch failures are never retried. Attention, DeltaNet,
dense projections and input transfers stay outside this capture.

## Local HTTP comparison

Windows RTX 4080 SUPER 16 GB, driver 610.88, CUDA 13.3 sm_89.
Unsloth Qwen4-35B-A3B UD-IQ2_XXS, same two shards, 2048 context,
F32 KV, 512-token chunk limit, temperature zero, one concurrent request,
no prefix reuse. Rbitnet hybrid used 40/40 expert layers on GPU, direct
MMA 32 and dense MMA 1. Previous DLL from d35a320. llama.cpp b13001
used `-ngl 999 -fit off -ot per_layer_token_embd=CPU -fa on -np 1 -ub 512`.

One warmup per length then seven cycles with 64 generated tokens.
Token rates divide token counts by median engine durations. HTTP is
the client median. Engines can differ in output and timing boundaries.
See [requests](pg-final.json).

| Prompt | Variant | Prefill tok/s | Generation tok/s | HTTP ms |
| ---: | --- | ---: | ---: | ---: |
| 512 | Previous | 3141.1 | 135.9 | 643.6 |
| 512 | Down | 3122.0 | 133.9 | 647.8 |
| 512 | Down + prefill graphs | 3160.5 | 135.0 | 644.9 |
| 512 | llama.cpp | 3889.5 | 120.9 | 699.3 |
| 1024 | Previous | 3346.4 | 135.0 | 793.1 |
| 1024 | Down | 3413.3 | 135.6 | 783.8 |
| 1024 | Down + prefill graphs | 3379.5 | 134.5 | 793.0 |
| 1024 | llama.cpp | 4329.8 | 119.6 | 811.8 |
| 1536 | Previous | 3428.6 | 134.5 | 937.7 |
| 1536 | Down | 3459.5 | 133.9 | 930.6 |
| 1536 | Down + prefill graphs | 3405.8 | 133.3 | 941.2 |
| 1536 | llama.cpp | 4591.9 | 118.3 | 920.3 |

Seven further 1024-token runs in reverse order yielded 3459.5 tok/s
with prefill graphs, 3424.7 with Down only and 3346.4 with the previous
DLL. The marginal graph effect changed sign. Down alone improved by
2.0% and 2.3% in the two runs at this length.

## Profiling and correctness

[Nsight Systems results](pgb-repeat.json) compare the previous DLL (epa)
with the corrected Down kernel (pgb), prefill graphs off. Across five
1024-token requests after warmup the median summed Down duration over
the two prompt chunks fell from 30.291 to 25.817 ms. Gate and Down are
subtotals of qwen4_expert_mma. The HTTP candidate (pgc) uses this same
kernel and removes the unrelated dense workspace from the graph key.

A separate [trace](pg-trace.json) of three prompt lengths with eight
generated tokens recorded 156 captures and 78 replays during warmup,
then 234 replays and zero recaptures or fallbacks during the measured
cycle. Only 39 FFNs run per chunk because the last layer advances its
cache only. This experiment measures reuse with stable shapes on one
worker. Cold capture cost and other prompt distributions may differ.

An initial Down implementation failed the digest before the barrier
was added. It was excluded from measurements. The final implementation
matched the 60-position full-vocabulary digest with prefill graphs
enabled for 128, 256 and 512-token chunk limits and disabled at 512.
The separate FP32 control passed at 512. All Rbitnet output hashes
matched across variants for each length. Both launch modes passed a
618-input, 16-output HTTP smoke test. Only sm_89 was tested.
