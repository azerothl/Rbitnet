# Qwen4 single-token CUDA Graphs

Use the [MMA 32 configuration](../2026-12-18-qwen4-mma32-decode/README.md)
and set `RBITNET_QWEN4_CUDA_GRAPHS=1` before server startup. The default is off.
Set `RBITNET_QWEN4_TRACE_GRAPHS=1` for diagnostic capture, replay and fallback
messages. Leave the trace variable unset during throughput tests.

The graph contains all resident layers and the output head. Each call uploads
the residual and position before launch and downloads the logits or selected
token afterwards. The first 256 positions use ordinary launches because the
dense attention shared memory size varies. Split attention uses one grid
per 256 positions. Two slots per worker bound the cache. Context identifiers,
device scratch addresses, projection descriptors, head mode and grid must
match before replay. A failed capture or instantiation falls back to ordinary
launches. A failed launch invalidates the sequence through the stack error
path to prevent advancing recurrent state twice.

## HTTP results

Windows, RTX 4080 SUPER 16 GB, driver 610.88, CUDA 13.3 sm_89.
Same Rbitnet server and DLL with graphs off and on, hybrid, 40/40 expert
layers on GPU. Same Unsloth Qwen4-35B-A3B UD-IQ2_XXS shards and 1024-token
prompt. Rbitnet used 512 + 511 + 1. llama.cpp b13001 used
`-ngl 999 -fit off -ot per_layer_token_embd=CPU -fa on -np 1 -ub 512`.
Both used F32 KV, 2048 context, concurrency one, temperature zero and
no prefix reuse. Each server warmed up with 1024 + 8. The 64-token series
uses seven repetitions, the other two use three each. Throughput divides
the reported token count by the median engine phase time. HTTP duration
is the median client measurement. Engine timing boundaries and generated
text can differ. The measurements include graph construction during requests.

| Output tokens | Engine | Prompt tok/s | Generation tok/s | HTTP ms |
| ---: | --- | ---: | ---: | ---: |
| 64 | Graphs off | 3210.0 | 108.3 | 917.3 |
| 64 | Graphs on | 3230.3 | 140.4 | 782.7 |
| 64 | llama.cpp | 4326.3 | 122.4 | 764.4 |
| 128 | Graphs off | 3170.3 | 104.3 | 1559.7 |
| 128 | Graphs on | 3250.8 | 140.0 | 1238.3 |
| 128 | llama.cpp | 4061.9 | 124.5 | 1290.4 |
| 320 | Graphs off | 3220.1 | 107.7 | 3299.0 |
| 320 | Graphs on | 3131.5 | 138.2 | 2660.1 |
| 320 | llama.cpp | 4248.7 | 124.4 | 2816.1 |

[Per-request data](graph-results.json) includes a separate 258-token diagnostic
run. Including the eight-token warmup, tracing recorded five successful
captures and 261 replays with no fallback. The main request captured
logits at position 1023, greedy selection at 1024 and a new grid at 1280.
All Rbitnet output hashes agreed at each length across graph modes.
The 64 and 128 token hashes also matched the earlier MMA 32 DLL.

The ignored real-model test `qwen4_prefill_digest` with graphs enabled
matched the previous full-vocabulary digest at 60 teacher-forced positions
for both MMA chunk sizes 256 and 512 and the separate FP32 reference at 512.
The throughput experiment covers one model, GPU and prompt. It does not
establish a benefit for short contexts or concurrent requests.
