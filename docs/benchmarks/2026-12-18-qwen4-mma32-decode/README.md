# Qwen4 routed expert MMA and single-token generation

Use the [FlashAttention benchmark configuration](../2026-12-18-qwen4-flash-shared/README.md)
with the rebuilt CUDA DLL. Set `RBITNET_QWEN4_CUDA_MMA_TILE=32` and
`RBITNET_QWEN4_CUDA_IQ_PREPACK=0` before starting the server.
The default tile selection is unchanged. For direct MMA on both stages
with at least 256 prompt tokens in a chunk, each expert uses 32-column
tiles for groups of 17 to 32 assignments and a separate 16-column kernel
for shorter tails. The schedules reuse existing scratch. Smaller chunks
and the IQ lookup path keep 16 columns in this configuration.

## Local HTTP measurements

Windows RTX 4080 SUPER 16 GB, driver 610.88, sm_89. Both engines used the
same Unsloth Qwen4-35B-A3B UD-IQ2_XXS shards, 2048 context, F32 KV,
temperature zero, concurrency one, no prefix reuse. Rbitnet hybrid loaded
40/40 expert layers on GPU and processed the prompt as 512 + 511 + 1.
llama-server b13001 used `-ngl 999 -fit off -ot per_layer_token_embd=CPU -fa on -np 1 -ub 512`.
The previous DLL is d0c0142. Only the DLL and the tile setting vary between
Rbitnet runs. After warmup, seven runs generated 64 tokens and a separate
three runs generated 128, reversing candidate order. Rates divide the
token count by the median engine time for each phase. Wall time is the
median client duration. See [individual requests](genresults.json).

| Engine | Prompt tokens | Output tokens | Prompt tok/s | Generation tok/s | HTTP ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous 16 | 1024 | 64 | 2900.8 | 90.4 | 1071.5 |
| New 16 | 1024 | 64 | 2925.7 | 107.7 | 956.5 |
| New 32 | 1024 | 64 | 3220.1 | 107.6 | 926.0 |
| llama.cpp | 1024 | 64 | 4517.8 | 125.2 | 745.6 |
| Previous 16 | 1024 | 128 | 2934.1 | 89.5 | 1789.4 |
| New 16 | 1024 | 128 | 2959.5 | 104.9 | 1578.0 |
| New 32 | 1024 | 128 | 3200.0 | 108.5 | 1508.4 |
| llama.cpp | 1024 | 128 | 4397.4 | 126.6 | 1264.0 |

The 32-column option adds 10.1% prompt throughput over the new 16-column
build on the seven-run series. It only changes prefill. Generation rates
vary between runs. Rbitnet response hashes matched across all three builds
at each length. Cross-engine output equality is not assumed.

## Nsight Systems CUDA trace

A 64+1 warmup preceded a 1024+33 request. Each of the 31 measured
intervals runs between successive final resident_argmax markers with
grid X equal to one. Median summed GPU kernel durations in ms per token
are shown below. [Trace data](genmetrics.json) includes the old DLL (flc),
intermediate variants (ga, gb, gc) and final DLL (gd). Timings under
profiling are separate from HTTP throughput.

| Operation | Previous | New |
| --- | ---: | ---: |
| Routed Gate/Up | 1.723 | 0.517 |
| Routed Down | 0.845 | 0.382 |
| Attention partials | 0.640 | 0.425 |
| Narrow Q8 projection | 0.909 | 0.665 |
| Hyperconnection normalization | 0.610 | 0.520 |
| All kernels | 8.925 | 6.718 |
| Interval including gaps | 11.545 | 9.536 |

Gate/Up and Down apply IQ signs four bytes at a time while preserving
accumulation order. The narrow Q8 projection uses a warp per row.
The fixed-width normalization retains double precision sums. Single-token
attention also uses the 256-dimensional specialization.
In the prompt trace routed MMA took 125.425 ms over 156 launches before
and 48.922 ms for 156 wide launches plus 42.245 ms for 156 short launches
after. This is a single trace on one prompt and routing distribution.

## Correctness

The real-model qwen4_prefill_digest test matched all 60 teacher-forced
positions using the full vocabulary. MMA chunks of 128, 256 and 512 and
the 16-column control at 512 produced
`ad19341557caee7f33fae8fe60595ebe8133fc5d21f3393c7707ba0348935a5a`.
The FP32 control at 512 matched its separate reference
`09a52a3ea69b1b4974d065b3a5ab482b8d72d07c8ab0b8e17997626502767203`.
The grouped IQ CUDA versus CPU test also passed.
