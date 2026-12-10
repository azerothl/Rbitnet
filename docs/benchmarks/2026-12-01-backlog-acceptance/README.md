# Rbitnet backlog acceptance retests, 1 December 2026

Rbitnet measurements used Windows 11, a Ryzen 7 9800X3D and an RTX 4080
SUPER (16,376 MiB, driver 610.88). Unless specified, the executable is an
unmodified build of `24c590f6a13811fcf0f27d7cf5ce121cf8d47215`.
The [measurement table](measurements.csv) lists request timings, token counts,
transfer counters and recorded parity results. There was one HTTP client,
with a warmup on each run and temperature 0 unless otherwise stated.

## CUDA prefill and I2_S decode (#197, #198)

The first and second runs (`cuda` and `cuda-confirm` in the table) used
the original 70- and 390-token prompts, 32 generated tokens, and three
repetitions per mode. The server used a 6,144 MiB offload limit. GPU
utilization before a CUDA run ranged from 2% to 38% across the two runs.
No run started after three consecutive readings at or below 2%.

| CUDA mode, 390-token prompt | Prefill | Decode | GPU GEMV calls | Sent / received (bytes) |
|---|---:|---:|---:|---:|
| Historical dense control (#198) | 17,801 ms | about 1,984 ms | 67,781 | 862,639,104 / 882,469,888 |
| Current dense control | 10,073 ms | 1,245 ms | 67,781 | 862,639,104 / 882,469,888 |
| Current dense, batched | 3,886 ms | 1,688 ms | 4,991 | 1,661,758,464 / 1,699,959,808 |
| Packed I2_S, first run | 8,713 ms | 1,653 ms | 88,410 | 281,295,360 / 1,151,047,680 |
| Packed I2_S, batched, first run | 3,924 ms | 1,618 ms | 6,510 | 281,950,560 / 1,151,047,680 |
| Packed I2_S, second run | 9,596 ms | 1,471 ms | 88,410 | 281,295,360 / 1,151,047,680 |
| Packed I2_S, batched, second run | 4,177 ms | 1,431 ms | 6,510 | 281,950,560 / 1,151,047,680 |

Every mode produced identical greedy text and generated 32 tokens, like
the CPU control on the same prompt. Batched packed I2_S meets the #198
target against the original CUDA control and against both packed controls.
Prefill improved by 2.22×
and 2.30× in the paired runs, GEMVs fell 13.58× and neither pair showed a
decode regression. Transfers held steady within 0.3%. The dense batch also
reduced launches and prefill time. It moved nearly twice as many bytes
and the measured decode was 35.6% slower than the current dense control
in a different GPU activity window. The results support keeping the
batch opt-in. Dense defaults need a same-session, idle-GPU comparison.

Standalone packed I2_S issued 21,210 native GEMVs on the 70-token prompt.
It reached 22.71 and 37.78 tok/s across the two runs. The difference and
the background GPU activity leave the #197 idle-GPU criterion open.
A separate 45-second observation ranged
from 2% to 12% utilization, with no three consecutive readings at or
below 2%. No additional CUDA run was started in that window.

## CPU I2_S prefill and decode (#195, #196)

The CPU prefill retest alternated the build before
#217 and the current build in ABBA order, with two repetitions on the
61- and 381-token prompts. For 381 tokens the pooled medians were 6,058.5
and 5,239.5 ms respectively (1.16×). Four batch workers raised the median to
6,798 ms and eight gave 5,251 ms. All output hashes and token counts
matched. The 2× target for prefill remains open.

The 70-token CPU retest gives 30.51 tok/s with the
default AVX2 kernel and four workers. Two and eight workers give 26.67 and
23.53 tok/s. The AVX-512 option gave 29.22 tok/s in that run. The later
VNNI experiment improved the older optional AVX-512
median from 1,041 to 1,005.5 ms, matching the AVX2 control at 1,005 ms (31.84
tok/s). Outputs and token counts matched. The specialized path has not
demonstrated an improvement over AVX2 on this machine.

## Q4_K worker scheduling (#203)

The worker-count sweep used Llama 3.2 1B Instruct
Q4_K_M with the same 86- and 405-token prompts as the
[phase profiling](../2026-12-01-backlog-followup/q4k-pool-phases.json).
Long-prompt results were as follows.

| Mode | Prefill | Decode |
|---|---:|---:|
| Existing pool, 16 workers | 5,117 ms | 1,027 ms |
| Existing pool, 8 workers | 7,045 ms | 979 ms |
| Existing pool, 4 workers | 10,396 ms | 1,453 ms |
| Direct output writes, 16 workers | 6,685 ms | 1,106 ms |
| Direct output writes, 8 workers | 6,430 ms | 981 ms |

Outputs and token counts matched. Reducing the pool to eight workers
improved decode throughput by 4.9%, with a 37.7% prefill penalty.

A second experiment assigned one row band
to each worker through Rayon's `broadcast` API. It held worker count,
row kernel and result assembly fixed. The ABBA run pooled four measured
requests per mode, with a warmup on each process. The short decode median
went from 572 to 542 ms, a 5.5% increase in throughput. The long median
went from 913.5 to 942.5 ms, a 3.1% decrease in throughput. Prefill changed
from 1,099 to 1,090 ms and from 5,074.5 to 4,973.5 ms respectively. Text
and token counts matched. The unprofiled samples are in the table.

In two profiled long requests per mode, dispatch went from 46.7 to
61.5 ms, and pool return went from 60.0 to 23.7 ms. Shorter return did
not yield a repeatable decode gain across the workload. The current
pool remains in use. The Ryzen 7 9800X3D has no P/E split to assess.

## Official BitNet I2_S over HTTP (#188)

The conversation test repeated the eight-turn and agent workloads in two
server processes with prefix reuse
enabled. The 61-token prompt generated 32 tokens at 33.54 and 30.05 tok/s.
Across all conversation turns, decode stayed between 24.35 and 32.62 tok/s.
Turn eight reached 1,786 prompt tokens at 28.65 and 25.81 tok/s, 11.4% and
19.0% below turn one respectively. At the eighth agent step, prefill took
1,044 and 1,092 ms and decode reached 31.30 and 29.70 tok/s.

The default chat endpoints of Rbitnet with the official I2_S and llama.cpp
with the TQ2_0 conversion produced different text on all compared requests.
The resulting prompt counts differed too. The first long turn was 196
tokens in Rbitnet and 214 in llama.cpp. With the same rendered input,
the 58-token short
case matched exactly. Conversation turns 1 and 8 still diverged with
214 and 1,779 prompt tokens respectively in both engines. The throughput
thresholds pass and the text parity criterion remains open.

## Speculative decoding reference (#199, #200)

The first reference measurement is from llama.cpp
b11429 (`d81235049`) on the same GPU. Each prompt had one warmup and three
greedy requests of 64 tokens at seed 42. The [target Qwen3.5-4B Q4_K_M and
official Q4_0 MTP head](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/tree/8d43d97)
had SHA-256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`
and `ed8be990c89a87df4bfa09201707802fb0a59308ce10cda664a820ee352e71df`.

| Prompt | Target only | Target with MTP | Accepted / proposed | Greedy token IDs identical |
|---|---:|---:|---:|---|
| Tool inventory (40 tokens) | 149.24 tok/s | 258.21 tok/s | 44 / 76 | No |
| Number sequence (393 tokens) | 152.27 tok/s | 378.46 tok/s | 50 / 52 | Yes |

All three repetitions of each mode had the same acceptance count for
the same prompt. With llama.cpp b12893
(`103b19e9f`), MTP preserved all 64 token IDs for both prompts. The tool
inventory went from 159.14 to 258.27 tok/s (43 of 80 proposed accepted),
and the number sequence went from 157.76 to 373.94 tok/s (49 of 56).
The newer reference establishes a working reference configuration.
A verified native Rbitnet integration remains open.

The [DFlash Q8_0 candidate at `0094e74`](https://huggingface.co/magnitudedev/Qwen3.5-4B-DFlash-GGUF/tree/0094e74a88676605d53b79c7c3d26096335c9746)
had SHA-256 `56f48817d527e4539d1bceb5eb2134951ae6fe60ed8e9856b417e390a9f30c5a`.
Both b11429 and b12893 rejected `dflash.attention.causal` before inference.
They found an array where the loader expected a Boolean. The array
contains five `true` entries and one `false` for its six layers. Replacing
it with a scalar would change the published draft's configuration.

### GGUF asset check, 10 December 2026

The three pinned files matched the SHA-256 values above. Their tokenizer
model, pre-tokenizer, token IDs, merges, token types, and EOS ID matched.
The target has 32 blocks, width 2,560 and 248,320 tokens.

The DFlash target layers `[2, 6, 10, 14, 18, 22, 26, 30]` in GGUF
identify layer inputs. For a hook that captures outputs, use zero-indexed
blocks `[1, 5, 9, 13, 17, 21, 25, 29]`. The six draft layers use identical
causal and sliding-window masks `[true, true, true, true, true, false]`.
The window is 4,096 tokens, the block is 16 tokens, and the mask token
ID is 248077. `dflash.sample_from_anchor` is false.

The MTP file carries 17 tensors: the token embedding, output norm, and
one NextN block at index 32. Its projection combines two vectors of
width 2,560. The block contains its own attention and feed-forward weights.

Run the asset check from the repository root with Python 3.11 or later and
`gguf` installed. The [JSON report](qwen-speculative-assets.json) records
the measured file identities and metadata. This check reads the files
without running generation.

```sh
python scripts/check_qwen_spec_assets.py --target Qwen3.5-4B-Q4_K_M.gguf --dflash Qwen3.5-4B-DFlash-Q8_0.gguf --mtp-head mtp-Qwen3.5-4B-Q4_0.gguf --hash
```

## CUDA host sampler (#206)

The Qwen3.5-2B Q8_0 test uses the full CUDA
pipeline, seed 42, 32 generated tokens, and three HTTP runs after warmup.
Each setting had repeatable text. Top-p used temperature 0.7, top-p 0.9
and a frequency penalty of 0.1. The random setting omitted top-p and the
penalty. The 210-token prompt produced the following medians.

| Setting | Decode | Output bytes transferred | CPU sampler time |
|---|---:|---:|---:|
| Greedy | 130 ms | 4 B/token | 0 ms |
| Random sampling | 162 ms | 993,280 B/token | 28.59 ms |
| Top-p with penalty | 402 ms | 993,280 B/token | 266.77 ms |

The host sampler accounts for 66% of decode time in the top-p case.
The timings cover the CPU sampler and the generation loop. They do not
isolate transfer or synchronization latency. No GPU stochastic sampler
was run, so the end-to-end gain and the sampling contract remain open.

## CPU and GPU expert overlap on GLM (#204)

The MoE test uses GLM-4.7-Flash Q4_K_M with the
resident MLA pipeline, a 4,096 MiB expert cache and an 8,192 MiB offload
budget. Each performance mode ran three requests after one warmup, with
24 or 202 prompt tokens and up to 32 generated tokens. All modes returned
identical text and token counts on each prompt.

| Expert policy | Short prefill | Short decode | Long prefill | Long decode |
|---|---:|---:|---:|---:|
| Existing cache | 2,231 ms | 382 ms | 19,281 ms | 2,213 ms |
| Forced CPU experts | 2,134 ms | 416 ms | 17,465 ms | 2,957 ms |
| Prototype with concurrent experts | 1,367 ms | 311 ms | 12,317 ms | 1,936 ms |

The mixed run improved decode throughput by 14.3% on the long prompt
against the cache control, and reduced the long prefill by 36.1%.
The trace run recorded 1,373 mixed branches across its warmup and short
request. One layer ran three CPU experts in 3,306 µs and one GPU expert
in 555 µs, with all 555 µs inside the CPU interval. The GPU measurements
include the whole synchronous call. The prototype keeps CPU experts on
the host during the mixed call and combines outputs in routing order.

A second run compared the existing adaptive
policy with the prototype on the same long prompt. Prefill went from
16,134 to 11,999 ms. Decode went from 2,893 to 1,943 ms (+48.9% in
throughput), with identical output hashes and counts. Across complete
requests, median weight uploads attributed to the expert cache rose from
1.39 GB to 8.40 GB. The mixed-branch trace does not cover the separate
full-cache admissions in that request. The earlier cache-policy control
reported 95.86 GB of total GPU uploads versus 8.59 GB for the prototype.
On two separate short prompts, JSON and SSE returned equal text, token
counts and finish reasons. Canceling a stream after its first content
frame preserved the next request's output.
The prototype remains under review in [#226](https://github.com/azerothl/Rbitnet/pull/226).
