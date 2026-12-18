# Qwen4 35B A3B CUDA prefill with paired expert MMA

## Reproduction

Use the [direct MMA 16 profile](../2026-12-18-qwen4-iq-prepack/README.md)
with the new CUDA DLL. No additional settings are needed. The benchmark
uses an RTX 4080 SUPER 16 GB on Windows (driver 610.88, local sm_89 build),
the same Unsloth Qwen4-35B-A3B UD-IQ2_XXS GGUF shards and tokenizer, and
the same server binary with either the DLL at 29fae23 or the candidate.
The hybrid runtime placed 40/40 expert layers and 414 dense projections
on the GPU. llama.cpp b13001 ran with
`-ngl 999 -fit off -ot per_layer_token_embd=CPU -fa on -np 1 -ub 512`.
Both used context 2048, F32 KV, temperature 0, one request at a time,
no prefix reuse. Rbitnet processed 1024 tokens as 512 + 511 + one
scalar token. Engine-specific prefill and decode timers exclude HTTP.
Wall time includes HTTP. The two engines may produce different text.

## Changes

* Single-pass dense Q4_K and Q6_K reuse one weight tile across 64 inputs
  for at least 1024 output rows and padded batches of at least 256
  divisible by 64. Other padded batches of at least 128 divisible by
  32 use 32 inputs. Remaining shapes and two-pass MMA retain 16.
* DeltaNet with head size 128 and at least 16 tokens assigns two
  adjacent value rows to one warp. Both rows share queries, keys,
  beta and decay. The dot product uses an XOR butterfly with the
  same 16, 8, 4, 2, 1 reduction tree. The recurrence stays sequential.
* Split attention for Qwen4 head size 256 and at least 16 split
  queries holds eight query values per lane in registers. KV tiling,
  causal boundaries and per-output accumulation order are unchanged.

## GPU measurements

Nsight Systems 2026.1.3, CUDA activity only. Warm-up, then three
1024-token prompts with one generated token. Requests were spaced
650 ms apart. GPU idle gaps over 100 ms separate the recorded windows.
Values are independent medians of summed durations in milliseconds.
The [full profiles](dxmetrics.json) include per-run kernel names,
call counts, timings, GPU spans and copies. The llama.cpp kernel
boundaries and quantization work differ from Rbitnet's.

| Trial | Q4_K | Q6_K | DeltaNet recurrence | Attention partials | All kernels |
| --- | ---: | ---: | ---: | ---: | ---: |
| full, 29fae23 | 44.07 | 23.48 | 35.70 | 39.07 | 394.46 |
| dxa, 32 tokens, one row, specialized attention | 26.18 | 18.73 | 32.15 | 31.24 | 359.70 |
| dxb, 64 tokens, paired rows | 20.48 | 15.40 | 24.78 | 31.21 | 342.41 |
| dxc, adaptive tiles, interleaved attention outputs | 20.18 | 14.24 | 25.54 | 35.03 | 345.61 |
| dxd, adaptive tiles, separate attention outputs | 21.79 | 14.85 | 24.94 | 32.10 | 344.03 |
| llama.cpp, corresponding kernels | 15.31 | 9.23 | 9.66 | see below | 153.47 |

The final dispatch keeps 32-token tiles available for narrow projections
and smaller batches. The 64-only experiment was within 0.5% of the final
total on this prompt. Q4_K and Q6_K figures on llama.cpp cover mul_mat_q
types 12 and 14, excluding packing and fixup. Its gdn_single took 9.66 ms.
Flash attention and its fixup took 1.33 and 0.43 ms respectively.
Rbitnet also spent 3.04 ms in resident_attention and 0.29 ms merging
partial results. These operations have different precision and fusion
boundaries. Routed expert MMA remains the largest group at 120.90 ms
versus 60.31 ms for llama.cpp mul_mat_q types 16, 17, 18 and 22.
Rbitnet shared expert projections took a further 40.05 ms.

The final profile recorded 4091 kernel calls and a 374.63 ms GPU span.
Host-to-device copies took 2.06 ms (44.11 MiB), device-to-host 0.06 ms
(1.30 MiB) and device-to-device 2.18 ms (2343.28 MiB). Volumes were
unchanged. llama.cpp had 6552 kernel calls and a 182.49 ms GPU span.

## HTTP results

Median of seven 1024-token prompts after a full-length warm-up, generating
64 tokens. The final prefill median was 399 ms, including one run at 462 ms
in the sample. Decode kernels were unchanged.

| Version | Prefill tok/s | Decode tok/s | HTTP wall ms |
| --- | ---: | ---: | ---: |
| 29fae23 | 2280.6 | 91.2 | 1162.6 |
| Candidate | 2566.4 | 89.8 | 1126.2 |
| llama.cpp | 4567.5 | 125.4 | 740.9 |

Second sweep, reversed Rbitnet order, short warm-up, three repetitions
at each length and 64 generated tokens. Median prefill in tokens/s.

| Prompt | 29fae23 | Candidate | llama.cpp |
| ---: | ---: | ---: | ---: |
| 64 | 927.5 | 888.9 | 915.0 |
| 512 | 2245.6 | 2449.8 | 3956.9 |
| 1024 | 2270.5 | 2585.9 | 4636.5 |
| 1536 | 2200.6 | 2501.6 | 4923.1 |

The short sample was slower and noisy (67 to 96 ms on the candidate).
The benefit in these runs was concentrated on longer prompts.
[Per-request data and output hashes](dxresults.json)

## Validation

All intermediate variants matched the 60-position full-vocabulary digest
at 256 and 512 before profiling. The final build also matched at 128.
Direct MMA SHA-256 was
`ad19341557caee7f33fae8fe60595ebe8133fc5d21f3393c7707ba0348935a5a`.
The FP32 activation profile matched its own reference at 512
(`09a52a3ea69b1b4974d065b3a5ab482b8d72d07c8ab0b8e17997626502767203`).
All 19 candidate completions matched the previous Rbitnet output for
their respective prompt. This checks equivalence within Rbitnet.
