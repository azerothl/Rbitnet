# Qwen4-35B-A3B routed IQ × Q8 prefill

Set `$env:RBITNET_QWEN4_CUDA_MMQ = '1'` before launching the server with
the new DLL. Leave other Qwen4 tuning variables unset. Use `gate` for
gate/up alone, `down` for down alone, or `0` (default) to disable. Restart
after changing modes. This option is absent from the v0.3.1 DLL.

The [llama.cpp MMQ implementation](https://github.com/ggml-org/llama.cpp/blob/fb8774a79/ggml/src/ggml-cuda/mmq.cu#L1817-L1854)
reuses a quantized input across selected experts. Here, each warp packs
32 activations with a symmetric absmax/127 scale stored in FP32. Gate
and up share the same packed input across all eight selections. Down
packs each slot separately after SiLU and multiplication, reusing the
same scratch allocation (576 KiB at 128 tokens). The product uses
signed INT8 DP4A with IQ codebook magnitudes and signs, FP32 rescaling
and accumulation. Four warps compute four rows per block over tiles
of up to eight assignments. This implementation uses CUDA integer
dot products, without Tensor Core MMA. It leaves dense layers, router,
shared experts, slot order and single-token decode unchanged.

Only the grouped 2048 × 512 layout with 8 of 256 routed experts and
eight-slot tiles uses this path. Both grouped stages must be enabled.
Automatic grouping excludes tails under 16 tokens. Zero blocks pack
to zero. Any other mode falls back to the existing implementation.

## Validation

Same [model, prompts and HTTP protocol](../2026-12-18-qwen4-prefill/README.md)
as the earlier comparison. Windows, RTX 4080 SUPER 16 GB, driver 610.88,
Ryzen 7 9800X3D, Unsloth UD-IQ2_XXS, context 2048, greedy, no prefix hits,
no MTP, one request at a time. The server from 31b4986 loaded the same
experimental DLL for all four Rbitnet modes. Built with
`scripts/build_cuda_quant.ps1` retaining only the sm_89 target.
All 40 expert layers were on CUDA. llama.cpp b13001 was rerun.
[Raw measurements](results.json) include binary hashes, sampled total VRAM,
text hashes, cache counts and GPU call deltas.

Run the linked digest test with the reference DLL and then the candidate
DLL in separate processes, saving each dump by setting
`RBITNET_TEST_QWEN4_DUMP` to a distinct file. Unset the reference
`RBITNET_TEST_QWEN4_SHA256` for approximate modes.
Run `python compare_logits.py refmm.bin mm1.bin` with NumPy installed.
The files contain 60 contiguous little-endian FP32 vocabulary vectors.
The sample includes 20 prompt ends and 40 subsequent predictions with
fixed history. The 16-token inputs use the fallback for 15 batched
tokens and one scalar token.

| Mode | Matching argmax / 60 | Logit RMSE | Mean KL (nats) | Max KL |
| --- | ---: | ---: | ---: | ---: |
| Off (mm0) | 60 | 0 | 0 | 0 |
| Gate/up (mmgate) | 60 | 0.32346 | 0.000408 | 0.005800 |
| Down (mmdown) | 60 | 0.31328 | 0.000417 | 0.005125 |
| Both (mm1) | 60 | 0.30409 | 0.000607 | 0.005547 |

KL compares the FP32 reference distribution to each candidate at
temperature one. Only the disabled mode was bit-identical to the
reference. This is a small numerical check, not a quality evaluation.

## HTTP results

Each configuration warmed up once then ran three repetitions per input.
The synthetic series ran FP32, both, gate/up, down, llama.cpp in order.
The chat series reversed the Rbitnet pair and ran llama.cpp last. These
are medians. Output lengths were fixed, but generated text can differ.
The two servers report timings through different endpoints. Decode
differences include clock variation and different generated tokens.

| Input | Output | Engine | Prefill ms | Input tok/s | Decode tok/s | HTTP ms |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 64 | 64 | FP32 | 125.0 | 512.0 | 86.3 | 872.2 |
| 64 | 64 | Q8 both | 92.0 | 695.7 | 87.4 | 831.2 |
| 64 | 64 | Q8 gate/up | 105.0 | 609.5 | 85.3 | 862.8 |
| 64 | 64 | Q8 down | 107.0 | 598.1 | 90.1 | 822.5 |
| 64 | 64 | llama.cpp | 73.8 | 867.1 | 130.5 | 595.3 |
| 512 | 64 | FP32 | 805.0 | 636.0 | 85.7 | 1555.2 |
| 512 | 64 | Q8 both | 557.0 | 919.2 | 82.3 | 1346.4 |
| 512 | 64 | Q8 gate/up | 671.0 | 763.0 | 82.8 | 1449.8 |
| 512 | 64 | Q8 down | 680.0 | 752.9 | 79.3 | 1477.3 |
| 512 | 64 | llama.cpp | 132.8 | 3854.3 | 127.7 | 659.2 |
| 1024 | 64 | FP32 | 1600.0 | 640.0 | 85.6 | 2362.7 |
| 1024 | 64 | Q8 both | 1111.0 | 921.7 | 86.7 | 1858.5 |
| 1024 | 64 | Q8 gate/up | 1332.0 | 768.8 | 86.6 | 2093.6 |
| 1024 | 64 | Q8 down | 1336.0 | 766.5 | 84.8 | 2099.9 |
| 1024 | 64 | llama.cpp | 228.1 | 4488.9 | 126.6 | 735.3 |
| 420 | 128 | FP32 | 664.0 | 632.5 | 89.0 | 2106.4 |
| 420 | 128 | Q8 both | 449.0 | 935.4 | 90.8 | 1867.4 |
| 420 | 128 | llama.cpp | 116.3 | 3612.1 | 126.3 | 1158.8 |
| 414 | 128 | FP32 | 639.0 | 647.9 | 90.1 | 2068.1 |
| 414 | 128 | Q8 both | 436.0 | 949.5 | 86.5 | 1923.6 |
| 414 | 128 | llama.cpp | 111.7 | 3706.5 | 125.8 | 1161.3 |
| 470 | 128 | FP32 | 729.0 | 644.7 | 89.5 | 2166.6 |
| 470 | 128 | Q8 both | 495.0 | 949.5 | 90.8 | 1915.2 |
| 470 | 128 | llama.cpp | 117.6 | 3995.0 | 126.6 | 1163.8 |

At 1024 tokens, quantizing both stages increased prefill throughput by
44.0% and reduced HTTP time by 21.3%. llama.cpp still processed the
prompt 4.87 times faster. Across nine chat requests the median prefill
was 664 ms (FP32), 449 ms (Q8) and 116 ms (llama.cpp).

Six of 18 Q8 continuations matched the FP32 text exactly. These were
the same two of six distinct prompts on each repetition (420 and 470
tokens). The other four prompts diverged. The fixed-history test alone
cannot establish equivalent free generation. Keep Q8 opt-in pending
a broader task-quality evaluation.
