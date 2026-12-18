# Qwen4-35B-A3B CUDA INT8 Tensor Core prefill

## Selection

Leave all three options unset for the existing FP32 activation path.
All changes are opt-in. The following PowerShell settings select the
fastest measured 1024-token configuration on the RTX 4080 SUPER.
Set them before starting the server with the rebuilt CUDA DLL.

```powershell
$env:RBITNET_BACKEND = 'hybrid'
$env:RBITNET_QWEN4_CUDA_MMQ = '1'
$env:RBITNET_QWEN4_CUDA_DENSE_MMA = '1'
$env:RBITNET_QWEN4_CUDA_EXPERT_MMA = '0'
```

The three digits in the results correspond to MMQ, DENSE_MMA and
EXPERT_MMA respectively. Leave the other Qwen4 tuning flags unset.

| Code | Dense projections | Routed expert projections |
| --- | --- | --- |
| 000 | FP32 | FP32 |
| 100 | FP32 | INT8 DP4A |
| 110 | INT8 MMA | INT8 DP4A |
| 111 | INT8 MMA | INT8 MMA |
| 120 | Two-pass INT8 MMA | INT8 DP4A |
| 020 | Two-pass INT8 MMA | FP32 |

DENSE_MMA also accepts `k` for one pass on Q4_K and Q6_K only.
Pass two quantizes the residual of pass one. The resident stack
allocates aligned scratch once for all layers (8.5 MiB at 128 tokens).
It packs a tile of 16 tokens, repeating the last valid token as
padding and copying only the valid outputs for partial tiles.
Inputs below 16 tokens and unsupported layouts retain the existing
dense path. This covers eligible DeltaNet, attention and hyperconnection
projections. Shared FFN, BF16 PLE, final head and decode are unchanged.

The dense implementation reuses Rbitnet's Q4_K and Q6_K MMA kernels.
Q6_K uses one split here. Existing Llama callers retain two activation
passes and four splits. The new Q8_0 kernel handles the 260-row tail.
With grouped Q8 enabled, EXPERT_MMA uses 16-column MMA fragments so
IQ scales may change every 16 coefficients. Each warp processes 16
rows by eight assignments, with unused assignments masked on output.
Neither option selects MMA on pre-SM80 builds. Disassembly with
`cuobjdump --dump-sass` on sm_89 showed IMMA.16832.S8.S8 for Q4_K
and Q8_0, IMMA.16816.S8.S8 for Q6_K and IQ. This verifies compiled
instructions, not runtime Tensor Core utilization.

## Checks

Build with `scripts/build_cuda_quant.ps1`. The measurements used the
sm_89 target alone. To run the standalone matrix test from a Visual
Studio developer shell with CUDA on PATH, use

```powershell
nvcc -O3 -std=c++17 -arch=sm_89 -I native/cuda_quant/include native/cuda_quant/tests/qwen4_dense_mma.cu -o "$env:TEMP/check-mma.exe" -Xcompiler "/MD /EHsc" -lcudart -lcublas
& "$env:TEMP/check-mma.exe"
```

The fixture compares all output elements with the existing scalar
matvec for exactly representable inputs, including zero groups, a
guard value, 16/17/127/128 tokens, three formats and both pass counts.

Follow the [logit dump procedure](../2026-12-18-qwen4-mmq/README.md)
with the mode digits above. Reference FP32 activations, 20 prompt ends
and 40 subsequent fixed-history positions, full vocabulary. The
16-token case uses 15 batched tokens plus the final scalar token.
All six modes preserved the argmax at all 60 positions. Disabled mode
matched the reference hash and DP4A reproduced the prior DP4A hash.

| Mode | Logit RMSE | Mean KL (nats) | Max KL |
| --- | ---: | ---: | ---: |
| 000 | 0.000000 | 0.0000000 | 0.0000000 |
| 020 | 0.196390 | 0.0000996 | 0.0011790 |
| 100 | 0.304088 | 0.0006067 | 0.0055470 |
| 110 | 0.367467 | 0.0008054 | 0.0093263 |
| 111 | 0.334855 | 0.0010702 | 0.0194524 |
| 120 | 0.315851 | 0.0006253 | 0.0063974 |

## Server measurements

Windows, RTX 4080 SUPER 16 GB, driver 610.88, Ryzen 7 9800X3D,
Unsloth Qwen4-35B-A3B UD-IQ2_XXS, llama.cpp CUDA b13001.
Same [prompts, endpoints and server flags](../2026-12-18-qwen4-prefill/README.md).
The Rbitnet server from 31b4986 loaded the same new DLL for every
mode. Context 2048, greedy, no MTP, one request, no prefix hits, all
40 expert layers on CUDA. One warmup excluded, three repetitions per
prompt. Synthetic order 100, 110, 111, 120, 020, llama.cpp. Chat order
111, 110, 100, llama.cpp. Measurements reflect local clock and load
variation. The standalone test was compiled during the sweep and
executed separately. Decode lengths match, continuations may differ.
[Sample timings, hashes and telemetry](results.json) include total
used VRAM sampled after each request.

| Input | Output | Mode | Prefill ms | Input tok/s | Decode tok/s | HTTP ms |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 64 | 64 | DP4A | 86.0 | 744.2 | 93.0 | 779.5 |
| 64 | 64 | Dense MMA | 74.0 | 864.9 | 93.4 | 763.3 |
| 64 | 64 | Dense + expert MMA | 79.0 | 810.1 | 93.0 | 771.7 |
| 64 | 64 | Dense MMA ×2 | 88.0 | 727.3 | 91.3 | 799.3 |
| 64 | 64 | Dense MMA ×2 / FP32 experts | 119.0 | 537.8 | 92.0 | 820.5 |
| 64 | 64 | llama.cpp | 79.3 | 806.6 | 130.9 | 620.7 |
| 512 | 64 | DP4A | 536.0 | 955.2 | 91.8 | 1241.3 |
| 512 | 64 | Dense MMA | 385.0 | 1329.9 | 91.0 | 1098.2 |
| 512 | 64 | Dense + expert MMA | 434.0 | 1179.7 | 90.0 | 1180.6 |
| 512 | 64 | Dense MMA ×2 | 433.0 | 1182.4 | 91.2 | 1140.0 |
| 512 | 64 | Dense MMA ×2 / FP32 experts | 686.0 | 746.4 | 91.3 | 1395.3 |
| 512 | 64 | llama.cpp | 132.5 | 3865.3 | 127.4 | 662.6 |
| 1024 | 64 | DP4A | 1070.0 | 957.0 | 90.7 | 1787.9 |
| 1024 | 64 | Dense MMA | 775.0 | 1321.3 | 91.7 | 1481.5 |
| 1024 | 64 | Dense + expert MMA | 834.0 | 1227.8 | 90.7 | 1546.2 |
| 1024 | 64 | Dense MMA ×2 | 856.0 | 1196.3 | 91.2 | 1567.2 |
| 1024 | 64 | Dense MMA ×2 / FP32 experts | 1350.0 | 758.5 | 91.3 | 2061.5 |
| 1024 | 64 | llama.cpp | 223.8 | 4574.7 | 127.1 | 730.2 |
| 420 | 128 | DP4A | 458.0 | 917.0 | 91.0 | 1868.2 |
| 420 | 128 | Dense MMA | 341.0 | 1231.7 | 90.8 | 1762.5 |
| 420 | 128 | Dense + expert MMA | 365.0 | 1150.7 | 91.3 | 1774.4 |
| 420 | 128 | llama.cpp | 113.3 | 3705.7 | 127.0 | 1154.6 |
| 414 | 128 | DP4A | 440.0 | 940.9 | 91.2 | 1869.2 |
| 414 | 128 | Dense MMA | 331.0 | 1250.8 | 91.4 | 1741.6 |
| 414 | 128 | Dense + expert MMA | 365.0 | 1134.2 | 90.7 | 1779.4 |
| 414 | 128 | llama.cpp | 111.7 | 3705.4 | 127.7 | 1147.1 |
| 470 | 128 | DP4A | 500.0 | 940.0 | 90.8 | 1921.4 |
| 470 | 128 | Dense MMA | 365.0 | 1287.7 | 90.0 | 1791.2 |
| 470 | 128 | Dense + expert MMA | 396.0 | 1186.9 | 91.9 | 1812.3 |
| 470 | 128 | llama.cpp | 123.4 | 3807.3 | 126.2 | 1162.3 |

Mode 110 had the fastest Rbitnet median prefill on every prompt. At
1024 tokens throughput increased 38.1% over 100 and HTTP time fell
17.1%. Mode 111 was slower than 110 despite using MMA in more places.
llama.cpp processed the 1024-token prompt 3.46 times faster than 110.
The 64-token difference was just 5 ms, too small to infer a general lead.

Across nine chat requests median prefill was 458 ms (100), 341 ms
(110), 366 ms (111) and 114 ms (llama.cpp). Mode 110 matched the
DP4A output on 6/18 runs and the earlier FP32 text on 3/18 runs
(one of six prompts, repeated three times). This measures exact
text agreement only. No task quality or perplexity claim is implied.
