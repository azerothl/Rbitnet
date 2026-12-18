# Qwen4 35B A3B resident CUDA prefill chunks

## Usage

Build the server and CUDA library together. With the 35B A3B hybrid
configuration and device PLE, choose the resident batch limit before
starting the process. The automatic setting remains 128 on eligible
models. Larger buffers were only measured on one GPU.

```powershell
$env:RBITNET_BACKEND = 'hybrid'
$env:RBITNET_QWEN4_CUDA_MMQ = '1'
$env:RBITNET_QWEN4_CUDA_DENSE_MMA = '1'
$env:RBITNET_QWEN4_CUDA_EXPERT_MMA = '0'
$env:RBITNET_QWEN4_CUDA_CHUNK_TOKENS = '512'
$env:RBITNET_QWEN4_TRACE_CHUNKS = '1'
```

Tracing is optional. It logs the start position and size only after
the full resident call succeeds. The cap excludes the last prompt
token, which uses the scalar logits path. For example, 1024 input
tokens run as 512 + 511 + 1. The prefill stack retains 32-token
fallback chunks on a pre-execution refusal, including older DLLs.
The standalone nonresident entry points keep their previous limits.

## Correctness

The first attention tile has a different softmax reduction from later
tiles. A crossing batch now runs two causal attention launches over the
corresponding row ranges. The QKV projections, FFN, and DeltaNet retain
the full batch. The second launch starts at position 256, using the
same K/V cache.

The initial wider build changed six of 60 logit vectors at the 130-token
case. The 128-token path processed the last prefix token separately,
while the wider one included it in a quantized batch. Both new limits
now preserve any 1–15 token tail after a multiple of 128, keeping it
on the small-batch path. For 128, 256, and 512, the [logit test](../2026-12-18-qwen4-mmq/README.md)
matched the prior [mode 110](../2026-12-18-qwen4-iq/README.md) SHA-256
`f870264f44670e4cefbcc203103c047e8529c0b5f04c4f577c3ac05a95691a59`.
This sample checks preservation of the existing INT8 profile.
The release-mode core suite passed 288 tests with seven ignored.

## Server experiment

Windows x64, Ryzen 7 9800X3D, RTX 4080 SUPER 16 GB, driver 610.88.
Unsloth Qwen4-35B-A3B UD-IQ2_XXS, llama.cpp b13001, all 40 Rbitnet
expert layers on CUDA. Same [prompts, flags and HTTP protocol](../2026-12-18-qwen4-prefill/README.md)
with one [additional 1536-token prompt](prompt-1536.json).
Build with `cargo build --locked --release -p bitnet-server` and
`scripts/build_cuda_quant.ps1` (sm_89 target only for this run).
Context 2048, greedy, no MTP, one request at a time, no prefix hits.

Each series has one excluded warmup followed by three repetitions.
Synthetic order 128, 256, 512, llama.cpp. Chat order 512, 256, 128,
llama.cpp. The main llama.cpp comparison uses its default physical
batch cap of 512. The 64-token case never fills any of the three caps,
so differences there indicate noise. Model output may vary across engines.

[Raw measurements](results.json) include binary hashes, output hashes,
actual resident [start, count] pairs including warmup, GPU call deltas,
cache counts and total VRAM samples after each request. Total VRAM
includes background activity and does not establish peak per-process use.

| Input | Output | Limit or engine | Prefill ms | Input tok/s | Decode tok/s | HTTP ms |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 64 | 64 | 128 | 72.0 | 888.9 | 86.3 | 821.3 |
| 64 | 64 | 256 | 73.0 | 876.7 | 85.9 | 825.0 |
| 64 | 64 | 512 | 70.0 | 914.3 | 85.9 | 820.8 |
| 64 | 64 | llama.cpp | 76.2 | 839.4 | 123.6 | 621.1 |
| 512 | 64 | 128 | 321.0 | 1595.0 | 86.5 | 1068.9 |
| 512 | 64 | 256 | 290.0 | 1765.5 | 85.0 | 1056.7 |
| 512 | 64 | 512 | 259.0 | 1976.8 | 86.1 | 1013.3 |
| 512 | 64 | llama.cpp | 132.2 | 3872.5 | 120.3 | 679.5 |
| 1024 | 64 | 128 | 629.0 | 1628.0 | 85.7 | 1387.5 |
| 1024 | 64 | 256 | 557.0 | 1838.4 | 83.8 | 1345.1 |
| 1024 | 64 | 512 | 533.0 | 1921.2 | 83.8 | 1300.4 |
| 1024 | 64 | llama.cpp | 229.0 | 4471.7 | 120.6 | 761.7 |
| 1536 | 64 | 128 | 956.0 | 1606.7 | 83.9 | 1748.7 |
| 1536 | 64 | 256 | 843.0 | 1822.1 | 83.0 | 1630.6 |
| 1536 | 64 | 512 | 799.0 | 1922.4 | 85.9 | 1559.4 |
| 1536 | 64 | llama.cpp | 325.5 | 4718.9 | 119.1 | 901.3 |
| 420 | 128 | 128 | 285.0 | 1473.7 | 83.3 | 1834.9 |
| 420 | 128 | 256 | 242.0 | 1735.5 | 85.4 | 1745.5 |
| 420 | 128 | 512 | 225.0 | 1866.7 | 85.6 | 1728.6 |
| 420 | 128 | llama.cpp | 123.6 | 3397.7 | 120.0 | 1207.6 |
| 414 | 128 | 128 | 285.0 | 1452.6 | 84.8 | 1819.8 |
| 414 | 128 | 256 | 233.0 | 1776.8 | 85.8 | 1734.0 |
| 414 | 128 | 512 | 216.0 | 1916.7 | 85.0 | 1727.9 |
| 414 | 128 | llama.cpp | 118.8 | 3485.6 | 121.0 | 1204.6 |
| 470 | 128 | 128 | 301.0 | 1561.5 | 84.9 | 1816.9 |
| 470 | 128 | 256 | 262.0 | 1793.9 | 86.0 | 1755.9 |
| 470 | 128 | 512 | 241.0 | 1950.2 | 83.8 | 1777.6 |
| 470 | 128 | llama.cpp | 127.7 | 3679.3 | 120.3 | 1217.9 |

## Equal physical batch limits

Two further synthetic series used llama.cpp `-ub 256` then `-ub 128`,
keeping its logical maximum at 2048. Each engine controls its own
chunk boundaries. Ratios divide llama.cpp throughput by Rbitnet throughput.

| Input | Cap | Rbitnet tok/s | llama.cpp tok/s | Ratio |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 128 | 888.9 | 660.0 | 0.74 |
| 64 | 256 | 876.7 | 857.5 | 0.98 |
| 64 | 512 | 914.3 | 839.4 | 0.92 |
| 512 | 128 | 1595.0 | 1942.3 | 1.22 |
| 512 | 256 | 1765.5 | 2694.7 | 1.53 |
| 512 | 512 | 1976.8 | 3872.5 | 1.96 |
| 1024 | 128 | 1628.0 | 2309.9 | 1.42 |
| 1024 | 256 | 1838.4 | 3143.7 | 1.71 |
| 1024 | 512 | 1921.2 | 4471.7 | 2.33 |
| 1536 | 128 | 1606.7 | 2397.1 | 1.49 |
| 1536 | 256 | 1822.1 | 3433.1 | 1.88 |
| 1536 | 512 | 1922.4 | 4718.9 | 2.45 |

On this card the 512 cap improved throughput by 18.0% relative to
128 on 1024 input tokens. HTTP time fell by 6.3%. Across the nine
chat samples, median prefill was 287, 242 and 225 ms respectively
for the three limits, versus 123.5 ms for llama.cpp. Chat HTTP time
was nearly tied between 256 and 512. The 21 full outputs at each
larger limit matched the corresponding Rbitnet 128 outputs byte for
byte. All resident chunk sequences matched the expected limits.
