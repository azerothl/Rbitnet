# Qwen4 35B A3B routed IQ prefill

On this RTX 4080 SUPER, the largest gain came from sharing the reduction
work across the warp. The model stays in its original GGUF layout in
VRAM. No second expert bank or permanent dequantized cache is needed.

## Implementation

* IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS retain their native 66, 74, 82 and
  98 byte superblocks. Load the common scale and applicable indices or
  sign fields as aligned 16-bit words. Keep byte-safe decoding for
  unaligned external buffers. Spread four sign bits into four byte
  positions, then apply the signs with packed integer operations.
* Match the 256 coefficients decoded by one warp to 32 contiguous
  pairs of Q8 activation words followed by eight scales. This changes
  only the working layout for DP4A. The scratch planner reserves one
  additional float for alignment. The optional expert MMA path retains
  its interleaved layout.
* Split each reduction across lanes using XOR shuffles. The original
  FP32 reduction tree is preserved. For eight columns, each accumulator
  array needs nine warp shuffle instructions instead of forty.
* Set a launch bound of five four-warp blocks per SM. In the sm_89
  image the gate/up kernel for IQ2_XXS went from 168 to 96 registers
  per thread. This is a compiler target, not a measured occupancy.

## Nsight Systems attribution

Follow the [profiling protocol](../2026-12-18-qwen4-profile/README.md).
The GPU times below cover only the routed DP4A multiplications. Three
1024-token prompts per binary, one output token, warm model. The total
is the median of per-request sums and can differ from the sum of medians.
Experimental builds were measured in order iqv1, orig, iqv2, iqv3.

| Cumulative changes | Gate/up ms | Down ms | Total ms |
| --- | ---: | ---: | ---: |
| 7905f63 (orig) | 148.79 | 146.95 | 295.74 |
| Layout and packed decoding (iqv1) | 144.09 | 137.56 | 283.58 |
| Distributed reduction (iqv2) | 124.51 | 93.15 | 218.70 |
| Register tuning (iqv3) | 98.98 | 99.41 | 198.38 |

The final setting reduces the total by 32.9% relative to the baseline.
It trades a small increase on down relative to iqv2 for faster gate/up.
The explicit H2D, D2H and D2D copy volumes were unchanged.

## Reproduction and correctness

Use the [mode 110 flags](../2026-12-18-qwen4-tensor/README.md)
and [HTTP prompts and launch parameters](../2026-12-18-qwen4-prefill/README.md).
Windows x64, Ryzen 7 9800X3D, RTX 4080 SUPER 16 GB, driver 610.88,
Unsloth Qwen4-35B-A3B UD-IQ2_XXS, llama.cpp CUDA b13001.
Both Rbitnet runs loaded all 40 expert layers and used the same Rust
server from 31b4986. Only the DLL changed. Build the DLL with
`scripts/build_cuda_quant.ps1` (sm_89 only for these measurements).

Run the [60-position digest test](../2026-12-18-qwen4-mmq/README.md).
Each candidate matched the baseline mode 110 full-vocabulary digest
`f870264f44670e4cefbcc203103c047e8529c0b5f04c4f577c3ac05a95691a59`
before profiling. This checks equivalence to the prior quantized mode.
Quantizing activations remains optional and may change text versus FP32.

Build the standalone CUDA check in a Visual Studio developer shell.

```powershell
nvcc -O3 -std=c++17 -arch=sm_89 -I native/cuda_quant/include native/cuda_quant/tests/qwen4_iq_layout.cu -o "$env:TEMP/check-iq.exe" -Xcompiler "/MD /EHsc" -lcudart -lcublas
& "$env:TEMP/check-iq.exe"
```

## HTTP medians without tracing

One warmup, three repeats, greedy, context 2048, one request at a time,
no MTP or prefix hits. Synthetic order before, after, llama.cpp.
Chat order after, before, llama.cpp. The standalone GPU test was
compiled during the sweep and executed separately. Do not interpret
small timing differences as stable gains. [Measurements](results.json)
include binary hashes, kernel and copy summaries, output hashes, GPU
call deltas, cache counts and total VRAM samples after each request.

| Input | Output | Engine | Prefill ms | Input tok/s | Decode tok/s | HTTP ms |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 64 | 64 | Before | 74.0 | 864.9 | 86.8 | 818.2 |
| 64 | 64 | After | 72.0 | 888.9 | 84.5 | 839.1 |
| 64 | 64 | llama.cpp | 77.5 | 825.5 | 125.8 | 630.4 |
| 512 | 64 | Before | 368.0 | 1391.3 | 86.3 | 1124.3 |
| 512 | 64 | After | 318.0 | 1610.1 | 84.9 | 1083.5 |
| 512 | 64 | llama.cpp | 145.2 | 3525.9 | 122.7 | 700.4 |
| 1024 | 64 | Before | 726.0 | 1410.5 | 84.9 | 1488.7 |
| 1024 | 64 | After | 637.0 | 1607.5 | 85.3 | 1400.6 |
| 1024 | 64 | llama.cpp | 238.4 | 4294.8 | 123.4 | 758.9 |
| 420 | 128 | Before | 317.0 | 1324.9 | 86.7 | 1806.5 |
| 420 | 128 | After | 279.0 | 1505.4 | 86.2 | 1779.4 |
| 420 | 128 | llama.cpp | 126.9 | 3309.0 | 120.8 | 1211.3 |
| 414 | 128 | Before | 308.0 | 1344.2 | 86.5 | 1796.9 |
| 414 | 128 | After | 268.0 | 1544.8 | 85.6 | 1771.6 |
| 414 | 128 | llama.cpp | 120.0 | 3449.0 | 121.2 | 1215.5 |
| 470 | 128 | Before | 344.0 | 1366.3 | 85.2 | 1845.8 |
| 470 | 128 | After | 295.0 | 1593.2 | 87.3 | 1776.2 |
| 470 | 128 | llama.cpp | 123.7 | 3800.3 | 122.0 | 1206.0 |

The 1024-token case gained 14.0% in prefill throughput, with HTTP time
down 5.9%. llama.cpp remained 2.67 times faster in prefill. Across the
nine chat requests median prefill went from 317 to 279 ms, versus
123.1 ms for llama.cpp. All 18 candidate responses matched the reference
Rbitnet texts exactly. The standalone IQ test reported zero mismatches.
Modes 000 and 111 also matched their respective 60-position digests.
The core suite passed 287 tests with seven ignored.
