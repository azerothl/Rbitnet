# Llama CUDA prefill latency attribution

The fastest archived single-buffer experiment on Llama 3.1 8B Q4_K_M
has **1,381.55 ms** median HTTP latency for 1,024 cold-prefix input
tokens and 64 greedy output tokens. It uses Rbitnet 8068e0c with the
experimental Q4_K/Q6_K resident kernels, F32 KV, 2,048-token context and
an RTX 4080 SUPER with driver 610.88. The historical threshold from
[#228](https://github.com/azerothl/Rbitnet/issues/228) is 988.56 ms.

| Observed median | Milliseconds |
|---|---:|
| Complete HTTP request | 1,381.55 |
| Server prefill | 650.50 |
| Server decode | 712.00 |
| Time to first SSE text | 678.79 |
| Request residual after subtracting both phases per request | 9.25 |

The [baseline](baseline.json) pools 12 complete requests and 12 streams
across the two single-buffer starts. The median of the residual is
computed from the paired phases for each request. The historical
llama.cpp HTTP median is 823.8 ms. A later interleaved comparison on the
same GGUF measured 747.70 ms on the reference and 1,461.83 ms on an
earlier Rbitnet prototype. Those are a separate pair.

## CUDA trace

The Nsight trace isolates five measured 256-token prefill blocks. The
median GPU kernel sum is 145.48 ms and the GPU span is 146.13 ms.

| Projection or phase | Median per block, ms |
|---|---:|
| Fused gate, up and SiLU | 45.49 |
| Q4_K down MMQ | 16.98 |
| Q6_K down MMQ | 16.09 |
| Value TF32x3 | 14.68 |
| Two down TF32x3 projections | 11.33 |
| Tiled F32 attention | 6.52 |

Removing the entire gate/up/SiLU cost would save about **182 ms** if
all four blocks had the measured first-block cost. The HTTP gap is
**393 ms**. At the observed decode and request residual medians, the
historical target leaves about **267 ms** for prefill. Reaching the
paired llama.cpp decode reference of 105.30 tok/s raises that budget
to **372 ms**. Keeping the current prefill would require roughly
**195 tok/s**. These are planning budgets from the median phases.

## Decode trace

The latest 256-token prefill trace requested a single output token,
so it does not cover the 712 ms decode phase. An earlier diagnostic
with the same 8B GGUF captured ten complete single-token graphs after
a short prefill. The graph-node timings show where to profile the full
1,024/64 request.

| Per-token median in the short decode trace | Milliseconds |
|---|---:|
| GPU kernel sum | 10.720 |
| All quantized GEMV projections | 9.500 |
| FFN GEMV projections | 6.922 |
| FFN down GEMV | 3.151 |
| Attention | 0.606 |
| Gap between graph span and kernel sum | 0.075 |

GEMV accounts for **88.6%** of the CUDA kernel time on those short
steps. The intra-graph gap excludes CPU synchronization and launch
time outside the graph. The longer HTTP run has a different context
length and needs a decode trace before assigning these shares to its
712 ms total. The FFN projections are the largest measured decode
category.

## Isolate shared-memory padding in the fused projection

The global Q8 group remains 40 bytes. A padded shared-memory group
has a 48-byte stride and copies the same five eight-byte pieces.
For the packed word reads in each warp, the bank assignment changes
from 22 to 32 distinct banks. The CUDA 13.3 sm_89 compiler reports
128 registers per thread and zero spills for both variants. Shared
memory increases from 16,384 to 18,432 bytes per block.

The [synthetic test](fused_layout_smoke.cu) uses the same 4096 by 14336
projection dimensions, 256 tokens, and four distinct weight banks.
It compares 3,670,016 float output bits per bank, with identical
results across both layouts. The arithmetic, input and grid are
fixed. The timings alternate the mode order and rotate across weights.

| Single fused projection, CUDA event median | Milliseconds |
|---|---:|
| Packed shared layout | 1.5625 |
| Padded shared layout | 1.5350 |

The median paired change was **−1.87%**, and the padded layout was
faster in 26 of 32 pairs. There was background GPU activity of
12–13% before and after the probe. These are exploratory
[measurements](synthetic-fused-layout.csv), recorded with
[resource and parity details](synthetic-fused-layout.json). The scale
of the result is a few milliseconds per 1,024-token prefill under a
linear extrapolation from the archived trace. Full-model logits and
HTTP/SSE throughput still require an isolated run of this layout.
The padded layout stays experimental and disabled. The target remains open in
[#234](https://github.com/azerothl/Rbitnet/issues/234).

For Llama 3.2 1B, the historical compensated Tensor Core test gave
647.8 ms at 1,024 input tokens against llama.cpp at 253.8 ms.
A separate cuBLAS diagnostic with TF32 disabled gave 614.3 ms.
The 304.56 ms target is still open. The padding probe exercises the
8B shape only. [Historical reports](../2026-12-01-llama-cuda-prefill/README.md)

## Reproduce

Pass the archived measurement JSON and the control trace SQLite export
to the read-only attribution script. The result carries phase and
kernel timings without request text or local paths.

~~~powershell
python attribute.py --http output/measurements.json --trace output/control.sqlite --decode-trace output/decode-probe.sqlite
~~~

From this directory, a CUDA 13.3 developer shell on Windows with an
Ada GPU can build the self-contained synthetic probe. It reads no
model files and produces the per-bank timing CSV after checking output
bit equality.

~~~powershell
nvcc -O3 -std=c++17 -arch=sm_89 --cudart static -Xptxas=-v -Xcompiler '/MT /EHsc' -o fused_layout_smoke.exe fused_layout_smoke.cu
./fused_layout_smoke.exe
~~~
