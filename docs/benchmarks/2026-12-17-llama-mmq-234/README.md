# Faster Llama MMQ prefill on RTX 4080 SUPER

[Issue #234](https://github.com/azerothl/Rbitnet/issues/234) tracks warm HTTP
latency with a cold prefix. This comparison uses the [previous MMQ
implementation](../2026-12-16-llama-throughput-234/README.md) at `6215f81`
and the CUDA changes in `9a9cca3`. The reference DLL is the one built for
`3f50b22`. Only benchmark documentation changed between that build and
`6215f81`. The two DLLs used the same release CLI and the same opt-in
`mmq-8b` and `mmq-1b` settings.

## What changed

- In the Q4_K projection and fused gate/up/SiLU kernels, four lanes share
  a weight row. Each lane loads its two packed words directly into registers.
  The low and high nibbles serve two consecutive groups. Both kernels now
  use the same zero-point correction and FP32 accumulation helper.
- The Q6_K down projection loads half a 256-column superblock per iteration
  and reuses the packed values across two 64-column tiles. It still accepts
  2-byte-aligned rows and preserves the order of the four partial sums.
- The pack kernel writes Q8 activations by pass, 64-column group, token,
  then subgroup. Each token contributes 80 bytes to the tile. Threads can
  copy contiguous 16-byte vectors into shared memory. Packing uses 128
  columns per block and the existing scratch allocation. Non-MMQ calls
  retain the previous layout.

The changes keep layer selection, tile sizes, residual passes, FMA order,
decode kernels and defaults unchanged. The MMQ path requires SM80 or later.
The Windows release build compiled for SM75, SM80, SM86 and SM89 with
compute_80 PTX. Runtime checks here cover SM89 only.

## Correctness

[Teacher-forced logits](logits.json) matched the old MMQ path bit for bit
on the same GPU and toolchain. The test hashes the full vocabulary in FP32
at 108 positions per model, using three sequences, lengths 63, 64, 128,
256, 257 and 1024, and six positions per case. Both builds passed before
profiling or measuring HTTP latency.

| Model | Comparison | Max scaled error | Max KL | Max absolute NLL change | Top-1 changes |
| --- | --- | ---: | ---: | ---: | ---: |
| 8B | TF32x3 | 0.00262988 | 7.85e-9 | 0.00002197 | 0/108 |
| 8B | Narrower fusion scope | 0.00296918 | 7.06e-9 | 0.00001499 | 0/108 |
| 1B | TF32x3 | 0.00059206 | 2.68e-9 | 0.00010469 | 0/108 |

Limits are scaled error below 0.003, KL up to 1e-5, absolute NLL
change up to 0.001 and zero top-1 changes. The bitwise comparison
applies between the two Rbitnet MMQ libraries only.

The [standalone CUDA test](equivalence.cu) compares reference and optimized
packers and kernels on synthetic data. It covers both 32- and 64-token
tiles, 64/128/256-token inputs, zero activations, padded rows with minimal
alignment, uneven Q6_K splits, partial sums and reduced outputs. All 74 comparisons
passed, including 71,991,296 bit-identical finite FP32 outputs. The guard
bands remained intact.

[Server checks](stream.json) passed on both models for 63, 64, 128, 256
and 257 input tokens. HTTP and SSE agreed on a 16-token budget, text stops
matched the expected prefix, and graph counters stopped after one replay
on disconnect. The following request recovered the original response with
15 replays. The release bitnet-core suite passed 286 tests with six ignored.
All 17 Python benchmark tests passed.

## GPU profile on Llama 3.1 8B Q4_K_M

[Nsight Systems 2026.1.3](profile.json) measured one warmup and three
requests per capture with 1024 input and 64 output tokens. Each request
ran four 256-token prefill blocks and 63 decode graphs with 225 matrix-vector
launches per graph. The first output projection belongs to prefill.
The table reports medians of per-request sums in milliseconds. Each sum
is computed before the median. Durations exclude idle and host time.

| Prefill work | Reference | Optimized | Time saved |
| --- | ---: | ---: | ---: |
| Fused Q4_K gate/up/SiLU | 166.40 | 126.17 | 24.2% |
| Other Q4_K MMQ including down | 131.43 | 84.18 | 35.9% |
| Q6_K MMQ down | 61.28 | 32.44 | 47.1% |
| Three MMQ kernels | 359.39 | 242.12 | 32.6% |
| All Q8 packing | 10.90 | 11.09 | −1.7% |
| Residual TF32x3 | 76.33 | 75.18 | 1.5% |
| Tiled attention | 71.14 | 70.21 | 1.3% |
| All prefill kernels | 548.36 | 428.37 | 21.9% |

The first reference capture preceded a Windows session interruption.
Repeating it afterwards with the same DLL gave 352.40 ms for MMQ and
529.29 ms for all prefill kernels. Against that repeat the candidate
saves 31.3% on MMQ and 19.1% on GPU prefill. Both HTTP series ran after
the interruption.

The fused kernel still takes 126 ms. It accounts for about half of MMQ
time. The residual TF32x3 and attention kernels together take another
145 ms. GPU sums are separate from the server timings below.

The intermediate SM89 experiments helped select the implementation.
Keeping weights in registers with the original activation layout took
259 ms across the three MMQ kernels. Grouping the activations brought
that figure to 236 ms in a development build. An eight-warp fused kernel
took the total back to 245 ms. A register-limited experiment produced an
incomplete trace and was excluded. Only the full multi-architecture build
appears in the optimized column above and in the HTTP results.

## HTTP measurements

Windows x64, Ryzen 7 9800X3D, RTX 4080 SUPER, driver 610.88, CUDA 13.3,
Rust 1.99.1 and llama.cpp b12893. The servers ran one at a time with
one request in flight, context 2048, the same Q4_K_M GGUF per model,
F32 KV and greedy sampling. Each used one configured host thread
(`-t 1 -tb 1` or `RAYON_NUM_THREADS=1`). Every block used a fresh server.
Each input length had one warmup plus four measured prompts. Each HTTP
request was replayed as a separate stream. TTFT measures time to first
nonempty content in that stream. Decode rate follows the issue convention
of 64 tokens divided by reported decode seconds, with 63 steps after the
initial prediction. P95 uses nearest rank.

The harness verified the full prompt count, 64 output tokens, zero prefix
hits on Rbitnet and `cache_n=0` on llama.cpp. Each Rbitnet block replayed
1134 graphs with zero chat errors. Per-request MMQ counters were checked
for warmups, HTTP and SSE. The Q4_K count includes the projections in the
fused pairs and excludes the separate Q4_K down count.

| Model | Input | Q4_K | Fused pairs | Q4 down | Q6 down |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8B | 64 | 130 | 26 | 0 | 0 |
| 8B | 1024 | 568 | 128 | 64 | 56 |
| 1B | 64 | 80 | 16 | 0 | 0 |
| 1B | 1024 | 320 | 64 | 32 | 32 |

The [first series](measurements.json) ran llama.cpp, reference, optimized,
optimized, reference and llama.cpp. Several blocks saw near-100% host CPU
usage. The [repeat](repeat.json) reversed the positions of llama.cpp and
the optimized build. Both series kept the four prompt fixtures per length,
the model files, thread count and binaries fixed. The table pools all
16 observations per row, including the busy periods. The prompts are
repeats of four inputs, so these numbers describe this workload only.
P95 is the maximum of the 16 observations. VRAM is the largest sampled
increase in global GPU memory over a block including both lengths.
It includes unrelated GPU activity. The JSON files also contain process
settings, SHA-256 hashes, per-block host load and per-request timings.

| Model | Input | Engine | Prefill p50 ms | Decode tok/s | HTTP p50 / p95 ms | TTFT p50 / p95 ms | VRAM MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8B | 64 | llama.cpp | 17.1 | 111.1 | 612.3 / 627.8 | 23.5 / 60.0 | 5345 |
| 8B | 64 | Rbitnet reference | 75.5 | 101.5 | 721.5 / 763.4 | 80.5 / 111.4 | 5539 |
| 8B | 64 | Rbitnet optimized | 71.5 | 99.5 | 723.7 / 832.4 | 77.7 / 94.9 | 5523 |
| 8B | 1024 | llama.cpp | 134.3 | 96.8 | 866.9 / 1262.7 | 149.2 / 162.8 | 5345 |
| 8B | 1024 | Rbitnet reference | 560.0 | 95.6 | 1244.0 / 1288.0 | 576.0 / 598.4 | 5539 |
| 8B | 1024 | Rbitnet optimized | 438.5 | 94.3 | 1131.8 / 1268.0 | 458.5 / 479.0 | 5523 |
| 1B | 64 | llama.cpp | 7.1 | 457.3 | 158.6 / 499.2 | 14.6 / 50.3 | 2822 |
| 1B | 64 | Rbitnet reference | 12.0 | 475.8 | 156.5 / 210.2 | 16.7 / 60.8 | 1294 |
| 1B | 64 | Rbitnet optimized | 11.0 | 474.1 | 160.0 / 176.0 | 24.3 / 27.7 | 1295 |
| 1B | 1024 | llama.cpp | 27.0 | 403.3 | 215.4 / 305.5 | 44.5 / 99.5 | 2822 |
| 1B | 1024 | Rbitnet reference | 122.0 | 395.1 | 303.4 / 481.2 | 132.5 / 171.8 | 1294 |
| 1B | 1024 | Rbitnet optimized | 101.0 | 397.5 | 278.1 / 425.8 | 119.0 / 133.5 | 1295 |

The 8B long-prompt median prefill fell 21.7%, from 560.0 to 438.5 ms.
That corresponds to 1,829 and 2,335 input tokens per second, compared
with 7,627 for llama.cpp. Time to first text fell 20.4% and median
HTTP latency fell 9.0%. The HTTP gap went from 1.435× to 1.305× llama.cpp.
Reaching 1.20× still requires removing about 91 ms from the median.

The 8B long-prompt prefill gain was 20.6% in the first series and 23.9%
in the repeat. The short case was more sensitive to other work. Its HTTP
median increased 6.5% in the first series and dropped 3.1% in the repeat.
The pooled short median increased 0.3% and its p95 rose 9.0%. The repeat
had block median CPU loads of 27–43%, compared with 60–100% initially.
The short-prompt decode rate fell 6.8% in the first series and rose 2.1%
in the repeat. These data do not establish a speedup for short responses.

On the 1B model, long prefill fell 17.2% from 122.0 to 101.0 ms.
The two series measured improvements of 17.0% and 17.7%. Median long
HTTP latency fell from 303.4 to 278.1 ms, or 1.29× llama.cpp instead
of 1.41×. Another 20 ms would put the median at 1.20×. The short case
was less consistent. Median HTTP latency increased 2.2% and time to
first text rose from 16.7 to 24.3 ms despite faster prefill. The high
1B llama.cpp global VRAM reading in the first series also warrants
caution. It fell to 1,223 MiB in the repeat.

All 192 HTTP responses matched their individual streaming replays.
Optimized greedy text matched the Rbitnet reference on 64/64 requests.
The llama.cpp text matched Rbitnet on 40/64. Pooled median decode rates
were within 2% of the Rbitnet reference in all four cases, though the
first 8B short series exceeded the 5% loss threshold in isolation.

These measurements support keeping the native changes in the two opt-in
profiles. They leave [#234](https://github.com/azerothl/Rbitnet/issues/234)
open. This comparison uses the local Windows release CLI with the two
CUDA DLLs. A full resident ggml layer comparison, a packaged candidate
run and a new Ollama comparison remain separate work. The results apply
to the tested Llama profiles and make no claim for Qwen or other GPUs.

## Reproduce

Use the [benchmark manifest](../../BENCHMARKS.md) with the model, tokenizer
and binary identifiers from [the first series](measurements.json). Set
`context` to 2048 and `threads` to 1, with no custom `rbitnet_env`. Use a
clean shell. Build the reference and candidate DLLs in separate checkouts
using `./scripts/build_cuda_quant.ps1` and point `cuda_quant_library` to
the appropriate DLL in each manifest. Build a single CLI with
`cargo build --locked --release -p rbitnet-cli -p bitnet-server`.

Run the [logit commands](../2026-12-16-llama-throughput-234/README.md#reproduce)
per model and DLL before benchmarking. Supply the reference digest via
`RBITNET_TEST_NATIVE_MMQ_SHA256` for the candidate. To run the standalone
test in a Developer PowerShell, set `$ref` to the root of the reference
checkout and run from the candidate checkout.

```powershell
$dir = "docs/benchmarks/2026-12-17-llama-mmq-234"
nvcc -O3 -std=c++17 -arch=sm_89 -I "$ref/native/cuda_quant/include" `
  -I "$ref/native/cuda_quant/src" -I "$PWD/native/cuda_quant" `
  -Xcompiler "/MD /EHsc" -lcudart -lcublas -o ./target/mmq-check.exe "$dir/equivalence.cu"
if ($LASTEXITCODE -ne 0) { throw 'CUDA test build failed' }
./target/mmq-check.exe
if ($LASTEXITCODE -ne 0) { throw 'CUDA comparison failed' }
```

For each block use the appropriate manifest and a distinct output directory.
Use `llama31-8b` with `mmq-8b`, `llama32-1b` with `mmq-1b`, or `llama.cpp`
as the mode for the corresponding llama.cpp block. Run the stream check
on each candidate MMQ profile.

```powershell
python scripts/benchmark_llama_cuda_prefill.py --manifest ./manifest.json --models llama31-8b --modes mmq-8b --lengths 64 1024 --repeats 4 --output ./target/8b-candidate-1
python docs/benchmarks/2026-12-16-llama-throughput-234/check_stream.py --manifest ./manifest.json --model llama31-8b --profile mmq-8b --output ./target/stream
```

For kernel timings, run the same Rbitnet server under `nsys profile`
with `--trace=cuda --sample=none --cuda-graph-trace=node`, with one
1024-token warmup followed by three 1024-token prompts. Export to SQLite.
Group non-graph kernel durations by request and short name, and decode
graph kernels by correlation ID. Check the launch and graph counts before
taking medians. Leave the profiler off during the HTTP measurements.
