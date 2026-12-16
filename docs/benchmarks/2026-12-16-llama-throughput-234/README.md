# Llama CUDA prefill and decode on RTX 4080 SUPER

[Issue #234](https://github.com/azerothl/Rbitnet/issues/234) tracks HTTP latency with
a warm model and an empty prefix. This run compares the same optional MMQ settings
on the CUDA library from [#256](../2026-12-16-llama-mmq-234/README.md) and on
`3f50b22`. Both use one freshly built CLI. The reference DLL is the build measured
for #256, equivalent to `520890b` apart from formatting. The 1B profile is new
to the benchmark harness. The reference DLL already supported its individual
switches. Engine defaults have not changed.

## What changed

- Q4_K and Q6_K tiles stage 80 bytes of contiguous Q8 activations with five
  16-byte copies. The Q4_K zero-point correction uses an exactly representable
  FP32 sum computed once during packing.
- Full residual TF32x3 tiles read four aligned values at a time and write
  column-major WMMA output directly. Incomplete or unaligned tiles use the
  existing projection path. Verification keeps its previous projection policy.
- Tiled attention on the 8B model loads K and V in vectors and partitions
  the 16 key scores across lanes during the XOR reduction. The order of
  additions for a score stays the same. The 1B model uses its original attention.
- Resident decode with the Q4_K MMQ selector enabled specializes matrix-vector
  products for the 1B and 8B widths. It keeps one warp per row and preserves
  the FP32 accumulation order. Other shapes and unsupported layouts keep
  the generic kernel.

These changes extend the native path. They do not measure a full CUDA layer
via ggml. A decision about a ggml backend still requires that experiment.

## Numerical checks

[Forced logits](logits.json) cover three token sequences, six input lengths
(63, 64, 128, 256, 257 and 1024) and six positions per case. The SHA-256 of
all vocabulary logits, concatenated as little-endian FP32 values in test
order, matched the reference DLL exactly for each model. The comparisons
with compensated TF32 below use the original tolerances.

| Model | Reference | Max scaled error | Max KL | Max absolute NLL change | Top-1 changes |
| --- | --- | ---: | ---: | ---: | ---: |
| 1B | TF32x3 | 0.00059206 | 2.68e-9 | 0.00010469 | 0/108 |
| 8B | TF32x3 | 0.00262988 | 7.85e-9 | 0.00002197 | 0/108 |
| 8B | Narrower fused scope | 0.00296918 | 7.06e-9 | 0.00001499 | 0/108 |

The thresholds are scaled error below 0.003, KL at most 1e-5, absolute NLL
change at most 0.001 and no top-1 changes. The digest check targets the same
hardware and toolchain. These results do not imply identical logits across engines.

## GPU time on Llama 3.1 8B

[Nsight Systems results](profile.json) use a separate SM89 build with line
information. The optimized trace was taken before adding the 1B decode widths.
The graph trace used `--trace=cuda --cuda-graph-trace=node --sample=none`.
One request warmed the server. Two measured requests each used four 256-token
prefill blocks followed by 63 decode graphs with 225 matrix-vector launches
per graph. Prefill numbers are medians of sums per request. Decode numbers
are medians over 126 graphs. The output head that selects the first token
belongs to prefill in this trace. The HTTP comparison uses unprofiled builds.

| GPU work | Reference ms | Optimized ms |
| --- | ---: | ---: |
| Prefill, all kernels | 691.39 | 557.00 |
| Fused gate, up and SiLU | 201.79 | 172.25 |
| Other Q4_K MMQ | 156.49 | 133.90 |
| Q6_K MMQ | 70.85 | 63.09 |
| Residual TF32x3 | 125.86 | 75.21 |
| Tiled attention | 94.74 | 72.73 |
| Decode, all kernels per step | 11.27 | 10.24 |
| Matrix-vector products per step | 9.44 | 8.43 |
| Attention per step | 1.16 | 1.17 |

Kernel durations exclude CPU and idle time. The three MMQ kernels still
account for about 369 ms of the 557 ms GPU prefill. The fused MLP alone
costs 172 ms. This makes the projections the next priority for a comparison
with resident ggml CUDA operations.

## HTTP measurements

Windows x64, Ryzen 7 9800X3D, RTX 4080 SUPER, driver 610.88, CUDA 13.3,
Rust 1.99.1. All engines used the same GGUF per model, greedily generated
64 tokens with context 2048 and served one request at a time. Rbitnet and
llama.cpp b12893 used F32 KV. Ollama 0.40.22 used F16 KV and offloaded
all layers. Ollama was unloaded and preloaded before each measured request
to clear its prefix cache. Its reload was outside the measured interval.

In the two main series, one block consists of one warmup followed by three HTTP requests, each
replayed as a stream, at each length. The same three prompts per length
are reused across blocks. The order was llama.cpp, reference, optimized,
optimized, reference, llama.cpp. Each row aggregates six observations,
except the separate Ollama and TF32x3 controls with three each. P95 uses
nearest rank and therefore equals the maximum for these sample sizes.
TTFT is time to first nonempty text on a separate streaming request.
Decode throughput uses 64 divided by the reported decode seconds, following
the issue protocol. There are 63 decode steps after the initial prediction.
VRAM is the largest sampled global GPU memory increase across a block
including both lengths. Background use can affect that number.

The harness checks the full prompt count and 64 generated tokens,
`cache_n=0` for llama.cpp, and zero Rbitnet prefix hits. It checks every
MMQ warmup, HTTP request and stream for the expected counter deltas.
The four columns below count Q4_K projections, fused pairs within that
total, Q4_K down and Q6_K down.

| Model | Input | Q4_K | Fused | Q4 down | Q6 down |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1B | 64 | 80 | 16 | 0 | 0 |
| 1B | 1024 | 320 | 64 | 32 | 32 |
| 8B | 64 | 130 | 26 | 0 | 0 |
| 8B | 1024 | 568 | 128 | 64 | 56 |

### Repeated F32 comparison

[Per-request data, binary hashes and host load](repeat.json) include a
second series with the same DLLs, model files, prompt IDs and engine settings.
Before each model, the harness looked for four consecutive seconds with
system CPU usage below 40% and RAM usage below 84%. If that did not happen
within 35 seconds, it set the manifest thread count to 1 for both engines
for that model. This sets llama.cpp `-t` and `-tb`, and Rbitnet
`RAYON_NUM_THREADS`. The 8B series used one host thread and the
1B series used 16. Background activity still varied.
The reported CPU samples include the benchmark process itself.

| Model | Input | Engine | Prefill p50 ms | Decode tok/s | HTTP p50 / p95 ms | TTFT p50 / p95 ms | VRAM MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1B | 64 | llama.cpp | 6.7 | 477.6 | 160.6 / 173.2 | 21.8 / 31.8 | 1224 |
| 1B | 64 | Rbitnet reference | 14.0 | 432.5 | 172.8 / 183.2 | 17.8 / 31.4 | 1294 |
| 1B | 64 | Rbitnet optimized | 12.0 | 483.0 | 160.8 / 263.3 | 28.7 / 33.8 | 1294 |
| 1B | 1024 | llama.cpp | 29.1 | 413.9 | 211.3 / 218.6 | 33.6 / 163.8 | 1224 |
| 1B | 1024 | Rbitnet reference | 138.0 | 374.3 | 320.9 / 328.0 | 147.3 / 157.4 | 1294 |
| 1B | 1024 | Rbitnet optimized | 124.0 | 406.4 | 297.5 / 305.3 | 142.7 / 144.8 | 1294 |
| 8B | 64 | llama.cpp | 17.1 | 115.0 | 599.4 / 614.6 | 26.9 / 45.0 | 5312 |
| 8B | 64 | Rbitnet reference | 100.5 | 91.4 | 816.0 / 833.7 | 112.4 / 120.4 | 5646 |
| 8B | 64 | Rbitnet optimized | 78.5 | 98.9 | 744.9 / 780.3 | 92.5 / 105.1 | 5656 |
| 8B | 1024 | llama.cpp | 135.1 | 97.9 | 859.2 / 885.3 | 150.6 / 169.1 | 5312 |
| 8B | 1024 | Rbitnet reference | 715.5 | 85.6 | 1474.8 / 1537.7 | 732.5 / 762.5 | 5646 |
| 8B | 1024 | Rbitnet optimized | 575.0 | 95.7 | 1261.8 / 1271.8 | 593.3 / 611.6 | 5656 |

On the long 8B case, median prefill dropped 19.6% and median decode
throughput rose 11.9%. The HTTP gap shrank from 1.72× to 1.47× llama.cpp.
The optimized decoder delivered 97.8% of the llama.cpp rate. Prefill
remains 575.0 ms against 135.1 ms. The median request needs to lose
another 231 ms to reach 1.20× the 859.2 ms llama.cpp median. Short
requests improved 8.7% relative to the reference DLL.

For 1B, the long-prompt median fell 7.3% to 297.5 ms, or 1.41× llama.cpp
instead of 1.52×. Reaching the target would require another 44 ms. The
decoder reached 98.2% of the llama.cpp rate. Prefill still took 124.0 ms
against 29.1 ms. The 1B short-prompt median was within 0.2 ms of llama.cpp,
but a 263 ms outlier raised the optimized HTTP p95 and the median first
text time increased from 17.8 to 28.7 ms.

All 72 HTTP requests matched their streaming replays. Greedy text matched
the Rbitnet reference on 24/24 optimized requests and 14/24 llama.cpp
requests.

### Short-prompt check

A [separate replay](short.json) used the same three 64-token prompts
four times per block, 64 generated tokens, 16 host threads and one warmup
per block. The order was reference, optimized, optimized, reference.
All 48 responses matched the reference hashes and their SSE replays.
The 263 ms outlier and the increase in median first text time did not
recur in the larger sample. One optimized stream took 53.5 ms to first
text. The original measurements remain in the table above.

| 1B, 24 samples per DLL | Prefill p50 ms | Decode tok/s | HTTP p50 / p95 ms | TTFT p50 / p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Rbitnet reference | 15.0 | 438.4 | 177.0 / 183.3 | 30.3 / 31.6 |
| Rbitnet optimized | 12.0 | 484.8 | 159.5 / 164.9 | 28.4 / 29.9 |

### First series on a busy desktop

[Measurements and model hashes](matrix.json) include all runs with 16 host
threads per engine. Host CPU usage reached 100% and memory usage reached 94%.
For example, llama.cpp long-prompt prefill varied between block medians
of 134 and 734 ms on the 1B model. These conditions make its apparent
latency disadvantage unreliable. The results below are retained to show
the variability. They are unsuitable for declaring the 1.20× target met.

| Model | Input | Engine | Prefill p50 ms | Decode tok/s | HTTP p50 / p95 ms | TTFT p50 / p95 ms | VRAM MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1B | 64 | llama.cpp | 10.2 | 399.0 | 197.6 / 252.9 | 12.6 / 16.8 | 1271 |
| 1B | 64 | Ollama | 112.6 | 404.5 | 300.1 / 302.3 | 149.4 / 194.4 | 1167 |
| 1B | 64 | Rbitnet TF32x3 | 34.0 | 402.5 | 200.7 / 256.2 | 38.3 / 53.8 | 1431 |
| 1B | 64 | Rbitnet reference | 15.0 | 396.7 | 189.8 / 235.6 | 21.7 / 37.1 | 1311 |
| 1B | 64 | Rbitnet optimized | 13.0 | 449.1 | 163.9 / 173.5 | 17.2 / 18.4 | 1305 |
| 1B | 1024 | llama.cpp | 142.8 | 397.3 | 328.7 / 1294.0 | 368.4 / 1074.2 | 1271 |
| 1B | 1024 | Ollama | 127.8 | 437.7 | 307.1 / 314.5 | 182.9 / 186.2 | 1167 |
| 1B | 1024 | Rbitnet TF32x3 | 503.0 | 351.6 | 700.9 / 707.4 | 508.3 / 520.1 | 1431 |
| 1B | 1024 | Rbitnet reference | 143.0 | 354.6 | 341.1 / 374.8 | 157.2 / 177.3 | 1311 |
| 1B | 1024 | Rbitnet optimized | 128.5 | 376.5 | 317.7 / 374.3 | 142.5 / 166.9 | 1305 |
| 8B | 64 | llama.cpp | 59.8 | 105.3 | 691.6 / 793.2 | 80.8 / 128.1 | 5452 |
| 8B | 64 | Ollama | 115.7 | 112.6 | 699.0 / 713.9 | 140.0 / 167.0 | 5090 |
| 8B | 64 | Rbitnet reference | 102.0 | 86.1 | 855.3 / 900.4 | 107.7 / 126.1 | 5600 |
| 8B | 64 | Rbitnet optimized | 81.0 | 92.9 | 777.5 / 801.7 | 86.4 / 110.9 | 5526 |
| 8B | 1024 | llama.cpp | 299.7 | 91.9 | 1089.5 / 1343.4 | 306.9 / 863.3 | 5452 |
| 8B | 1024 | Ollama | 231.4 | 111.2 | 828.4 / 857.0 | 259.1 / 279.3 | 5090 |
| 8B | 1024 | Rbitnet reference | 738.0 | 82.1 | 1535.6 / 1586.4 | 746.2 / 764.2 | 5600 |
| 8B | 1024 | Rbitnet optimized | 591.0 | 90.2 | 1315.4 / 1343.1 | 614.3 / 637.8 | 5526 |

Rbitnet reduced median long-prompt latency by 14.3% on 8B and 6.8% on 1B
against its own reference. The optimized 8B response took 1.59× the
Ollama time on the long case. The corresponding 1B ratio was 1.03×.
All 90 HTTP replies agreed with their own streaming replays. Greedy text
hashes matched the Rbitnet reference on 24/24 optimized requests,
14/24 llama.cpp requests and 7/12 Ollama requests. These comparisons
use the same prompts across engines. They do not measure answer quality.

## Boundary and streaming checks

The [server check](check_stream.py) passed on
[Llama 3.2 1B](mmq-1b.json) and [Llama 3.1 8B](mmq-8b.json).
Requests with 63, 64, 128, 256 and 257 input tokens returned exactly seven
tokens. The 63-token case recorded no MMQ calls. The 257-token case used
one full MMQ block and a fallback tail. With a 16-token budget, HTTP and
SSE returned identical text and `length`. A stop string taken from the
output produced the same truncated prefix and `stop` in both interfaces.

For each model the client disconnected after the first visible text with
a 512-token budget. Only one decode graph replay was observed. The counter
was stable at 350 and 700 ms. The next 16-token request reproduced the
original text and used 15 graph replays. This tests single-request recovery
on the release-mode CLI and multi-architecture DLL. It does not qualify
concurrent sessions or a packaged Windows release.

## Try the optimized server

Until the default policy is qualified, use an explicit profile. The 1B
profile is for Llama 3.2 1B Instruct Q4_K_M and the 8B profile is for
Llama 3.1 8B Instruct Q4_K_M. The following example reads one model from
the manifest described below, verifies the GGUF, and only sets options in
the child process. Run it at the repository root with the Python benchmark
dependencies installed. Use a fresh shell and the optimized DLL.

```powershell
@'
import json, os, subprocess, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from benchmark_llama_cuda_prefill import MODES, validate_mmq_selection
cfg = json.loads(Path("manifest.json").read_text(encoding="utf-8-sig"))
model, = cfg["models"]
profile = {"llama31-8b": "mmq-8b", "llama32-1b": "mmq-1b"}[model["id"]]
validate_mmq_selection([profile], [model], cfg.get("rbitnet_env"))
env = {k: v for k, v in os.environ.items() if not k.startswith("RBITNET_CUDA_PREFILL")}
env.update(RBITNET_BACKEND="cuda", RBITNET_MODEL=model["gguf"],
           RBITNET_TOKENIZER=model["tokenizer"], RBITNET_MAX_SEQ="2048",
           RBITNET_CUDA_QUANT_LIB=cfg["cuda_quant_library"],
           RBITNET_KV_QUANT="f32", RBITNET_BIND="127.0.0.1:18094", **MODES[profile])
subprocess.run([cfg["rbitnet"], "serve"], env=env, check=True)
'@ | python -B -
```

## Reproduce

Use the [benchmark manifest](../../BENCHMARKS.md) with the pinned GGUF
and tokenizer hashes in the JSON reports, context 2048, the CUDA llama.cpp
server and no `rbitnet_env`. Select one model per invocation. Use the same
tokenizer on both runs. Build the reference DLL from `520890b` and the
optimized DLL from `3f50b22` in separate checkouts using
`./scripts/build_cuda_quant.ps1`. Build the CLI once using
`cargo build --locked --release -p rbitnet-cli -p bitnet-server`.
Set `cuda_quant_library` in each manifest to the corresponding absolute DLL
path. Run the tests below from the optimized checkout in a fresh shell.
Use the same model for both invocations. First obtain its digest on the
reference DLL, then set `RBITNET_TEST_NATIVE_MMQ_SHA256` to that value for
the optimized DLL. The 8B comparison prints two passing score lines. The
1B comparison prints one.

```powershell
$manifest = Get-Content -Raw ./manifest.json | ConvertFrom-Json
$model = $manifest.models[0]
$env:RBITNET_TEST_GGUF = $model.gguf
$env:RBITNET_TOKENIZER = $model.tokenizer
$env:RBITNET_MAX_SEQ = '2048'
$env:RBITNET_CUDA_QUANT_LIB = $manifest.cuda_quant_library
if ($model.id -eq 'llama31-8b') {
    $profile = 'mmq-8b'
    $env:RBITNET_TEST_NATIVE_MMQ = 'mask:ffffffc0'
    $env:RBITNET_TEST_NATIVE_MMQ_FUSED = '1'
    $env:RBITNET_TEST_NATIVE_MMQ_FUSED_TILE = '64'
    $env:RBITNET_TEST_NATIVE_MMQ_FUSED_SCOPE = 'all'
    $env:RBITNET_TEST_NATIVE_MMQ_DOWN = 'all'
    $env:RBITNET_TEST_NATIVE_MMQ_Q6K_TILE = '64'
    cargo test --locked --release -p bitnet-core --lib optional_llama_8b_native_mmq -- --nocapture --test-threads=1
} elseif ($model.id -eq 'llama32-1b') {
    $profile = 'mmq-1b'
    $env:RBITNET_TEST_NATIVE_MMQ_1B = 'ffff'
    cargo test --locked --release -p bitnet-core --lib optional_llama_1b_native_mmq -- --nocapture --test-threads=1
} else {
    throw 'Select the pinned llama31-8b or llama32-1b model'
}
if ($LASTEXITCODE -ne 0) { throw 'Logit comparison failed' }
```

Only time a passing configuration. Use distinct output directories for each
block. The benchmark defines both profiles in
[`MODES`](../../../scripts/benchmark_llama_cuda_prefill.py). Use
`--modes llama.cpp` for the two reference blocks and `--modes $profile`
for each Rbitnet block. For Ollama, provide the matching local model name,
an empty server reserved for this benchmark and its PID, then use
`--modes ollama --ollama-repeats 3`.

```powershell
python scripts/benchmark_llama_cuda_prefill.py --manifest ./manifest.json --models $model.id --modes $profile --lengths 64 1024 --repeats 3 --output ./target/measure-$profile
python docs/benchmarks/2026-12-16-llama-throughput-234/check_stream.py --manifest ./manifest.json --model $model.id --profile $profile --output ./target/check-$profile
```
