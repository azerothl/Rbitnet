# Llama 3.1 8B native CUDA prefill experiment (#234)

The `mmq-8b` profile is opt-in. The default engine policy and single-token
decode are unchanged. This is a prefill experiment on one Q4_K_M tensor
layout. Do not select it automatically for other checkpoints or families.

## Scope

- Keep the 256-token wide blocks and split the remainder into chunks of at
  most 128 tokens. Use the existing prefill path for unsupported tails.
- Pack Q8 activations on device. For the 26 layers selected by
  `mask:ffffffc0`, use Q4_K matrix multiplication for query, key, attention
  output and the gated MLP. Fuse gate, up and SiLU in a 64-token tile.
  A full 256-token block extends the fused pair to the first six layers.
  The kernel uses a single shared activation buffer.
- Use MMQ for 16 Q4_K and 14 Q6_K down projections per full 128- or
  256-token block. Keep tiled F32 attention on supported shapes.
- The Rust loader checks optional CUDA symbols and shape support. If an
  optimization is unavailable, the engine can keep an earlier path.
  The benchmark instead rejects dispatch counts that differ from this
  profile, including partial fallback. A bare `0` disables the Q4_K MMQ
  layer selectors. Use `0:64` to explicitly request layer zero.

## Windows run on 2026-12-16

Code `c596bee` based on `93b3c5e`. Only whitespace changed between
measurement and commit (Rust formatting and one trailing blank line in
a CUDA header). [Samples, hashes, logit comparisons and final
counters](measurements.json) identify the binaries used. Windows x64,
Ryzen 7 9800X3D, RTX 4080 SUPER, driver 610.88, CUDA 13.3, Rust 1.99.1.
All three runs used the same GGUF, 2048-token context, F32 KV, a warm
model and cold prefix. The control explicitly requests compensated TF32.
The MMQ profile changes multiple settings together, so this comparison
does not measure the effect of any single kernel.

| Engine | Input | Prefill p50 ms | Decode tok/s | HTTP p50 / p95 ms | SSE first text p50 / p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| llama.cpp b12893 | 64 | 16.5 | 116.2 | 595 / 597 | 42 / 65 |
| Rbitnet TF32x3 | 64 | 194 | 93.0 | 899 / 900 | 212 / 213 |
| Rbitnet MMQ | 64 | 98 | 93.4 | 799 / 820 | 113 / 114 |
| llama.cpp b12893 | 1024 | 131.7 | 100.5 | 844 / 851 | 156 / 164 |
| Rbitnet TF32x3 | 1024 | 2764 | 87.9 | 3510 / 3520 | 2786 / 2791 |
| Rbitnet MMQ | 1024 | 706 | 87.8 | 1452 / 1457 | 712 / 724 |

Each row has one HTTP warmup and three measured HTTP/SSE pairs with
64 output tokens per completion. The reported p95 is the maximum of
three trials. Decode throughput uses 64 divided by reported decode
seconds in all three modes. For llama.cpp the native per-second field
uses a different numerator. Its `cache_n` is zero throughout.
The peak global VRAM increases were 5311, 5386 and 5485 MiB respectively
for llama.cpp, TF32x3 and MMQ. Background desktop GPU use varied.

The first logit test stopped at a failed CUDA graph launch during an
NVIDIA driver reset (Windows event 153). No results from that run were
used. The identical retry passed before timing and a further run after
timing reproduced both comparisons. The largest scaled errors were
0.00262988 against TF32x3 and 0.00296918 against the narrower fused
profile. Neither comparison changed a top-1 prediction in 108 positions.
All 18 measured HTTP responses matched their own SSE replays. Both
Rbitnet configurations agreed on all six greedy text hashes. llama.cpp
agreed on all three short prompts and one of three long prompts.

[Legacy library check](legacy-dll.json) used a DLL without the optional
MMQ exports. For this fallback test only, put the MMQ flags into
`rbitnet_env` and use `--modes tensor --lengths 64 256 --repeats 1`.
Both requests completed and matched their SSE replays. The server
recorded 1824 tensor GEMM calls, zero MMQ calls and zero prefix hits.

The long case is 1.72 times the llama.cpp median HTTP latency.
The target in #234 is at most 1.20 times. The 1B model, Ollama,
concurrent sessions and the packaged release were outside this run.
The profile stays opt-in.

## Reproduction on Windows

Use a fresh PowerShell with no inherited `RBITNET_*` settings.
Follow the [manifest format](../../BENCHMARKS.md) with a single
`llama31-8b` model, F32 KV, context 2048, the matching tokenizer, a CUDA
`llama_gpu` server for prompt calibration and no `rbitnet_env` overrides.
The GGUF SHA-256 must be
`667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29`.
Point `rbitnet` at the newly built CLI and `cuda_quant_library` at the
newly built 64-bit DLL. The [benchmark script](../../../scripts/benchmark_llama_cuda_prefill.py)
defines the full opt-in profile in `MODES["mmq-8b"]`.

```powershell
cargo build --locked --release -p rbitnet-cli -p bitnet-server
./scripts/build_cuda_quant.ps1
$manifest = Get-Content -Raw ./manifest.json | ConvertFrom-Json
$env:RBITNET_TEST_GGUF = $manifest.models[0].gguf
$env:RBITNET_TOKENIZER = $manifest.models[0].tokenizer
$env:RBITNET_CUDA_QUANT_LIB = $manifest.cuda_quant_library
$env:RBITNET_MAX_SEQ = '2048'
$env:RBITNET_TEST_NATIVE_MMQ = 'mask:ffffffc0'
$env:RBITNET_TEST_NATIVE_MMQ_FUSED = '1'
$env:RBITNET_TEST_NATIVE_MMQ_FUSED_TILE = '64'
$env:RBITNET_TEST_NATIVE_MMQ_FUSED_SCOPE = 'all'
$env:RBITNET_TEST_NATIVE_MMQ_DOWN = 'all'
$env:RBITNET_TEST_NATIVE_MMQ_Q6K_TILE = '64'
cargo test --locked --release -p bitnet-core --lib optional_llama_8b_native_mmq -- --nocapture --test-threads=1
```

Check both `NATIVE_MMQ_LOGITS` lines for 108 positions and
`within_tolerance=true`. The test covers three token sequences at lengths
63, 64, 128, 256, 257 and 1024, each followed at six fixed positions.
The limits are zero top-1 changes, scaled absolute error below 0.003,
KL divergence at most 1e-5 and absolute NLL difference at most 0.001.
Only after both comparisons pass, run the HTTP and SSE benchmark.

```powershell
python scripts/benchmark_llama_cuda_prefill.py --manifest ./manifest.json --models llama31-8b --output ./target/llama-mmq --modes llama.cpp tensor mmq-8b --lengths 64 1024 --repeats 3
```

The counters below are per request. Q4_K totals include both projections
of each fused pair. The fused counter counts pairs. Each measured response
must contain 64 generated tokens and match its own SSE replay. Compare
greedy text hashes across engines separately from teacher-forced logits.

| Prompt tokens | Q4_K | Fused pairs | Q4_K down | Q6_K down |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 130 | 26 | 0 | 0 |
| 1024 | 568 | 128 | 64 | 56 |
