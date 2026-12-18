# Qwen4-35B-A3B CUDA prompt batching

The hybrid path now selects the existing grouped IQ kernels automatically
on the tested 35B-A3B expert layout for batches of 16 or more tokens. A
GPU schedule maps the selected experts to their original token and slot.
Up to eight tokens share a decoded row. Each token keeps its FP32 FMA
sequence and the final reduction visits the eight slots in their original
order. The down projection uses four warps per block. Eligible Qwen4
dense projections also use eight-token tiles in automatic mode.

With all expert layers placed and GPU PLE available, the 40-layer,
2048-wide model tries 128 tokens per chunk. If the stack refuses the
batch before advancing state, the existing fallback splits it into
chunks of at most 32. The final prompt token still uses the scalar path.
Small tails below 16 use the ungrouped expert path in automatic mode.

[llama.cpp b13001](https://github.com/ggml-org/llama.cpp/blob/fb8774a79/ggml/src/ggml-cuda/mmq.cu)
also maps token slots to experts. Its MMQ path quantizes activations,
including a fast path for gate/up inputs shared by multiple experts.
Rbitnet keeps full-precision activations here. This change only addresses
weight reuse and dispatch. A full IQ-by-quantized-activation matrix product
would need a separate numerical comparison.

## Use the same tuning on Windows CUDA v0.3.1

In a fresh PowerShell session with the model and tokenizer configured,
set these variables before starting the released server. The first is the
backend selector. The other five enable the manual profile.

```powershell
$env:RBITNET_BACKEND = 'hybrid'
$env:RBITNET_QWEN4_CUDA_GROUPED_EXPERTS = '1'
$env:RBITNET_QWEN4_CUDA_CHUNK_TOKENS = '128'
$env:RBITNET_QWEN4_CUDA_GROUPED_EXPERT_TILE = '8'
$env:RBITNET_QWEN4_CUDA_DENSE_TOKEN_TILE = '8'
$env:RBITNET_QWEN4_CUDA_GROUPED_DOWN_WARPS = '4'
```

The manual profile also groups small tails. On the new build, leave all
five tuning variables unset for automatic selection. To restore the
previous defaults set only `RBITNET_QWEN4_CUDA_GROUPED_EXPERTS=0`
and restart. Explicit `=1` preserves manual mode and its original defaults.

## Numerical checks

The reference is the v0.3.1 code with the added test and the released
Windows CUDA library. Its digest matched the manual profile, the new
automatic build and the new build with grouping disabled. The test hashes
all finite FP32 vocabulary logits as little-endian bytes. It covers two
sequences at 16, 32, 33, 64, 128, 129, 130, 256, 513 and 1024 prompt
tokens and two following teacher-forced predictions each, for 60 positions.

Build with `./scripts/build_cuda_quant.ps1` and
`cargo build --locked --release -p bitnet-server`. Set `RBITNET_TEST_GGUF`
to shard one, `RBITNET_TOKENIZER` to tokenizer.json and
`RBITNET_CUDA_QUANT_LIB` to the corresponding DLL. Run each configuration
in a separate process. The exact digest is specific to this model, device
and toolchain.

```powershell
$env:RBITNET_MAX_SEQ = '2048'
$env:RBITNET_TEST_QWEN4_SHA256 = '09a52a3ea69b1b4974d065b3a5ab482b8d72d07c8ab0b8e17997626502767203'
cargo test --locked --release -p bitnet-core --lib qwen4_prefill_digest -- --ignored --nocapture --test-threads=1
```

## HTTP benchmark

Windows x64, Ryzen 7 9800X3D, RTX 4080 SUPER 16 GB, driver 610.88.
Both servers loaded the same Unsloth Qwen4-35B-A3B UD-IQ2_XXS shards.
Rbitnet used the default hybrid VRAM budget with all 40 expert layers,
414 dense projections and the output head on CUDA. llama.cpp CUDA b13001
used `-ngl 999 -fit off -ot per_layer_token_embd=CPU -c 2048 -ctk f32 -ctv f32 -np 1 -fa on`.
Both used a context of 2048, greedy sampling, one request at a time,
no MTP and no prefix hits.

[Prompts](prompts.json) are keyed by input length. The 64/512/1024 series
uses repeated coding instructions. The other series uses Python, Rust and
report writing prompts with the chat template already applied. For each
server and series, warm up once with the shortest input and eight output
tokens, then repeat the three prompts in table order three times. The
first series ran the new build before the reference, the second in reverse.
llama.cpp ran last in each. The v0.3.1 manual profile ran separately on
the first series only.

Rbitnet used `/v1/chat/completions`, a single user message, raw format,
`RBITNET_CHAT_TEMPLATE={user}`, `RBITNET_PREFIX_KV=0` and `RBITNET_KV_POOL=0`.
llama.cpp used `/completion` with token IDs from the same tokenizer and
`cache_prompt=false`. Validate prompt and output counts, one Rbitnet
inference and GPU activity, and zero cache hits. [Raw timings and hashes](results.json)
include the warm-model samples only. VRAM is sampled total GPU usage
after each request, including background applications.

Medians below use three repetitions per input. Generation rate divides
output count by reported decode seconds. HTTP time is client wall time
without streaming. The two servers use different HTTP endpoints.

| Input | Output | Engine | Prefill ms | Input tok/s | Decode tok/s | HTTP ms |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 64 | 64 | v0.3.1 | 215.0 | 297.7 | 90.4 | 928.7 |
| 64 | 64 | Automatic | 122.0 | 524.6 | 90.5 | 835.6 |
| 64 | 64 | llama.cpp | 70.3 | 910.1 | 129.0 | 596.3 |
| 512 | 64 | v0.3.1 | 1598.0 | 320.4 | 88.6 | 2326.1 |
| 512 | 64 | Automatic | 790.0 | 648.1 | 89.8 | 1515.3 |
| 512 | 64 | llama.cpp | 135.3 | 3785.1 | 126.7 | 663.8 |
| 1024 | 64 | v0.3.1 | 3201.0 | 319.9 | 89.6 | 3942.1 |
| 1024 | 64 | Automatic | 1568.0 | 653.1 | 89.0 | 2297.0 |
| 1024 | 64 | llama.cpp | 225.0 | 4550.6 | 124.7 | 740.2 |
| 420 | 128 | v0.3.1 | 1329.0 | 316.0 | 89.6 | 2766.7 |
| 420 | 128 | Automatic | 666.0 | 630.6 | 90.1 | 2093.8 |
| 420 | 128 | llama.cpp | 122.0 | 3442.5 | 123.2 | 1189.4 |
| 414 | 128 | v0.3.1 | 1301.0 | 318.2 | 89.0 | 2743.1 |
| 414 | 128 | Automatic | 648.0 | 638.9 | 89.4 | 2089.3 |
| 414 | 128 | llama.cpp | 119.1 | 3476.6 | 124.2 | 1184.1 |
| 470 | 128 | v0.3.1 | 1480.0 | 317.6 | 88.6 | 2931.3 |
| 470 | 128 | Automatic | 731.0 | 643.0 | 90.0 | 2161.4 |
| 470 | 128 | llama.cpp | 124.4 | 3777.5 | 123.9 | 1184.7 |

At 1024 input tokens the median prefill fell by 51.0% and the full
request by 41.7%. Decode stayed near 89 tokens/s. The manual profile
on the published server took 1576 ms for prefill. The automatic build
still took 7.0 times as long as llama.cpp for prefill, down from 14.2.

Across the nine chat requests, median prefill was 1329 ms on v0.3.1,
666 ms on the automatic build and 122 ms on llama.cpp. All 18 measured
automatic responses matched the reference Rbitnet text exactly. The
engines can produce different continuations, so decode timings compare
equal output lengths, not identical token sequences. These results cover
one GPU and one quantization.
