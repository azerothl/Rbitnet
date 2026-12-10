# BitNet I2_S forced-prefix logits on CPU

The Microsoft BitNet and RbitNet runs use the same I2_S tensor payload and
identical prompt IDs. The Microsoft copy adds the `tokenizer.ggml.pre=llama3`
metadata entry. The RbitNet build uses main at `fb4dc7e`. The [report](report.json)
records revisions, payload and input hashes, and the aggregate measurements.
The original prompt lengths are 58, 214 and 1,779 tokens.

## Logits with a fixed prefix

For each of 32 generation steps, both engines consume the IDs selected by
Microsoft with Flash Attention enabled. They capture logits before selecting the
next token. The Microsoft F16 and F32 cache controls with Flash Attention
produce identical logits on the 58- and 214-token prompts. Its CPU Flash
Attention passes keys and values through F16 in both cache configurations.

| Comparison | Input | Same argmax | First difference, zero-based | Reference / RbitNet top-1 margin at difference |
|---|---:|---:|---:|---:|
| I8 activations, Microsoft Flash auto | 58 | 31/32 | 0 | 0.0761 / 0.1094 |
| F32 activations, Microsoft Flash auto | 58 | 32/32 | — | — |
| Q8_K activations, Microsoft Flash auto | 58 | 32/32 | — | — |
| I8 activations, Microsoft Flash auto | 214 | 31/32 | 0 | 0.0744 / 0.0399 |
| F32 activations, Microsoft Flash auto | 214 | 31/32 | 14 | 0.0665 / 0.1433 |
| Q8_K activations, Microsoft Flash auto | 214 | 30/32 | 0 | 0.0744 / 0.0680 |
| I8 activations, Microsoft Flash disabled | 214 | 32/32 | — | — |

At each listed disagreement, each engine ranks the other's choice second. On
the 214-token prompt, disabling Microsoft Flash Attention changes one Microsoft
argmax over the shared prefix, at step zero. The first RbitNet I8 logit RMSE
falls from 0.1443 to 0.1166 using that comparison.

At prefill position 213, the initial attention normalization is bit-identical.
The largest Q/K/V difference before rotary position encoding is 1.91e-6 and the
largest rotary difference is 6.53e-5. The RbitNet I8 attention output differs by
7.27e-3 from Microsoft Flash and by 1.53e-5 from the path with Flash disabled.
At the end of the first layer, the maximum difference is 1.23 and 3.05e-5
respectively. The maximum difference on layer 1's output is 2.72 even with
Flash disabled. Both trace exporters reproduced their standalone logits bit
for bit.

## Greedy generation

Microsoft with and without Flash Attention gives different sequences on the
58- and 214-token prompts. RbitNet I8 agrees on all 32 IDs in each prompt when
Microsoft Flash Attention is disabled. At 1,779 tokens, Microsoft yields the
same 32 IDs in both attention modes. RbitNet's default path matches the first
26. `RBITNET_ATTN_EXACT=1` matches all 32. The 58- and 214-token prompts already
use the dense score path in RbitNet, whose online grouped attention starts at
256 tokens.

The eight archived conversation histories were then replayed independently with
identical prompt IDs, I8 plus exact dense attention in RbitNet, and F32 KV
with Flash disabled in Microsoft. Six turns match all 32 IDs. At turn five
(1,108 prompt tokens), the first 13 IDs match. At turn six (1,331 prompt
tokens), the first 31 IDs match. The [report](report.json) includes the first
disagreeing logit row for both turns. The exact-attention setting improves
parity on the 1,779-token case and still leaves discrepancies across the
conversation.

These cases show where the choice of attention kernel changes the result. Issue
[#188](https://github.com/azerothl/Rbitnet/issues/188) also tracks the full
conversation and agent workloads and the TQ2_0 comparison.

## One-server HTTP check with exact dense attention

The eight-turn conversation and eight-step agent workload ran with one warmup
and one client. The server used I8 activations on CPU, four decode workers,
16 Rayon threads, a 4,096-token capacity and prefix reuse.

The server's decode timer gives 21.74–24.06 tok/s across the conversation.
Turn eight reaches 1,786 prompt tokens at 21.81 tok/s, 90.6% of turn one,
with 4,090 ms prefill. The eighth agent step reaches 22.88 tok/s with
1,376 ms prefill. All conversation and agent measurements exceed 20 tok/s
by the server decode timer. The historical estimator that subtracts prefill
from total HTTP time gives 17.76 tok/s on turn eight and drops below 20 tok/s
on turns five through eight. The report retains both timings.

The historical llama.cpp TQ2_0 control agrees on all 32 IDs for the 58-token
case. It differs from RbitNet's first generated ID at 214 and 1,779 tokens,
including the exact-attention 1,779-token run. Issue #188 keeps that separate
cross-quantization criterion open.


## Reproduce with local rendered prompts

Build the [Rust example](../../../crates/bitnet-core/examples/probe_bitnet_i2s_logits.rs)
with `cargo build --locked --release -p bitnet-core --example probe_bitnet_i2s_logits`.
Build the [Microsoft capture](microsoft-oracle.cpp) in a Windows developer shell
with LLVM and a CPU-only static Release checkout of the pinned Microsoft
revision. The script expects static libraries below `BITNET_SOURCE/build-static`.

```powershell
$bench = 'docs/benchmarks/2026-12-10-bitnet-i2s-logits'
New-Item -ItemType Directory -Force target/i2s-logits | Out-Null
& "$bench/build-microsoft-oracle.cmd" 'path/to/BitNet' 'target/i2s-logits/microsoft-oracle.exe'
```

Encode the rendered prompt with the model tokenizer, including its required BOS,
and save the decimal IDs as whitespace-separated text to `$inputIds`. Pass
the same input file, the original `$rbitModel`, the metadata-adjusted
`$microsoftModel` and the tokenizer path `$tokenizer` to the captures.

```powershell
$work = 'target/i2s-logits'
& "$work/microsoft-oracle.exe" $microsoftModel $inputIds "$work/reference.bin" 32 |
    Set-Content -Encoding ascii "$work/reference.json"
$reference = Get-Content -Raw "$work/reference.json" | ConvertFrom-Json
($reference.selected_ids -join ' ') | Set-Content -Encoding ascii "$work/forced.ids"

$env:RBITNET_EXECUTION_PROFILE = 'off'
$env:RBITNET_I2S_I8 = '1'
$env:RAYON_NUM_THREADS = '8'
$env:RBITNET_I2S_BATCH_THREADS = '4'
$probe = 'target/release/examples/probe_bitnet_i2s_logits.exe'
& $probe $rbitModel $tokenizer $inputIds "$work/rbitnet.bin" 32 "$work/forced.ids" |
    Set-Content -Encoding ascii "$work/rbitnet.json"
python -B scripts/compare_bitnet_i2s_logits.py --reference "$work/reference" --rbitnet "$work/rbitnet"
```

Run each activation mode in a fresh process. To compare F32 activations, set
`RBITNET_I2S_I8=0`. For Q8_K, unset `RBITNET_I2S_I8` and set
`RBITNET_I2S_Q8K=1`. The Microsoft CLI accepts `--kv-f32`,
`--no-flash` and an optional `--trace DIRECTORY` with a one-step,
at-most-512-token prompt. Omit the forced IDs file to run greedy generation.
The comparison script requires NumPy and emits aggregate statistics. Keep the
capture inputs and binary logits with the private benchmark run.
