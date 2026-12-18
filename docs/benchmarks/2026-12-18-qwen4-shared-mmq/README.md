# Qwen4 35B A3B shared-memory routed MMQ

This experiment targets the CUDA hybrid UD-IQ2_XXS profile on an RTX
4080 SUPER (Windows, 16 GB, driver 610.88, local sm_89 build). Build
the CUDA DLL and server from this branch. Start with the
[16/8 settings](../2026-12-18-qwen4-mmq16/README.md) and set

```powershell
$env:RBITNET_QWEN4_CUDA_MMQ_SHARED = '1'
```

This switch implies a 16-assignment gate/up schedule. It requires both
DP4A stages, the supported grouped layout, and at least 256 resident
tokens. Expert MMA, shorter chunks and single-stage MMQ retain their
existing behavior. The switch is off by default.

## Implementation and accuracy

Each 32 x 2 block produces two rows for up to 16 assignments. Each warp
decodes one IQ row into shared memory. The two warps then read both
rows and handle eight assignments each. Both dot products reuse each
Q8 load. Down uses 1536 bytes of shared storage per block. Tiles with
eight or fewer assignments take a direct path. The shared kernel reads
the original compact gate/up schedule, saving a second scheduling pass.

The paired gate/up projection would need 12288 bytes for the same
two-row scheme. The tested shared versions slowed that projection, so
the retained version (sh3) keeps gate/up in registers.

All three prototypes passed qwen4_prefill_digest at chunk limits 256
and 512 before HTTP testing. The 60 teacher-forced full-vocabulary
positions matched the 16/8 profile bit for bit
(`f870264f44670e4cefbcc203103c047e8529c0b5f04c4f577c3ac05a95691a59`).
This measures equivalence within the quantized profile.

## Nsight Systems 2026.1.3

Median of three 1024-token prompts with one generated token, after warm-up.
CUDA tracing only, 650 ms between requests, GPU gaps over 100 ms used to
separate requests. Independent medians in ms. Combined MMQ excludes scheduling.

| Trial | Gate/up | Down | Combined MMQ | Schedule |
| --- | ---: | ---: | ---: | ---: |
| mm16c, 16/8 at 06b9d34 | 77.77 | 83.09 | 159.88 | 3.28 |
| sh1, four warps sharing IQ rows | 100.88 | 95.95 | 195.85 | 1.38 |
| sh2, two warps sharing IQ rows and reusing Q8 | 101.00 | 78.74 | 180.31 | 1.35 |
| sh3, shared Down only | 78.41 | 77.10 | 156.63 | 1.34 |

## HTTP comparison

Same two Unsloth GGUF shards and tokenizer, context 2048, F32 KV,
one request at a time, no prefix reuse, temperature 0, 64 generated tokens.
Rbitnet used 40/40 expert layers on CUDA and the 512-token chunk limit
(512 + 511 + scalar final prompt token). llama.cpp b13001 used
`-ngl 999 -fit off -ot per_layer_token_embd=CPU -fa on -np 1 -ub 512`.
Throughput uses each engine's own timers. Wall time includes HTTP.

Median of seven runs after a 1024-token warm-up. All Rbitnet output
hashes match the baseline. Generation code was unchanged.

| Trial | Prefill tok/s | Decode tok/s | Wall ms |
| --- | ---: | ---: | ---: |
| mm16c | 1992.2 | 85.0 | 1290.5 |
| sh1 | 1885.8 | 82.6 | 1328.3 |
| sh2 | 1954.2 | 83.9 | 1291.9 |
| sh3 | 2039.8 | 85.6 | 1262.3 |
| llama.cpp | 4107.6 | 119.4 | 786.8 |

The modest difference between mm16c and sh3 is sensitive to GPU load.
These sequential runs include outliers, including 563 ms for sh3.

Separate sweep with a short warm-up, three repetitions, median prefill tok/s.

| Input | mm16c | sh3 | llama.cpp |
| ---: | ---: | ---: | ---: |
| 64 | 941.2 | 914.3 | 891.5 |
| 512 | 2023.7 | 2000.0 | 3879.3 |
| 1024 | 2048.0 | 2060.4 | 4367.9 |
| 1536 | 1994.8 | 1974.3 | 4709.2 |

All 12 sh3 completions matched mm16c. The sweep shows no consistent
end-to-end gain. The 64-token case bypasses the shared path entirely.
The two engines can generate different text on the same input.

[Kernel sums](shmetrics.json) · [Seven runs](shresults.json) · [Sweep](shsweep.json)
