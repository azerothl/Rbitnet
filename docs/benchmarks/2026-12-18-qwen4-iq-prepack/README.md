# Qwen4 35B A3B signed IQ fragments and paired Tensor Core MMA

## Selection

Build the CUDA DLL and server from this branch. Start from the
[Tensor Core profile](../2026-12-18-qwen4-tensor/README.md).
The fastest configuration in this run used direct IQ decoding.

```powershell
$env:RBITNET_BACKEND = 'hybrid'
$env:RBITNET_QWEN4_CUDA_CHUNK_TOKENS = '512'
$env:RBITNET_QWEN4_CUDA_MMQ = '1'
$env:RBITNET_QWEN4_CUDA_DENSE_MMA = '1'
$env:RBITNET_QWEN4_CUDA_EXPERT_MMA = '1'
$env:RBITNET_QWEN4_CUDA_MMA_TILE = '16'
$env:RBITNET_QWEN4_CUDA_IQ_PREPACK = '0'
```

Set IQ_PREPACK to 1 to try the load-time signed lookup with paired MMA.
The optional extension precomputes the signed four-byte fragments of
IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS codebooks in MMA operand order.
All layers share 3840 magnitude words x 16 sign patterns x 4 bytes.
The original compressed GGUF arrays, per-block scales and scalar decode
remain unchanged. This costs 245760 bytes per registered runtime.
The CUDA extension accepts up to 16 simultaneous registrations.
Missing symbols, failed registration or unavailable storage leave direct
decoding in use. Check for `Qwen4 signed IQ fragments ready` in the logs.

Paired MMA can also be selected independently via MMA_TILE=16.
Each warp reuses one pair of IQ operands for two m16n8k16 instructions.
Each token retains the original ordered FP32 accumulation and masking.
Both projections must use MMA. Existing defaults are unchanged.

## Measurements

Windows RTX 4080 SUPER 16 GB, driver 610.88, local sm_89 build. Same
Unsloth Qwen4-35B-A3B UD-IQ2_XXS shards and tokenizer, context 2048,
F32 KV, 40/40 expert layers on CUDA, temperature 0, no prefix reuse.
llama.cpp b13001 used `-ngl 999 -fit off -ot per_layer_token_embd=CPU
-fa on -np 1 -ub 512`. Sequential HTTP runs with 1024 prompt tokens
(512 + 511 + scalar final prompt token in Rbitnet) and 64 generated tokens.
Median of seven after a 1024-token warm-up. Readiness is a single
process-start measurement with polling. Memory is the change in global
nvidia-smi memory used at readiness, subject to desktop activity.
It cannot resolve the small dictionary allocation.

| Path | Prefill tok/s | Decode tok/s | Wall ms | Ready s | Ready delta MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| MMA 8 direct | 1625.4 | 89.5 | 1354.1 | 3.98 | 11188 |
| MMA 16 direct | 2260.5 | 89.8 | 1178.1 | 4.49 | 11155 |
| MMA 16 signed lookup | 1747.4 | 89.9 | 1318.4 | 4.47 | 11188 |
| DP4A shared Down | 2142.3 | 90.3 | 1199.1 | 4.51 | 11186 |
| llama.cpp | 4292.4 | 122.4 | 762.4 | 5.52 | 11162 |

The signed lookup reduced throughput by 22.7% relative to direct MMA 16.
Paired direct MMA improved prefill by 39.1% versus MMA 8 and 5.5% versus
DP4A shared Down. The experiment does not isolate cache miss rates.

## Validation

The original MMA digest on 60 teacher-forced positions was
`ad19341557caee7f33fae8fe60595ebe8133fc5d21f3393c7707ba0348935a5a`.
The packed profiles matched at chunk limits 256 and 512 and paired
direct MMA matched at 512. All 21 MMA HTTP completions matched the
original MMA output hash. This is a within-profile comparison, since
DP4A and llama.cpp can use different rounding. cuobjdump confirmed
IMMA.16816.S8.S8 in all 24 expert MMA specializations of the final DLL.

## CUDA profiling

Nsight Systems 2026.1.3, CUDA activity only, median summed expert MMA
kernel time for three 1024-token prompts with one generated token.
The first three measurements use prototype builds. Only the last uses
the final paired direct kernel. The HTTP comparison above uses one final
DLL for all Rbitnet modes.

| Trace | Expert MMA ms |
| --- | ---: |
| rb_mma_iq_ns2, direct 8 | 307.86 |
| rb_prep_iq_ns, lookup 8 | 457.93 |
| rb_prep2_iq_ns, lookup 16 | 258.35 |
| rb_wide_iq_ns, direct 16 | 119.70 |

[HTTP measurements](preiqfinal.json) · [GPU kernel timings](preiq_ns.json)
