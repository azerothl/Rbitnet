# Qwen4 compact inputs, paired IQ operands and vectorized DeltaNet

Use the [previous fusion settings](../2026-12-18-qwen4-hyper-router-fusion/README.md)
with both the new server and CUDA DLL. No new environment variable is
needed. The compact PLE symbol is optional. Older libraries receive the
expanded residual layout. When a compact call is refused, fallback paths
expand the rows before passing them to other layers.

## Implementation

- Rust copies the initial embedding once per row into a preallocated flat
  transfer buffer. CUDA broadcasts the row across the four residual
  streams using existing scratch. The 1023 batched prompt positions now
  upload 7.99 MiB of initial residuals instead of 31.97 MiB. The PLE
  embeddings are separate.
- The double-buffered IQ kernel converts 32 weights at a time into two
  signed MMA k16 operands in registers. A lane decodes one eight-byte
  grid, then exchanges the inner word and, as needed, the half-block
  scale with its neighbor. The two ordered accumulations remain separate.
  The GGUF and resident weight layout stay compressed. No permanent
  INT8 expansion is allocated.
- DeltaNet transposes the four normalized stripes of a 128-element head
  for float4 query/key loads and reads adjacent values as float2.
  Lane assignments and the dot reduction tree are unchanged.
- The last full-logit call on a KV tile uses direct launches because the
  next position needs a different grid. Greedy generation keeps graphs.

## Where the prefill time goes

Nsight Systems CUDA tracing with graph nodes enabled. Five 1024-token
requests followed a 64-token warmup, generating three tokens per request.
The measured interval ends at the 993280-byte logits download, before
greedy generation. Times are independent medians in ms. The two prompt
chunks contain 512 and 511 tokens. The final prompt token uses the scalar
path. CUDA API time can overlap device work and must not be added again.

| Interval | Previous | New |
| --- | ---: | ---: |
| Server prefill | 284.00 | 257.00 |
| All batched kernels | 217.62 | 212.23 |
| Server time outside batched kernels | 66.63 | 44.86 |
| Sequence constant uploads and initialization span | 13.96 | 14.10 |
| Before first batch upload, including PLE history | 12.62 | 3.56 |
| Between first batch completion and second upload | 14.86 | 3.24 |
| Batch copies and memset | 3.95 | 2.92 |
| Gaps within batches | 5.41 | 5.60 |
| Transition to scalar path | 1.94 | 0.49 |
| Final prompt token including logits download | 12.83 | 10.47 |

The initialization span includes about 10 ms in stream synchronization
calls. Preparation spans are timeline gaps that include host work, not
CPU function timings. The scalar path includes 7.58 and 6.82 ms of
kernels respectively. The gap immediately after uploading the scalar
residual and position fell from 4.64 to 0.02 ms. Timings include tracing
overhead and are separate from the HTTP series.

Within the batch kernels, routed MMA took 70.11 ms before and 67.23 ms
after. DeltaNet recurrence took 25.40 and 22.27 ms. The intermediate
CUDA build measured 65.32 and 22.11 ms respectively. See the traces for
[previous](rb_hfd_node32-times.json), [CUDA only](rb_vpa_node32-times.json)
and [combined](rb_vpb_node32-times.json). The copy1, copy2 and copy8
fields denote host to device, device to host and device to device copies
across the entire prefill interval.

## HTTP runs

Windows RTX 4080 SUPER 16 GB, driver 610.88, CUDA 13.3 sm_89.
Unsloth Qwen4-35B-A3B UD-IQ2_XXS, same two shards, 2048 context,
F32 KV, 512-token chunk limit, temperature zero, one concurrent request,
no prefix reuse. Rbitnet hybrid used 40/40 expert layers on GPU, direct
MMA 32, IQ pipeline, dense MMA 1, decode graphs on and prefill graphs off.
The previous DLL is from 838b723. The CUDA-only build uses the previous
server. llama.cpp b13001 used
`-ngl 999 -fit off -ot per_layer_token_embd=CPU -fa on -np 1 -ub 512`.

One warmup per length then seven cycles with 64 generated tokens.
Token rates divide token counts by median engine durations. HTTP is
the client median. Engine timing boundaries and outputs can differ.
See [individual measurements](vp-final.json).

| Prompt | Variant | Prefill tok/s | Generation tok/s | HTTP ms |
| ---: | --- | ---: | ---: | ---: |
| 512 | Previous | 3368.4 | 137.3 | 627.9 |
| 512 | CUDA only | 3483.0 | 137.9 | 620.8 |
| 512 | Combined | 3764.7 | 137.6 | 607.5 |
| 512 | llama.cpp | 3853.2 | 124.3 | 682.4 |
| 1024 | Previous | 3631.2 | 137.3 | 756.6 |
| 1024 | CUDA only | 3710.1 | 138.2 | 753.5 |
| 1024 | Combined | 4096.0 | 138.5 | 725.4 |
| 1024 | llama.cpp | 4426.4 | 124.0 | 782.7 |
| 1536 | Previous | 3710.1 | 137.3 | 889.9 |
| 1536 | CUDA only | 3792.6 | 137.0 | 882.7 |
| 1536 | Combined | 4162.6 | 136.8 | 850.4 |
| 1536 | llama.cpp | 4919.8 | 120.8 | 883.4 |

Seven further requests per build with the new build first gave 4112.4
versus 3618.4 tok/s at 1024 tokens. Most of the end-to-end improvement
comes from changing the host preparation and initial upload path.
These are local results for one GPU and a fixed input per prompt length.

## Validation

The real-model full-vocabulary digest matched the previous MMA result at
60 teacher-forced positions for chunk limits 128, 256 and 512. The 512
FP32 control passed its separate digest. The new Rust test executable
also passed against the previous CUDA DLL. All eight Qwen4 tests passed
with prefill graphs enabled. Output hashes agreed between Rbitnet builds
for all lengths. A local launcher smoke test returned HTTP 200 with
618 input and 16 output tokens. Only sm_89 was tested.
