# Optional native CUDA quantized matvec library (`librbitnet_cuda_quant`)

Ships the ABI expected by `bitnet-core` for [#22](https://github.com/azerothl/Rbitnet/issues/22) Gate E:

| Symbol | Role |
|--------|------|
| `rbitnet_cuda_q4_0_matvec` / `_device` | GGML Q4_0 |
| `rbitnet_cuda_q8_0_matvec` / `_device` | GGML Q8_0 |
| `rbitnet_cuda_q4_k_matvec` / `_device` | GGML Q4_K |
| `rbitnet_cuda_q6_k_matvec` / `_device` | GGML Q6_K |
| `rbitnet_cuda_f32_matvec` / `_device` | F32 |
| `rbitnet_cuda_q5_0_matvec` / `_device` | GGML Q5_0 |
| `rbitnet_cuda_q5_k_matvec` / `_device` | GGML Q5_K |
| `rbitnet_cuda_mxfp4_matvec` / `_device` | GGML MXFP4 (39) |
| `rbitnet_cuda_quant_matvec_batch_device` | Independent input for each resident matrix slab, e.g. MLA heads |
| `rbitnet_cuda_attention_create`, `_step`, `_reset`, `_destroy` | Resident F32 KV and fused all-head GQA/MQA, optional window and attention sinks |
| `rbitnet_cuda_llama_create`, `_step`, `_destroy` | Complete dense Llama token graph, private stream/KV, reusable CUDA graphs, optional device greedy reduction |
| `rbitnet_cuda_moe_create`, `_step`, `_destroy` | Selected expert FFN graph, optional biases, standard/OAI SwiGLU and weighted combination on GPU |

`*_device` variants take **device-resident** weight payloads (`CudaDeviceQuantMatrix`); host `x`/`y` are uploaded/downloaded inside the library.

One warp cooperates on each matrix output row. Kernels specialize the format at compile time and process packed groups of four weights for K formats, Q8_0 and MXFP4. Scratch allocations belong to the calling thread; resident graphs own their streams and buffers. Weight pointers borrowed by graph contexts must remain alive until those contexts are destroyed (the Rust wrappers retain device matrix clones).

Standalone attention launches one block per query head. Only new K/V rows are copied during sequential decode; reset clears the filled length, and the next step uploads a restored host prefix when necessary. Capacity is at most 8192 positions. Rust uses CPU attention for unsupported cache layouts or absent attention symbols.

The resident Llama path also retains activations on GPU, fuses residual/RMSNorm and RoPE/KV writes, and captures three modes: intermediate prefill without logits, F32 logits for general sampling, and greedy token reduction. Position lives in a device buffer so advancing decode does not recapture. Starting at position zero resets the valid KV length. Immutable prefix snapshots retain used K/V on device. Missing symbols, partial offload, per-head Q/K normalization or host paged KV keep the existing runtime; an older DLL without snapshots uses the host prefix fallback. Disable with `RBITNET_CUDA_RESIDENT=0`, or disable only graph replay with `RBITNET_CUDA_RESIDENT_GRAPH=0`.

Routed FFN contexts read current expert IDs and probabilities from device buffers. Gate/up projections, biased activation, down projection and ordered weighted reduction execute in one reusable graph, with one host synchronization per layer. A layer needs all three expert matrices resident; unsupported/partially offloaded layers retain their CPU/GPU path. Disable with `RBITNET_CUDA_MOE=0`.

Dense Qwen3.5 recurrent blocks (`qwen_recurrent.cuh`) retain their convolution history and F32 GDN matrices on CUDA. Eight projections, both norms/residuals, convolution/SiLU, L2 Q/K, recurrent decay/update, per-head RMS/gate and the FFN execute in one captured block graph. One warp owns a value row of the GDN state. Q/K normalization preserves GGUF's `max(sum, epsilon)` semantics. Position zero clears both histories; subsequent positions must be sequential. Supported equal key/value head widths are at most 256; unsupported/MoE blocks and partial offload use the prior path. Small alpha/beta projections count against the same weight budget. Disable with `RBITNET_CUDA_QWEN_RECURRENT=0`, or use eager block kernels with `RBITNET_CUDA_QWEN_RECURRENT_GRAPH=0`.

The shared resident output head (`output_head.cuh`) combines RMSNorm, quantized projection and an optional two-level argmax. Greedy mode downloads four bytes and preserves Rust's NaN, signed-zero and last-ID tie policy. General sampling, penalties and structured masks download F32 logits. Enable experimentally with `RBITNET_CUDA_HEAD=1`; current Windows ablations show no speed gain, so the default uses the prior output path. Each head/block owns its buffers/stream, and Rust retains cloned immutable device weights until after context destruction. CUDA failures are propagated; an executing sequence never silently switches state to CPU.

`RBITNET_CUDA_PREFILL=1` enables shared-weight quantized SIMT GEMM for Llama blocks of 1..128 positions. Ordinary prefill returns only the final logits. The optional `llama_verify` API returns logits or greedy IDs for every position of a block of 1..16 tokens, with separate CUDA graphs per size/mode and a stable device position buffer. `llama_truncate` rolls dense K/V back by reducing its valid length; causal reads ignore the discarded tail. These operations support the token-based PLD path enabled by `RBITNET_SPECULATIVE_PLD=1` (or the legacy `RBITNET_SPECULATIVE=1`). Qwen full attention and MLA attention activations are not fully resident in these graphs. All ABI additions remain optional for older DLLs.

For fixed-bank GPT-OSS and MLA block prefill, `RBITNET_CUDA_MOE_REUSE=1` selects a deterministic parallel worklist and warp-local reuse of decoded expert weights. The grouped diagnostic uses mode 3 to compare this path against serial FFNs independently of the environment. `RBITNET_CUDA_ORDERED_REUSE=1` enables four-token weight reuse for eligible ordered projections and compact Q4_0/Q5_0 matrix-vector loads. Both switches are read once per process. [Validation and scope](../../docs/benchmarks/2026-12-12-shared-cuda/README.md).

`RBITNET_CUDA_ORDERED_TILE=1` enables both reuse paths and selects wider ordered projection and expert tiles on eligible shapes. Fixed-bank GPT-OSS supports up to 512 prompt tokens per block. Its decode path also batches QKV projections and stages the F32 router inputs in shared memory. See the [benchmark and configuration](../../docs/benchmarks/2026-12-12-ordered-tiles/README.md).

The Qwen4 hybrid prompt path keeps one block of residual streams, recurrent state, and attention K/V on the GPU across consecutive layers. PLE hashes and table reads run on the host. With resident PLE projections, its gating and causal convolution run on the same CUDA stream as the layers. Supported resident PLE chunk sizes are 8, 16, 32, 64, 128, 256, or 512 tokens via `RBITNET_QWEN4_CUDA_CHUNK_TOKENS`. Disable only device PLE with `RBITNET_QWEN4_CUDA_PREFILL_STACK_PLE=0`, or disable the resident prompt stack with `RBITNET_QWEN4_CUDA_PREFILL_STACK=0`. The loader supports older DLLs and partial offload through the previous prompt path.

Qwen4-35B-A3B automatically groups routed expert assignments in eligible prompt batches of at least 16 tokens (width 2048, routed and shared widths 512, eight of 256 experts). Up to eight tokens share a decoded weight row. The down projection uses four warps per block. In automatic mode Qwen4 also uses eight-token tiles for eligible dense projections. With all 40 expert layers and device PLE available, the runtime tries 128-token chunks by default. Larger limits require the updated server and library. Set `RBITNET_QWEN4_TRACE_CHUNKS=1` to log completed resident chunks. See the [128/256/512 comparison](../../docs/benchmarks/2026-12-18-qwen4-wide/README.md). If the stack refuses a wide batch before execution, it falls back to chunks of at most 32 tokens.

Set `RBITNET_QWEN4_CUDA_GROUPED_EXPERTS=0` to restore the previous defaults, including the previous chunk size. Explicit `=1` retains manual tuning with four-token tiles and the original chunk size unless overridden. Use `RBITNET_QWEN4_CUDA_GROUPED_EXPERT_TILE=2|4|8`, `RBITNET_QWEN4_CUDA_DENSE_TOKEN_TILE=4|8` and `RBITNET_QWEN4_CUDA_GROUPED_DOWN_WARPS=4|8` to choose individual settings. Use `RBITNET_QWEN4_CUDA_GROUPED_EXPERT_STAGE=gate` or `down` to isolate either routed projection stage. Restart the server after changing these variables.

Experimental Q8 activations for grouped routed experts are opt-in. Set `RBITNET_QWEN4_CUDA_MMQ=1` for both projections, `gate` for gate/up only or `down` for down only. Leave other grouped settings unset, then restart. The default (`0`) keeps FP32 activations. Generated text can change. See the [IQ × Q8 benchmark and numerical checks](../../docs/benchmarks/2026-12-18-qwen4-mmq/README.md).

On SM80+ builds, `RBITNET_QWEN4_CUDA_DENSE_MMA=1` enables INT8 Tensor Core projections in the Qwen4 resident prompt stack (Q4_K, Q6_K and Q8_0). Use `2` to quantize the residual in a second pass or `k` for Q4_K and Q6_K only. Independently, `RBITNET_QWEN4_CUDA_EXPERT_MMA=1` switches active grouped MMQ experts from DP4A to MMA. Both options default to off and can change generated text. See the [Tensor Core comparison](../../docs/benchmarks/2026-12-18-qwen4-tensor/README.md).

See the [Qwen4 prefill measurements](../../docs/benchmarks/2026-12-18-qwen4-prefill/README.md) for the corresponding v0.3.1 settings and a full-vocabulary comparison.

Rust serializes only cold runtime loading and completes lazy driver initialization with `cudaFree(nullptr)` before returning a runtime. Per-model metrics/buffers stay independent and inference is not serialized by this lock. Hardware regression tests include eight simultaneous runtime loaders/uploads and parallel resident graph tests.

## Build

**Windows (PowerShell):**

```powershell
.\scripts\build_cuda_quant.ps1
# DLL under native\cuda_quant\build\rbitnet_cuda_quant64.dll
$env:PATH = "$(Resolve-Path .\native\cuda_quant\build);$env:PATH"
# or:
$env:RBITNET_CUDA_QUANT_LIB = (Resolve-Path .\native\cuda_quant\build\rbitnet_cuda_quant64.dll).Path
```

**Linux / macOS (NVIDIA):**

```bash
./scripts/build_cuda_quant.sh
export LD_LIBRARY_PATH="$PWD/native/cuda_quant/build:${LD_LIBRARY_PATH:-}"
# or:
export RBITNET_CUDA_QUANT_LIB="$PWD/native/cuda_quant/build/librbitnet_cuda_quant.so"
```

Requires a working `nvcc` (CUDA Toolkit). Default CI does **not** build or link this library.

## Validate

```powershell
.\scripts\smoke_cuda_quant_residency.ps1
```

```bash
RBITNET_BENCH_CUDA=1 ./scripts/smoke_cuda_quant_residency.sh
```

Without the DLL, Rbitnet still runs correct CPU goldens; `device_resident_quant_gemv_calls` stays 0.

The expanded hardware tests cover all eight formats, row views, independent-head batches, concurrent calls and attention parity with GQA, sinks, sliding windows and restored prefixes:

```powershell
$env:RBITNET_CUDA_QUANT_SMOKE = '1'
cargo test --release -p bitnet-core --test cuda_quant_residency
cargo test --release -p bitnet-core --lib native::attention::tests
```

Real-model results and limits: [native inference validation](../../docs/benchmarks/2026-10-03-optimized/README.md).

Dense Qwen3.5 has an optional full token pipeline (`RBITNET_CUDA_QWEN_FULL=1`).
Recurrent and full-attention contexts share a private stream and hidden vector;
the graph reads a device position updated outside capture. Full attention includes
per-head Q/K RMSNorm, partial NeoX RoPE, GQA, sigmoid query gating and dense FFN.
Modes select no head, complete logits, or device argmax. The latter is used only
when Rust sampling options permit it; seeded sampling and penalties retain Rust
sampling. Native attention snapshots retain only used F32 K/V and pair with exact
GDN/convolution checkpoints. All layer contexts and weights must outlive the
pipeline, and callers must serialize access to the borrowed contexts.

```powershell
$env:RBITNET_CUDA_QUANT_SMOKE = '1'
cargo test --release -p bitnet-core --lib native::qwen_full::tests -- --test-threads=1
pwsh -NoProfile -File scripts/validate_qwen_full.ps1
pwsh -NoProfile -File scripts/validate_qwen_full.ps1 -Eager
```

The mode stays opt-in. Missing new symbols retain the prior recurrent/host
pipeline; `RBITNET_REQUIRE_QWEN_FULL=1` makes that fallback a load error.

## Exact split-KV attention

`RBITNET_CUDA_SPLIT_KV=1` selects `split_attention.cuh` at native context
creation, for resident Llama and full dense Qwen. Tiles of 256 positions store
their maximum, exponential sum and unnormalized value numerator. A second
kernel rescales to the global maximum and merges them. Empty/causally masked
tiles contribute zero without reading stale scratch. No tokens are evicted;
K/V stay dense F32. Grids and scratch pointers remain fixed across graph replay,
including block prefill/verification and restored prefixes.

The Rust wrappers query the actual native context and report
`rbitnet_core_gpu_split_attention_queries_total`, counting each query position
per split-enabled layer. Old DLLs lacking this optional capability return no
claim of split execution. The diagnostic `split_attention_check` API exercises
the same kernels with host arrays for an independent F64 oracle; production
uses resident device buffers. Scratch is extra memory outside snapshot/expert
budgets, and the option remains off by default.

The composition follows the exact attention-state reduction discussed in
[FlashInfer §2.2 and Appendix D](https://arxiv.org/html/2501.01005v1).
This is Rbitnet's own SIMT implementation. The heuristic unified maximum from
[FlashDecoding++](https://arxiv.org/abs/2311.01282) is not used.

## Compensated Tensor Core prefill GEMM

`RBITNET_CUDA_PREFILL_TF32X3=1` opts resident Llama block prefill into a 32x32
output tile, sharing each decoded GGUF weight across 32 tokens. Each F32 input
splits into a TF32 high part and TF32 residual. Three products retain the high
term and two corrections; the residual-residual term is omitted. K=32 subtotals
are added in FP32 outside Tensor Core accumulation. This adapts the correction
and external accumulation ideas of [Ootomo and Yokota, §3.2–3.5](https://arxiv.org/html/2203.03341v3)
without adopting their CUTLASS implementation or claiming bit-exact SGEMM or
full FP32 accuracy for arbitrary input ranges.

The option requires SM80+. Build scripts include SM80 and compute_80 PTX for
forward JIT compatibility, alongside existing targets. Only RTX 4080 SUPER has
been measured here. Blocks below 64 tokens or projections with fewer than
1 024 columns / 131 072 output elements retain the existing SIMT kernel.
One-token decode is unchanged. There is no full floating-point weight mirror.
Support also checks the actual kernel image's binary and PTX target: a custom
compute_75 PTX build JIT-compiled on a newer GPU must not claim Tensor Cores.

Rust configures the context through the optional `configure_tensor_prefill`
ABI before its first block. This avoids Windows DLL CRT `getenv` snapshots
disagreeing with Rust environment changes during multiple model loads/tests.
After successful block execution, `tensor_gemm_calls` reports actual selected
kernel launches, including graph replays; Rust publishes
`rbitnet_core_gpu_tensor_gemm_calls_total`. Missing symbols keep the legacy
path and report zero. `quant_gemm_check` is a diagnostic host-array oracle/
CUDA-event timer for the same hot kernels, not a production transfer path.

`RBITNET_CUDA_QWEN_PREFILL=1` enables dense Qwen prefill blocks in the full
pipeline. An explicit Rust/native configuration allocates one workspace for
up to 128 tokens before inference. It sizes query heads independently of the
embedding width, shares the workspace across layers, and retains stable
addresses for graphs indexed by block length and output mode. Missing optional
symbols or failed allocation preserve the serial GPU pipeline.

Each layer performs batched GGUF projections, followed by its causal GDN scan
or full attention, then its FFN. A GDN warp owns one value row and keeps the
state in registers across the block; convolution history is also retained until
the end. All intermediate outputs are materialized, while state/history write
back only once. Attention softmax excludes future block keys. The last token
alone produces logits/argmax, with one input upload and synchronization per
block. `RBITNET_CUDA_PREFILL_TF32X3` optionally selects the same compensated
large-matrix kernels as Llama; smaller projections remain SIMT.

The runtime stops blocks at each exact recurrent checkpoint, checks cancellation
between blocks, and advances valid lengths only after successful synchronization.
State cannot be truncated like dense KV. Diagnostic `*_prefill_check` entrypoints
share these production layer functions for independent FP64 oracles; their
temporary host transfers/allocations are excluded from performance measurements.

`RBITNET_CUDA_GPT_FULL=1` enables a complete fixed-bank GPT-OSS token pipeline
(`gpt_full.cuh`), including biased Q/K/V and output projections, partial NeoX/
YaRN, GQA, alternating sliding windows, attention sinks, router top-k/selected
softmax, biased OAI expert FFNs, RMS/residuals and output projection/argmax.
One embedding/position upload and one final logits/ID download are synchronized
per token. Three reusable graphs share one private stream and fixed K/V buffers;
position zero resets validity and reads exclude stale/future keys. Sinks contribute
to the denominator only, also in split-KV attention.

Router ties keep the lower expert ID, with `total_cmp` order (unlike output argmax
ties). Near-tied experts can amplify a small rounding difference into a different
model path. The Rust wrapper selects the configured AVX2/AVX512 F32 accumulator
width; ordered RMS reductions and host-precomputed rotary sin/cos retain the
existing numerical order without per-layer host traffic. This bounds numerical
differences in the tested cases; it is not a universal bit-exactness guarantee.

Expert contexts are borrowed exclusively and temporarily alias the full stream/
hidden buffers during enqueue, with all fields restored after capture. Rust drops
the full graph before its expert contexts and immutable weight owners. Dynamic
expert caches, partial placement, unsupported variants and missing DLL symbols
keep the previous runtime. `RBITNET_REQUIRE_GPT_FULL=1` makes that a load error;
`RBITNET_CUDA_GPT_FULL_GRAPH=0` uses eager execution. The feature is off by default,
has no block prefill or session snapshot API yet, and does not complete #88's
dynamic-cache integration. The actual-token counter is
`rbitnet_core_gpu_gpt_full_tokens_total`; prototype/legacy fallback reports zero.

`gpt_full_hidden_check`, `gpt_full_layers_check` and `gpt_router_check` are
diagnostic APIs sharing production enqueue/router kernels. Their host transfers
and temporary allocations are excluded from throughput measurements.

The optional `rbitnet_cuda_memory_*` ABI shares one allocator/ledger with Rust
weights and every native context, KV/recurrent state, prefix snapshot and scratch
buffer. `RBITNET_CUDA_DEVICE_BUDGET_MB` configures a process-wide managed cap;
`RBITNET_CUDA_DEVICE_MARGIN_MB` (256 by default) leaves additional device memory
free. Admissions and frees are serialized, partial creates roll back their owned
allocations, views are counted once and failed frees retain their charge. Existing
live memory is included when a subsequent loader configures its cap. Budget
configuration rejects mixed devices; current support is one CUDA device.

`CudaMemoryStats` exposes exact managed live/peak bytes and seven categories.
Driver, module, cuBLAS/library and CUDA graph internals are opaque and excluded;
the ledger is not a measurement of all process VRAM. Thread-local quant scratch
can remain after unloading a model and is still counted. Without a requested
cap, the supporting library records allocations without limiting them. Old DLLs
retain their allocator and explicitly cannot honor a requested managed cap.
