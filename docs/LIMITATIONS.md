# Limitations

This page sets expectations for performance, formats, and architectures. For compatibility rules when **exporting** checkpoints, see [TRAINING_AND_COMPATIBILITY.md](TRAINING_AND_COMPATIBILITY.md).

## Performance

- **Native-first with auto backend:** `RBITNET_BACKEND` defaults to **`auto`** (CUDA→ROCm→CPU), with CPU selection for Qwen3/Mixtral. **CUDA (#22):** native quantized kernels, resident attention/graphs and model-specific pipelines are measured in the benchmark reports; missing optional kernels retain documented CPU fallbacks. **ROCm:** prototype hipBLAS F32 GEMV, no validated AMD GGUF token pipeline. **Vulkan / Metal / Intel:** diagnostic prototypes with CPU methods; explicit GGUF inference requests fail at load and never claim acceleration. Pin `RBITNET_BACKEND=cpu` for CPU benches/goldens. FlashAttention-class prefill and the remaining GPU architectures are tracked in [GPU_NATIVE_ROADMAP.md](GPU_NATIVE_ROADMAP.md).
- **Llama weights:** **`RBITNET_LLAMA_WEIGHT_MODE`** defaults to **`auto`**. When all Llama matrices use supported GGML types, weights stay **quantized in the GGUF mmap** (row-wise GEMV), giving RAM closer to Ollama/llama.cpp on the same file. **`dense`** forces full `f32` materialization at load (legacy, very high RAM).
- **BitNet weights:** `general.architecture=bitnet` now routes to the native BitNet GGUF path for Llama-shaped Microsoft b1.58 exports. Projection weights may stay mmap-quantized when they use supported GGML types including ternary **TQ1_0** and **TQ2_0**. See [BITNET_NATIVE.md](BITNET_NATIVE.md).
- **No distributed inference:** One process loads one GGUF for real generation (stub/toy modes are separate smoke paths).
- **Not a vLLM / TRT-LLM–class server (yet):** FlashAttention-class **default** paths, **GPU-filling** continuous batching on all architectures, **hosted-API-style** cross-replica prompt caching, and **prefill/decode disaggregation** are out of scope. **Shipped opt-in:** resident **CUDA graphs** on bounded model paths, tensorial **prefix KV**, **CUDA block prefill**, Llama **paged device KV** (F32/F16/Q8), and **Sarathi + fused multi-seq for CUDA resident Llama only** (`RBITNET_CONTINUOUS_BATCHING` + `RBITNET_FUSED_MULTI_SEQ=1` — see [FUSED_MULTI_SEQ.md](FUSED_MULTI_SEQ.md), [FUSED_MULTI_SEQ_DECISION.md](FUSED_MULTI_SEQ_DECISION.md)). CPU hooks: host paged KV pool, **KV Q8** on CPU paths (`RBITNET_KV_QUANT=q8`). Qwen/GPT/MoE fused serving and live per-token SSE mux remain [#168](https://github.com/azerothl/Rbitnet/issues/168)–[#170](https://github.com/azerothl/Rbitnet/issues/170). Broader GPU kernels/backends: [#22](https://github.com/azerothl/Rbitnet/issues/22). See [USAGE.md](USAGE.md), [INFERENCE_STACK_V2.md](INFERENCE_STACK_V2.md), [STUBS_AND_MVP_AUDIT.md](STUBS_AND_MVP_AUDIT.md).

## Memory / hybrid placement budgets (no FFI)

Rbitnet does **not** port akasha-os `aos-placement` (no mid-token migrate, no OS crate). It reuses the **mental model**: declare RAM/VRAM budgets, refuse load clearly when over, then retry.

### Load guardrails (RAM-style)

| Env | Effect |
|-----|--------|
| `RBITNET_MAX_WEIGHT_BYTES` | Cap on GGUF tensor payload size |
| `RBITNET_MAX_LOAD_BYTES` | Cap on weights + estimated F32 KV (via `RBITNET_BUDGET_MAX_SEQ` or GGUF context) |
| `RBITNET_MAX_VRAM_MB` | Soft VRAM-style cap on the same estimated footprint |
| `RBITNET_BUDGET_MAX_SEQ` | Tokens used for the KV estimate (default: GGUF context length) |

**Fallback:** over-budget → **load refused** with an actionable error (no hang). Fix the path/caps and `POST /v1/admin/reload` (see also LoadFailed retry). Metrics: `rbitnet_core_memory_budget_refusals_total`, `rbitnet_core_memory_budget_estimated_load_bytes`.

Example (refuse a ~1 GB GGUF on a tight host):

```bash
export RBITNET_MAX_LOAD_BYTES=$((512*1024*1024))
export RBITNET_MODEL=/path/model.gguf
# Engine::from_env / rbitnet-server fails fast with "exceeds RBITNET_MAX_LOAD_BYTES"
```

### Hybrid CPU/GPU planning (`RBITNET_BACKEND=hybrid`)

Soft **upload** budget for which Llama layers go to device memory (not a hard CUDA OOM fence):

| Env | Role |
|-----|------|
| `RBITNET_HYBRID_POLICY` | `layers` / `hotcold` / `auto` |
| `RBITNET_HYBRID_LAYERS` | Explicit layer list / ranges |
| `RBITNET_HYBRID_MAX_VRAM_MB` | Soft planning budget (default 512) |
| `RBITNET_HYBRID_MIN_ROWS` | Skip tiny matrices |
| `RBITNET_HYBRID_OUTPUT` | Optionally offload output head |

CUDA and hybrid have measured native GGUF paths; other backends retain the limitations above. `RBITNET_CUDA_DEVICE_BUDGET_MB` adds a separate hard cap for CUDA allocations owned by Rbitnet, including weights, experts, KV/state, activations, snapshots and scratch. GPT-OSS/MLA reserve their state before weight placement; Llama/Qwen are physically capped but their early reservation remains pending. The ledger excludes opaque driver/library/graph allocations and keeps a configurable free-memory margin. An old DLL without the allocator ABI refuses an explicitly capped CUDA load. See [PERFORMANCE_CACHE_STACK.md](PERFORMANCE_CACHE_STACK.md), [ENV_REFERENCE.md](ENV_REFERENCE.md) and [USAGE.md](USAGE.md).

## Prefix cache vs KV prompt caching

- **`RBITNET_PREFIX_CACHE`** stores **full responses** for requests where `(prompt, max_tokens, temperature)` matches exactly. It does **not** skip prefill by reusing attention KV.
- **`RBITNET_PREFIX_KV`** (opt-in) **does** reuse tensorial KV for shared token prefixes: dense or paged snapshots, longest-common-prefix agent reuse, and a radix LRU (`RBITNET_PREFIX_KV_RADIX_MAX`). Hits are exposed as `rbitnet_core_prefix_hit` on `/metrics`. Cross-replica reuse still needs sticky co-location (`X-Rbitnet-Session` / `RBITNET_PROXY_STICKY`); see [DEPLOYMENT.md](DEPLOYMENT.md#multiple-replicas-prefix-locality) and [STATUS_AND_ROADMAP.md](STATUS_AND_ROADMAP.md).
- Implementing **hosted-API-style** prompt caching across replicas still needs block-wise policies and L7 co-location — not the default today.

## Multi-replica deployments

- Running several **rbitnet-server** instances behind a load balancer spreads requests randomly unless you add **sticky** or **prefix-aware** routing. Prefer hashing `X-Rbitnet-Session` (or enabling `RBITNET_PROXY_STICKY` on `rbitnet-proxy`). Random spreading defeats prefix KV reuse on a single worker. Document operational expectations when you scale out.

## GGUF / GGML

- **Unknown `ggml_type` values** fail at **load** (mmap GEMV check) or dequant with `UnsupportedGgmlType` / an inference error that includes the **numeric** `ggml_type` and a name. `inspect_gguf` prints a histogram with `decode` vs `UNSUPPORTED`. **I-quants wired for mmap GEMV:** IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ1_S (19), IQ4_NL (20), IQ3_S (21), IQ2_S (22), IQ4_XS (23), IQ1_M (29), plus **Q2_K** (10) for mixed GSQ-RCO rows. Covers [Qwen3.8-27B-GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF). CPU `/v1` IQ3_XXS smoke 2026-10-05: HTTP 200, RSS ~8.2 GiB on 16 GiB / 4 vCPU, ~127 s for 1 completion token. IQ4_NL uses the CPU mmap path. Vision `mmproj` and `-mtp` heads stay out of scope.
- **Tensor names** must follow llama.cpp-style conventions; odd exports may need renaming or loader extensions.
- **BitNet native scope:** the supported native path assumes Microsoft/llama.cpp-style BitNet GGUF naming (`token_embd.weight`, `blk.N.attn_q.weight`, `blk.N.ffn_*`, `output.weight`) and Llama-like metadata (`llama.*` or BitNet aliases for shape fields). Non-Llama BitNet research layouts are not covered yet.

### Architecture support (spike #25 — MoE / MLA gaps)

| Family / slug | Status today | Notes |
|---------------|--------------|-------|
| Llama / Mistral-shaped (`llama`, `mistral`, …) | **Supported** | Built-in Llama loader + runtime. |
| Dense **Qwen3** (`qwen3`) | **Supported** (CPU-first) | Native dense path; **synthetic greedy golden in default CI** + optional Hub golden ([GOLDEN_TESTS.md](GOLDEN_TESTS.md)). |
| **Mixtral MoE** (`mixtral`) | **Supported** (CPU-first spike) | Native top-k expert router; synthetic golden + `/v1` e2e in default CI ([GOLDEN_TESTS.md](GOLDEN_TESTS.md)). |
| Qwen3.5 (`qwen35`, `qwen35moe`) | **Native CPU/CUDA/hybrid** | GDN + gated attention; actual GGUF validation covers dense Qwen3.5-2B text inference. MoE variants are unvalidated. |
| GPT-OSS (`gpt-oss`, `gptoss`) | **Native CPU/CUDA/hybrid** | GPT-OSS-20B tested; biased attention, sinks, sliding window, YaRN, MXFP4 MoE and Harmony turn boundaries. |
| Split MLA + MoE (`deepseek2`) | **Native CPU/CUDA/hybrid** | GLM-4.7-Flash tested. Requires `attn_q_a`, `attn_q_b`, `attn_kv_a_mqa`, separate `attn_k_b` / `attn_v_b` tensors; other DeepSeek layouts fail eager validation. |
| Spark-X2.5 (`spark2_5`) | **CPU MVP** | Dense fused-QKV + ISWA + head gate + GELU. Smoke 1.7B Q4_K_M `/v1` 2026-10-06. CUDA/1M ctx follow-up: [#142](https://github.com/azerothl/Rbitnet/issues/142). |
| Qwen4-35B-A3B (`qwen4exp`) | **Experimental native CPU/hybrid text** | Split GGUF with mmap PLE, gated residual streams, DeltaNet, and causal GQA within the indexer budget. The hybrid profile prioritizes the output head and complete routed-expert banks under `RBITNET_HYBRID_MAX_VRAM_MB` (default 11264 for Qwen4). Spare capacity holds selected trunk projections. Optional native bridges keep the DeltaNet recurrence and GQA cache in VRAM when their projections and sequence state fit. With the current CUDA library and complete layer placement, prompt blocks keep their activations on one CUDA stream across all layers. PLE table reads remain on the host. Missing CUDA symbols or incomplete placement use the available smaller blocks or the layer-by-layer path. Longer sparse contexts, MTP and vision remain open. |
| Vision / `mmproj` / `image_url` | **LLaVA-class opt-in** | Without a loaded mmproj, image parts → HTTP **501** `vision_not_supported`. With `RBITNET_MMPROJ` (or sibling `mmproj-*.gguf`), LLaVA MLP encode + Llama patch inject is supported; remote `http(s)` image URLs are not fetched. Smoke: [2026-10-08-llava-vision-smoke](benchmarks/2026-10-08-llava-vision-smoke/README.md). Qwen-VL / Gemma 3 / other projectors remain out of scope. [#143](https://github.com/azerothl/Rbitnet/issues/143). |
| Roadmap GLM tag (`glm4moe`) | **Llama-shaped only** | Separate architecture from GLM-4.7-Flash; incompatible tensors still fail at startup. |

When a roadmap slug’s tensors match the Llama loader, inference is real while [`ModelExecutor::family`](../crates/bitnet-core/src/model/executor.rs) still reports the roadmap slug.

MXFP4 (GGML **39**), Q5_0 and Q5_K have mmap CPU matvec and optional resident CUDA kernels, without expanding all expert weights to F32.

CUDA attention keeps F32 K/V on device for capacities up to **8192**. Compatible Llama graphs retain complete token activations on GPU. Dense Qwen GDN/convolution blocks are resident; `RBITNET_CUDA_QWEN_FULL=1` also retains full attention, FFN and the output head across all layers on one stream. Unsupported layouts, options or older DLLs retain the prior partial path; `RBITNET_REQUIRE_QWEN_FULL=1` refuses that fallback. Qwen prefix reuse restores attention K/V together with exact recurrent checkpoints. Llama and Qwen dense have opt-in block prefill and compensated Tensor Core projections. GPT-OSS fixed resident banks also support opt-in ordered quantized block prefill (1..32 positions), with grouped routed FFNs and a native all-position verifier ABI. GPT segmented/cache/partial placement share opt-in block prefill (batched attention/router; host-admitted FFN). GLM prefill remains sequential until MLA block prefill lands. MoE decode fusion is separately opt-in and has no established general speed gain. `RBITNET_CUDA_GPT_FULL=1` retains the complete GPT-OSS token pipeline when all fixed banks fit, or attention/KV/router/head with host-admitted FFN segments for cache/partial/hybrid placement. Both variants support immutable truncated prefixes when the optional snapshot ABI exists. `RBITNET_REQUIRE_GPT_FULL=1` refuses a missing requested resident pipeline/backbone; segmented CPU routed-FFN fallback remains permitted. Metadata explicitly reports this mode rather than claiming a completely resident model. Each host-admitted layer requires synchronization; older fixed DLLs can lack snapshots and older segmented ABIs fall back unless required.

`RBITNET_CUDA_MLA_FULL=1` retains compatible GLM MLA projections, compressed F32 latent/RoPE cache, router, shared FFN and head on CUDA/hybrid. Host expert admission still synchronizes every routed layer; only an unadmitted routed FFN crosses back to CPU. Fixed placement, shared expert caches and truncated immutable prefixes are supported. `RBITNET_REQUIRE_MLA_FULL=1` refuses an unavailable pipeline. Other split-MLA exports, biased projections, 128 or more experts and missing backbone capacity are not certified. Large MoE exports can use the explicit FFN fallback when selected experts cannot fit. Small caches can slow inference through repeated weight transfers. True GPU batching, physical GPU KV pages and reduced-precision device KV remain pending. MLA's architectural compression is not KV quantization. See [MLA validation and ablations](benchmarks/2026-10-03-mla-full/README.md), [Qwen block validation](benchmarks/2026-10-03-qwen-block-prefill/README.md), [GPT-OSS validation and comparisons](benchmarks/2026-10-03-gpt-full/README.md), [options and limits](PERFORMANCE_CACHE_STACK.md) and [architecture matrix](ARCHITECTURE_GGUF_MATRIX.md).

## Tokenizer

- The bundled generation path loads **`tokenizer.json`** (Hugging Face `tokenizers`) or **`tokenizer.model`** (SentencePiece) via env / beside the GGUF. Prefer `tokenizer.json` when both exist. See [USAGE.md](USAGE.md) and [STUBS_AND_MVP_AUDIT.md](STUBS_AND_MVP_AUDIT.md).

## Research directions (not shipped)

- **Training-free speculative decoding** beyond the shipped PLD / n-gram path (for example methods in the spirit of [SPECTRA, ACL 2025](https://aclanthology.org/2025.acl-long.685/)) would be a separate research or prototype track, not a dependency of the HTTP server today.

## HTTP server

- **Inference timeout / cancel:** Long generations are cut off with HTTP 504 after `RBITNET_INFERENCE_TIMEOUT_SECS`. The server aborts the tokio `spawn_blocking` join handle **and** sets a cooperative cancel flag checked at **token boundaries** on the Llama decode/prefill path (and Qwen paths). Mid-generation abort should stop further tokens under that bound; Tokio still cannot hard-kill an in-flight matmul, so capacity planning still matters for worst-case wall time of one step.
- **Concurrency:** At most `RBITNET_MAX_CONCURRENT` generations at once; extra requests receive HTTP 503.
- **Auth:** When `RBITNET_API_KEY` is set, protect upstream with TLS and a reverse proxy for anything beyond localhost.

## Structured generation

JSON-object/schema and tool-call generation are unsupported. Engine entry points refuse the ASCII-ID research mask; HTTP returns 501 before SSE or inference admission. The standalone schema validator can validate already-produced text but does not constrain model generation. Ordinary text remains available, including when tools are explicitly disabled. See [STRUCTURED_OUTPUT.md](STRUCTURED_OUTPUT.md).
