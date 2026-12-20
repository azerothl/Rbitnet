# Environment variable reference

Single index for **`rbitnet-server`** / **`rbitnet serve`** and **`bitnet-core`** tuning. Defaults apply when a variable is unset unless noted.

## Qwen4 hybrid CUDA (v0.3.3)

| Variable | Default | Effect |
| --- | --- | --- |
| `RBITNET_QWEN4_CUDA_AUTO` | 1 | Set to 0 for the previous defaults. Explicit tuning still applies. |
| `RBITNET_QWEN4_CUDA_CHUNK_TOKENS` | Automatic | Override the prompt batch size. Eligible resident models support up to 512 tokens. |
| `RBITNET_QWEN4_CUDA_GRAPHS` | Automatic | Set to 0 to disable decode graphs or 1 to request capture. |
| `RBITNET_QWEN4_CUDA_PREFILL_GRAPHS` | 0 | Separate experimental prompt graph option. |

Automatic INT8 MMA can change output as free memory varies between requests.
See the [Qwen4 GPU requirements and VRAM thresholds](https://github.com/azerothl/Rbitnet/blob/v0.3.3/docs/WINDOWS_CUDA.md#qwen4-35b-a3b).

## HTTP server (`bitnet-server`)

| Variable | Type | Default | Notes |
|----------|------|---------|--------|
| `RBITNET_BIND` | `host:port` | `127.0.0.1:8080` | Listening address. CLI `--bind` sets this if env unset. |
| `RBITNET_API_KEY` | string | (none) | If set, `/v1/*` requires `Authorization: Bearer` or `X-API-Key`. Health/metrics paths stay open. CLI `--api-key` sets this if env unset. |
| `RBITNET_MAX_BODY_BYTES` | usize | `1048576` | JSON body cap; HTTP **413** if exceeded. Invalid â†’ startup error. |
| `RBITNET_MAX_PROMPT_CHARS` | usize | `256000` | UTF-8 character cap on constructed prompt; HTTP **400**. Must be â‰¥ 1. |
| `RBITNET_MAX_PROMPT_TOKENS` | u32 | (none) | Optional: cap on tokenizer-encoded prompt length (checked before inference); HTTP **400**. Must be â‰¥ 1 when set. |
| `RBITNET_MAX_TOKENS_CAP` | u32 | `8192` | Hard ceiling on client `max_tokens`; HTTP **400** above cap. Must be â‰¥ 1. |
| `RBITNET_MAX_CONCURRENT` | usize | `4` | Concurrent generations; HTTP **503** when saturated. Coerced to â‰¥ 1. |
| `RBITNET_INFERENCE_TIMEOUT_SECS` | u64 | `600` | Wall-clock limit per completion; HTTP **504**. Coerced to â‰¥ 1 second. |
| `RBITNET_REQUIRE_MODEL_MATCH` | flag | off | If `1`/`true`/`yes`, OpenAI `model` must match server/registry id. |
| `RBITNET_CORS_ANY` | flag | off | If `1`, allow any origin on CORS (dev-style). |
| `RBITNET_MODEL_REGISTRY` | path | (none) | JSON registry for multi-model; see [USAGE.md](USAGE.md). |
| `RBITNET_ACTIVE_MODEL_ID` | string | (none) | Registry key when JSON has no `default`. |
| `RBITNET_ADMIN_TOKEN` | string | (none) | Enables `POST /v1/admin/unload` and `POST /v1/admin/reload` with matching header. |
| `RBITNET_IDLE_UNLOAD_SECS` | u64 | (none) | After idle, recycle child runners (**proxy** â€” recommended multi-model path) or swap engine for stub (single-process server). See [RUNNER_PROXY_SPEC.md](RUNNER_PROXY_SPEC.md). Metric: `rbitnet_model_unloads_total`. |
| `RBITNET_CHAT_BASE_URL` | URL | `http://127.0.0.1:8080/v1` | Default base URL for `rbitnet chat`; `/v1` is appended when omitted. |

## Runner proxy (`rbitnet-proxy`)

| Variable | Type | Default | Notes |
|----------|------|---------|--------|
| `RBITNET_PROXY_BIND` | `host:port` | `RBITNET_BIND` or `127.0.0.1:8080` | Parent proxy listen address. |
| `RBITNET_MODEL_REGISTRY` | path | required | JSON registry; each model id becomes one supervised worker in local mode. |
| `RBITNET_RUNNER_BIN` | path/name | sibling `rbitnet-runner`, then `PATH` | Worker executable spawned per model id. |
| `RBITNET_RUNNER_READY_TIMEOUT_SECS` | u64 | `60` | Time for child `GET /ready` to become 2xx. |
| `RBITNET_PROXY_REQUEST_TIMEOUT_SECS` | u64 | `600` | Upstream native child request timeout. |
| `RBITNET_PROXY_STICKY` | flag | off | If `1`/`true`/`yes`, bind sticky session ids to model ids and echo `X-Rbitnet-Session` / `X-Rbitnet-Sticky-Bucket`. Session from header, `rbitnet_session` cookie, or body `session`/`user`. |
| `RBITNET_PROXY_REPLICAS` | u32 | `1` | Planned replica count for sticky hash-bucket plumbing. Does not spawn extra children today (still one runner per model id); use with an external LB hashing `X-Rbitnet-Session`. |
| `RBITNET_INFERENCE_BACKEND` | string | `local` | Normal builds accept local native workers only. External delegation values require the dev-only Cargo feature `experimental-external-backends`. |
| `RBITNET_VLLM_BASE_URL` | URL | (none) | Ignored by default builds; only used when an experimental external backend is compiled in. |

## Core / model loading (`bitnet-core`)

| Variable | Default | Notes |
|----------|---------|--------|
| `RBITNET_MODEL` | (none) | Path to one `.gguf` file. |
| `RBITNET_TOKENIZER` | (auto beside GGUF) | `tokenizer.json` or `tokenizer.model`. |
| `RBITNET_CHAT_FORMAT` | auto template / `raw` fallback | Explicit `raw`, `llama3`, or `chatml`; when unset, render the discovered GGUF/tokenizer Jinja chat template. Thinking is disabled where the template supports it; GPT-OSS reasoning effort is low. |
| `RBITNET_CHAT_TEMPLATE` | (none) | Custom Jinja or simple placeholder template (`{messages}`, `{prompt}`, `{system}`, `{user}`, `{assistant}`); overrides format and discovered template. Invalid Jinja is an HTTP 400. |
| `RBITNET_STUB` | off | Synthetic completions; no weights. |
| `RBITNET_TOY` | off | Tiny in-process toy LM; no GGUF. |
| `RBITNET_BACKEND` | `auto` | Default **`auto`**: CUDAâ†’ROCmâ†’CPU, architecture-aware CPU selection for Qwen3/Mixtral. Explicit `cpu`, `cuda`, `hybrid`, `rocm`; unsupported GPU requests fail during load. `vulkan` (aliases `intel`, `oneapi`, `level-zero`) and `metal` have diagnostic prototypes only and are refused for GGUF inference. See [USAGE.md](USAGE.md), [GPU_NATIVE_ROADMAP.md](GPU_NATIVE_ROADMAP.md). |
| `RBITNET_EXECUTION_PROFILE` | `off` | `auto` selects the opt-in `bitnet-i2s-cpu-v1` profile for a BitNet GGUF containing I2_S tensors when the backend is automatic. This uses the existing CPU reference while packed CUDA I2_S qualification is pending. Other GGUFs and explicit backend choices use generic dispatch. Force `bitnet-i2s-cpu-v1` to benchmark a compatible model with `RBITNET_BACKEND=auto` or `cpu`. Loaded-model metadata exposes `execution_profile.id` and `execution_profile.reason` alongside backend and acceleration data. The active GGUF also publishes `rbitnet_execution_profile_info` on `/metrics`. |
| `RBITNET_CUDA_QUANT_LIB` | unset | Absolute path to `rbitnet_cuda_quant64.dll` / `librbitnet_cuda_quant.so` for Gate E device kernels (`native/cuda_quant`). |
| `RBITNET_CUDA_ATTENTION` | on for native CUDA/hybrid dense KV, except BitNet | `0`/`false`/`no` forces CPU attention. `1`/`true`/`yes` forces it on, including BitNet. BitNet (`rope_neox`) defaults to CPU attention so the long-context logit tie matches the CPU f32 window. Fused all-head GQA/MQA, sliding window and sinks; resident F32 KV, maximum CUDA capacity 8192. Missing symbols/unsupported cache fall back to CPU. |
| `RBITNET_MAX_SEQ` | `8192` for native Qwen/GPT/MLA | Positive context capacity, capped by the model's metadata; CUDA attention above 8192 falls back to CPU. Does not change the existing Llama configuration. |
| `RBITNET_ARCHITECTURE` | (from GGUF) | Override `general.architecture`. |
| `RBITNET_MODEL_FAMILY` | `auto` | Architecture hint when no GGUF (stub/toy). |
| `RBITNET_PREFIX_CACHE` | off | Cache full duplicate completions (not KV). |
| `RBITNET_PREFIX_CACHE_MAX_ENTRIES` | `64` | Prefix response cache size. |
| `RBITNET_PREFIX_KV` | off | Dense/paged KV snapshot reuse for shared prompt prefixes (prefill skip). Prefer on for â‰¥2 concurrent interactive sessions (`rbitnet tune interactive`). Enables radix + LCP agent reuse. |
| `RBITNET_PREFIX_KV_MAX_ENTRIES` | `32` | LRU size for execution-time prefix KV snapshots. |
| `RBITNET_PREFIX_KV_RADIX_MAX` | `256` | Max radix leaf entries (LRU eviction). |
| `RBITNET_PREFIX_KV_MIN_TOKENS` | `8` | Minimum LCP tokens before previous-request prefix restore counts as a hit. |
| `RBITNET_SESSIONS` | off | Enable session store (also implied by `RBITNET_CONTINUOUS_BATCHING`). |
| `RBITNET_MODEL_SHA256` | (none) | Expected SHA-256 hex of the GGUF; verified after install/download when set. |
| `RBITNET_TRUSTED_MODELS_ONLY` | off | If `1`, refuse Hub downloads outside the curated catalog and require a known SHA-256 on curated install. |
| `RBITNET_CUDA_GRAPH` | off | Legacy scheduling diagnostics (`llama/cuda_graph.rs`); does not launch device graphs or increment native replay metrics. |
| `RBITNET_CUDA_RESIDENT` | auto | Fully resident dense Llama graph when every projection is on CUDA, KV is dense and prefix reuse is off; `0` restores per-projection execution. Unsupported models/DLLs retain their existing path. |
| `RBITNET_CUDA_RESIDENT_GRAPH` | on | Capture/replay the resident Llama token graph; `0` executes the same device kernels eagerly for ablation. |
| `RBITNET_CUDA_PREFILL` | off | `1` enables resident Llama block prefill. Experimental `auto` uses blocks for at least 32 uncached tokens on dense F32 KV, selecting Tensor Cores for eligible projections unless overridden. It keeps resident token graphs for short suffixes or a refused block allocation. |
| `RBITNET_CUDA_MOE` | auto | Resident routed FFN graph for GPT-OSS/MLA layers with all three expert matrices on CUDA; `0` restores the individual expert path. |
| `RBITNET_MOE_EXECUTION` | `cache` | Routed FFN policy for the shared GPT-OSS/MLA runtime. `cpu` uses CPU quantized SIMD for expert projections and omits unused GPU expert banks/cache; resident backbone placement remains. `adaptive` calibrates per-layer CPU/GPU wall time plus actual fill cost and probes every 128 decisions. It selects the whole routed FFN and forces GPT segments; this does not overlap CPU/GPU expert work. See [measurements and limits](PERFORMANCE_CACHE_STACK.md). |
| `RBITNET_MOE_OVERLAP` | `0` | Experimental mixed CPU/CUDA execution for resident MLA with `RBITNET_MOE_EXECUTION=cache` and an expert cache. A mixed route runs already-cached experts on CUDA and the remaining experts on the CPU, then combines their outputs in router order. Whole-route placements use the established path. See [GLM measurements and transfer tradeoffs](benchmarks/2026-12-01-backlog-acceptance/README.md#cpu-and-gpu-expert-overlap-on-glm-204). |
| `RBITNET_CUDA_DEVICE_BUDGET_MB` | off (`0`) | Optional process-wide cap on model-managed CUDA allocations: Rust weights/expert slots and native KV, recurrent states, activations, snapshots and scratch. Requires the new native memory ABI; unsupported DLLs refuse CUDA with this option. GPT-OSS/MLA reserve their state before weight placement. Llama/Qwen allocations are capped but their early state reservation is still separate work. Single current CUDA device; opaque driver/library/graph memory is excluded. |
| `RBITNET_CUDA_DEVICE_MARGIN_MB` | `256` | Free-device margin when configuring the managed cap. Effective cap is the requested cap limited by live managed bytes plus current free device memory minus this margin. An active process's cap cannot be raised by another loader; a failed free remains charged. |
| `RBITNET_CUDA_QWEN_RECURRENT` | auto | Complete dense Qwen3.5 recurrent blocks on CUDA when their eight projections are resident/supported. Retains convolution and F32 GDN state; `0` uses the CPU recurrent path. Qwen MoE and unsupported head layouts retain their existing path. |
| `RBITNET_CUDA_QWEN_RECURRENT_GRAPH` | on | Capture/replay each supported recurrent block; `0` runs the same block kernels eagerly. |
| `RBITNET_CUDA_HEAD` | off | Experimental resident output RMSNorm/projection and GPU greedy reduction for Qwen/GPT-OSS/MLA: `1` enables it when supported/resident. Current Windows ablations show no speed gain, so it stays opt-in. Sampling, penalties and JSON keep full F32 logits and the common sampler. |
| `RBITNET_CUDA_SPLIT_KV` | Llama dense CUDA and dense Qwen: on unless `0`. GPT-OSS, MLA, and Llama paged or encoded KV: off unless `1` | Exact attention in 256-position splits plus a stable softmax merge (including GPT-OSS sinks). Read when creating native contexts; fixed scratch/grid supports device-position graph replay. Only a supporting DLL executes it; `rbitnet_core_gpu_split_attention_queries_total` counts actual layer/query positions. Original F32 cache representation and router/model remain. |
| `RBITNET_CUDA_GPT_FULL` | off | Resident GPT-OSS attention/KV, router and head on CUDA/hybrid: sinks/windows, biased OAI FFN and existing sampling. Fully resident fixed banks use a whole-token graph; dynamic caches or partial banks use host-admitted per-layer segments and routed-FFN fallback. Backbone weights, AVX2/AVX512 quant SIMD and a supporting DLL must fit; context <=8192, no leading dense/shared/grouped variant. Metadata distinguishes complete GPU tokens from segmented execution. |
| `RBITNET_CUDA_GPT_FULL_GRAPH` | on when resident pipeline enabled | `0` runs the same fixed/segmented GPT kernels eagerly. `rbitnet_core_gpu_gpt_full_tokens_total` counts completed resident-pipeline tokens; it includes segmented tokens with possible routed fallback. Metadata and resident/fallback FFN counters report actual placement. |
| `RBITNET_CUDA_GPT_SEGMENTED` | off | `1` forces host-admitted GPT segments even when fixed banks fit, for ablation. Cache/partial placement select these segments automatically. IDs/probabilities return per layer; selected owners stay leased through synchronous finish. |
| `RBITNET_CUDA_GPT_PREFILL` | off | Opt-in causal GPT-OSS block prefill with the fixed-bank full pipeline. Quantized projections consume several tokens per launch; grouped routed FFNs retain original router slots, biases, quant bytes and reductions. Dynamic cache, partial banks and CPU/adaptive policies retain serial segments. |
| `RBITNET_CUDA_GPT_PREFILL_TOKENS` | `16` | GPT-OSS block capacity. Fixed banks support 1..512 and retry smaller blocks down to 32 if the workspace is refused. Segmented execution supports 1..32. Above 32, the all-position verification buffers are allocated on demand. All allocations count against the CUDA budget. |
| `RBITNET_CUDA_MOE_REUSE` | off | Set to `1` before launch to group fixed-bank GPT-OSS and MLA expert assignments in parallel during block prefill. Up to four assignments share decoded MXFP4, Q4_K, Q5_K, Q6_K or Q8_0 weights. Requires at least two tokens. Explicit MXFP4 tiles take precedence. |
| `RBITNET_CUDA_ORDERED_REUSE` | off | Set to `1` before launch to share GGUF row decoding across four tokens on eligible ordered CUDA projections (at least four tokens and 512 rows, no explicit tile). Also enables compact Q4_0 and Q5_0 loads in the common CUDA matrix-vector path. Leaves SIMT and TF32 block selection unchanged. See [measurements](benchmarks/2026-12-12-shared-cuda/README.md). |
| `RBITNET_CUDA_ORDERED_TILE` | off | Set to `1` before launch to enable both reuse paths above, wider Q5_0 and Q4_K projection tiles, paired MXFP4 experts and optimized GPT-OSS routing and QKV decode on supported shapes. For the [GPT-OSS benchmark](benchmarks/2026-12-12-ordered-tiles/README.md), use fixed banks, `RBITNET_CUDA_GPT_PREFILL=1`, `RBITNET_CUDA_GPT_PREFILL_TOKENS=512` and `RBITNET_CUDA_GPT_PREFILL_TILE=0`. |
| `RBITNET_CUDA_GPT_PREFILL_TILE` | off | `1` additionally shares original MXFP4 bytes through CUDA shared-memory tiles. Its measured 32-token configuration is slower than ordered 16-token blocks on the test machine; experimental, no default enablement. |
| `RBITNET_REQUIRE_GPT_PREFILL` | off | `1` refuses a requested GPT block path when fixed banks, its optional native ABI or workspace capacity are unavailable. Without it, the existing serial path remains available. |
| `RBITNET_CUDA_MOE_FUSED` | off | Optional resident routed-FFN fusion. Matching gate/up formats combine both dots, biases and activation; down/bias/router combination shares one kernel. Mixed gate/up formats retain their two dots. Original GGUF bytes and selected-slot reduction order remain. GPT block FFNs use their separate grouped kernels and do not count as fused decode FFNs. |
| `RBITNET_REQUIRE_FUSED_MOE` | off | `1` refuses missing fusion ABI or resident expert contexts. Measured GPT-OSS speed is close to the original kernels; opt-in and no general speed claim. |
| `RBITNET_REQUIRE_GPT_FULL` | off | `1` rejects an unavailable requested GPT resident pipeline, including a missing segmented ABI or insufficient backbone/state capacity. This experimental option accepts documented routed-FFN fallback in segmented mode; it does not require every expert bank on GPU. Older fixed DLLs retain their compatible fixed path but may lack optional snapshots. |
| `RBITNET_CUDA_MLA_FULL` | off | Resident split-MLA backbone, compressed latent/RoPE cache, router, shared FFN and head on CUDA/hybrid. Supports the checked unbiased GLM layout, fewer than 128 experts, context <=8192 and AVX2/AVX512 quant SIMD. Each layer returns selected IDs/probabilities for host admission; leased fixed/cached experts execute on GPU, or the routed FFN falls back to CPU. This is not complete model residency. |
| `RBITNET_CUDA_MLA_FULL_GRAPH` | on when resident MLA enabled | `0` runs the same segmented MLA kernels eagerly. `rbitnet_core_gpu_mla_full_tokens_total` counts successfully completed resident tokens. |
| `RBITNET_REQUIRE_MLA_FULL` | off | `1` rejects a missing/incompatible resident MLA pipeline or an insufficient backbone/state budget; otherwise the existing partial runtime remains available. |
| `RBITNET_CUDA_PREFILL_TF32X3` | off | Compensated Tensor Core GEMM for large resident Llama or dense Qwen block projections; requires their respective prefill option and SM80+. Small projections remain SIMT. Explicit native configuration and actual launch counter; approximate F32 accuracy, no bit-exact guarantee. See [PERFORMANCE_CACHE_STACK.md](PERFORMANCE_CACHE_STACK.md). |
| `RBITNET_CUDA_VERIFY_ORDERED` | off | Experimental ordered layer projections for multi-position resident Llama speculative verification with F32 KV. Requires a native CUDA library with `rbitnet_cuda_llama_configure_ordered_verify`. |
| `RBITNET_LLAMA_CUDA_BATCH` | off | Experimental CUDA matrix projections for multi-token prefill in the host Llama and BitNet runtime. Requires a native CUDA library with the GEMM symbol. Retains per-token projection as a fallback and leaves single-token decode unchanged. |
| `RBITNET_I2S_CUDA` | off | Experimental compact GPU placement of BitNet I2_S matrices. Uses the CPU i8 activation quantizer and a resident CUDA GEMV. Falls back to CPU if the native symbol or resources are unavailable. |
| `RBITNET_CUDA_QWEN_FULL` | on | Dense Qwen3.5 CUDA token pipeline (attention, GDN, FFN, output head) when the backend is CUDA, the model is dense, and context capacity is at most 8192. Set `0` to keep the partial path. A missing CUDA library skips the pipeline. |
| `RBITNET_CUDA_QWEN_PREFILL` | on | Causal dense Qwen block prefill with the full CUDA pipeline, up to 128 tokens and bounded by `RBITNET_PREFILL_CHUNK_TOKENS`. Set `0` to keep the serial GPU pipeline. Batched projections, convolution and GDN scan, last-token logits only, one sync per block. Stops at exact prefix checkpoint boundaries. Old DLL/missing workspace retain the serial GPU pipeline. |
| `RBITNET_QWEN3_PAGED_Q8` | off | Experimental CPU KV cache for dense Qwen3 with 32-token pages and Q8 encoding. The prototype can change generated text and reduce speed. The default cache is dense F32. |
| `RBITNET_CPU_SIMD_QUANT` | on | Decode packed weights into AVX2/FMA registers with F16C; `0` restores the older block decoder. Activations remain F32. |
| `RBITNET_CPU_AVX512` | auto | Use 16-lane kernels when AVX512F/BW are available; `0` uses the 8-lane AVX2 path. |
| `RBITNET_Q4K_Q8K` | off | Experimental CPU Q4_K GEMV with Q8_K activations and AVX2. Changes numerical rounding and may change generated text. Leaves batched prefill on its current kernel. |
| `RBITNET_PROFILE_Q4K_POOL` | off | Time dispatch and completion around the original CPU Q4_K GEMV worker bands. The outside-work counter excludes any scheduling cost hidden by other active workers. |
| `RAYON_NUM_THREADS` | available CPUs | Also controls the dedicated quantized matvec pool; set before loading a runtime. |
| `RBITNET_MTP_K` | `1` | Reserved for native multi-token prediction. Values greater than 1 are rejected because no native MTP head is supported. |
| `RBITNET_KV_POOL` | off | Enable process-wide shared physical KV pages end-to-end (`kv_pool.rs`). Implies paged slabs for Llama runtime; reclaim on `clear()` / sequence close. Prefer with `RBITNET_LLAMA_PAGED_KV=1`. Bench: `scripts/bench_paged_kv.sh`. |
| `RBITNET_KV_POOL_MAX_SEQS` | `8` | Max concurrent sequences / per-seq logical page budget divisor in `PagedKvPool`. |
| `RBITNET_KV_SIDECAR_URL` | (none) | Optional external KV sidecar base URL; see [KV_SIDECAR_SPEC.md](KV_SIDECAR_SPEC.md). |
| `RBITNET_KV_SIDECAR_TIMEOUT_SECS` | `30` | Sidecar HTTP timeout. |
| `RBITNET_INFERENCE_TIMEOUT_SECS` | (server) | Same name used by server for HTTP timeout; core cancellation hooks align with server layer. |
| `RBITNET_MAX_WEIGHT_BYTES`, `RBITNET_MAX_LOAD_BYTES`, `RBITNET_MAX_VRAM_MB`, `RBITNET_BUDGET_MAX_SEQ` | (none) | Load guardrails; see [LIMITATIONS.md](LIMITATIONS.md). |
| `RBITNET_CONTINUOUS_BATCHING` | off | Enable Sarathi-style stall-free batching (`run_batch_waves`); decode-first + chunked prefill. |
| `RBITNET_FUSED_MULTI_SEQ` | off | Sarathi admits prompt chunks through `generate_prefill_batch` and sends decode waves to `generate_decode_batch`. CUDA resident Llama runs Native shared batch prefill + decode (#96); CPU/BitNet/Qwen stay sequential. See [FUSED_MULTI_SEQ.md](FUSED_MULTI_SEQ.md). |
| `RBITNET_CUDA_FUSED_DECODE` | off | Explicit enable when not using `RBITNET_FUSED_MULTI_SEQ`; same CUDA batch decode path as above. |
| `RBITNET_CUDA_FUSED_DECODE_SLOTS` | `8` | Max concurrent KV owners for scheduler fused decode (1â€“8). |
| `RBITNET_CUDA_FUSED_DECODE_ORDERING` | `0` | Native batch GEMM layout (`0` ordered, `1` interleaved). |
| `RBITNET_CUDA_CONTINUOUS_ADMISSION` | `fifo` | CUDA Llama live-worker admission policy: `fifo` eagerly fills available KV slots; experimental `adaptive` reserves decode rows and current prefill chunks before admitting another owner. Requires `RBITNET_CUDA_CONTINUOUS=1`; it is not a Qwen/GPT/MoE fused forward. |
| `RBITNET_CUDA_LIVE_SSE_MUX` | off | With `RBITNET_CUDA_CONTINUOUS=1`, permits the Sarathi fused flags and routes CUDA Llama/F32-KV requests through the owned live worker. Per-request SSE token deltas share decode waves; arrival, cancellation, disconnect, sampling, and terminal state remain owner-local. See [CONTINUOUS_LLAMA.md](CONTINUOUS_LLAMA.md). |
| `RBITNET_ITERATION_TOKEN_BUDGET` | `2Ã—chunk` | Token budget per stall-free iteration (see [USAGE.md](USAGE.md)). |
| `RBITNET_PREFILL_CHUNK_TOKENS` | `128` | Prefill chunk size for runtime loops and scheduler admission. |
| `RBITNET_SPECULATIVE`, `RBITNET_SPEC_DRAFT_RATIO_*` | varies | Speculative draft path; see [USAGE.md](USAGE.md). |
| `RBITNET_DRAFT_PATH` | `ngram` when speculative on else `target` | Speculative draft source: `ngram`/`pld` (prompt-lookup, no weights), `toy`, or `target`. |
| `RBITNET_DRAFT_MODEL` | (none) | Path reserved for a small GGUF draft model. Current builds recognize the path and fall back to the lightweight n-gram draft until separate draft-model verification is wired. |
| `RBITNET_STRUCTURED_OUTPUT` | `off` | `json`, `tool`, `tool-call`, and `tool_call` request unimplemented structured generation: Engine/CLI error and HTTP 501 before opening SSE. The ASCII-ID mask remains a low-level research fixture, not a GGUF grammar. |
| `RBITNET_LLAMA_WEIGHT_MODE` | `auto` | Llama-lineage matrices: **`dense`** (legacy: full `tensor_to_f32` at load, high RAM), **`mmap_quant`** (quantized weights stay in the GGUF mmap; row-wise GEMV), **`auto`** (mmap when every weight tensor uses a supported GGML type for mmap GEMV; otherwise dense). |
| `RBITNET_QUANT_KERNEL` | `auto` | Quantized matvec backend: `auto`/CPU parallel, `scalar`, or `cuda` to use optional native symbols for F32, Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K and MXFP4 with CPU fallback. Resident CUDA matrices use their device kernel directly. |
| `RBITNET_I2S_THREADS` | `4` | Worker cap for single-token I2_S GEMV (decode). The ternary dot is bandwidth/compute-bound and 4 workers beat 8/16 on measured Ryzen hosts. |
| `RBITNET_I2S_BATCH_THREADS` | pool size | Worker count for multi-token I2_S prefill tiles (row-reuse batch kernel). Full pool by default; measured best at 16 on a 9800X3D ([2026-11-09 bench](benchmarks/2026-11-09-i2s-prefill-batch-195/README.md)). |
| `RBITNET_I2S_AVX512` | off | `1` opts into the AVX-512 I2_S dots (single + x4 batch, pre-shuffled activations). Faster single-threaded, but loses end-to-end under SMT contention on Zen 5 â€” off by default. |
| `RBITNET_QUANT_PAR_MIN_ROWS` | `128` | Minimum output rows before the CPU quantized matvec path splits work across a reusable thread pool (`rayon`). |
| `RBITNET_BLAS` | off | If `1`/`true`/`yes`, loads **OpenBLAS** dynamically (`cblas_sgemv`) for Llama **CPU/hybrid** attention score GEMV and **dense** `f32` matvec helpers when the library is found on `PATH` / `LD_LIBRARY_PATH` / default search. See [USAGE.md](USAGE.md). |
| `RBITNET_ATTN_EXACT` | off | `1` uses dense F32 score and softmax attention in the CPU Llama/BitNet path, bypassing online AVX2/FMA grouped attention and its tiled fallback. The setting is read once per process. See the [BitNet I2_S qualification](benchmarks/2026-12-10-bitnet-i2s-logits/README.md). |
| `RBITNET_SLIM_ATTENTION` | off | If `1`/`true`/`yes`/`on`, Llama CPU/hybrid decode uses SlimAttention 1D tiled online-softmax (`llama::slim_attention`) instead of contiguous scoresâ†’softmaxâ†’V. Default off. |
| `RBITNET_SLIM_ATTENTION_TILE` | `16` | Tile width (tokens) along the KV sequence when SlimAttention is on. Must be â‰¥ 1. |
| `RBITNET_LLAMA_MATMUL` | (unset) | Reserved hook: `ggml` requests a future native ggml bridge (still Rust kernels today). Meaningful only when `bitnet-core` is built with `--features experimental-ggml-kernels`; see [GOLDEN_TESTS.md](GOLDEN_TESTS.md). |
| `RBITNET_HYBRID_POLICY` | `layers` | Hybrid layer-selection policy: `layers` keeps explicit/early-layer behavior, `hotcold` selects deeper hot decode layers first, `auto` uses explicit `RBITNET_HYBRID_LAYERS` when present then hot/cold selection. |
| `RBITNET_HYBRID_LAYERS` | `auto` | With `RBITNET_BACKEND=hybrid`, comma/range list of Llama layers to offload (`0`, `0-3`, `0,2,4`). If unset, the loader selects early layers within `RBITNET_HYBRID_MAX_VRAM_MB`. |
| `RBITNET_HYBRID_MAX_VRAM_MB` | hybrid `512`; CUDA Llama and native Qwen/GPT/MLA `12288` | Soft weight placement budget. Quantized Llama auto/native Qwen/GPT/MLA count actual packed bytes; native models prefer output + attention/shared projections before routed experts. The CUDA Llama default keeps an 8B Q4 resident; a 4096 MiB plan left the tail on CPU and disabled the resident graph. Qwen's extra small head projections count toward the same budget. KV, recurrent states, allocator and driver overhead are additional. |
| `RBITNET_HYBRID_MIN_ROWS` | `512` | Minimum matrix output rows for Llama hybrid upload; smaller matrices stay on CPU. |
| `RBITNET_HYBRID_OUTPUT` | CUDA on, hybrid off | Llama output head placement; `0`/`false`/`no` disables it. Automatic placement reserves its budget before selecting layers. |
| `RBITNET_HYBRID_LOG` | off | Reserved flag for verbose hybrid diagnostics; current builds always log the selected offload plan at runtime creation. |
| `RBITNET_LLAMA_PAGED_KV` | off | **`1`** enables paged KV storage for **Llama** GGUF (see [USAGE.md](USAGE.md)). |
| `RBITNET_KV_BACKEND` | `cpu` | KV backend hint. `gpu`/`cuda` marks paged KV as GPU-planned and keeps CPU fallback until native KV device storage is available. |
| `RBITNET_KV_QUANT` | `off` | Paged Llama KV format: `off`/`f32`, `q8`, or `q4`. Q8/Q4 use compact pages only (no F32 twin); decode-on-read for attention. Requires `RBITNET_LLAMA_PAGED_KV=1` (or pool). See [USAGE.md](USAGE.md) + `scripts/bench_kv_q8.sh`. |
| `RBITNET_PAGED_KV`, `RBITNET_PAGED_KV_*` | varies | Qwen35 attention scaffolding; Llama paged mode reads `PAGE_TOKENS` / `MAX_PAGES` via [`PagedKvCache`](../crates/bitnet-core/src/paged_kv.rs). |

## Tests only

| Variable | Purpose |
|----------|---------|
| `RBITNET_TEST_GGUF` | Optional path for `bitnet-core` integration smoke tests. |
| `RBITNET_SMOKE_MAX_TOKENS` | Only **`cargo run -p bitnet-core --example engine_smoke`**: caps **`max_tokens`** (default `8`) for long CPU runs on large GGUFs. |

For curl examples and Prometheus names, see [USAGE.md](USAGE.md).
