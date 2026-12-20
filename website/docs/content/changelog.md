# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.3] - 2026-12-20

### Changed

- Qwen4 35B A3B hybrid CUDA inference now selects INT8 MMA prompt batches and decode graphs automatically on eligible GPUs. Free VRAM determines the batch size. Quantization can change generated text. Set `RBITNET_QWEN4_CUDA_AUTO=0` to restore the previous defaults. See the [CUDA guide](https://github.com/azerothl/Rbitnet/blob/v0.3.3/docs/WINDOWS_CUDA.md) and [benchmark](https://github.com/azerothl/Rbitnet/tree/v0.3.3/docs/benchmarks/2026-12-18-qwen4-auto).

## [0.3.2] - 2026-12-18

### Changed

- Qwen4 hybrid CUDA inference batches resident prompt processing and reuses expert weights. Compact prompt uploads, vectorized DeltaNet reads and fused routing, hyperconnection and shared expert operations reduce overhead.

### Added

- Optional Qwen4 INT8 Tensor Core projections, pipelined IQ2/IQ3 expert tiles, specialized attention and CUDA Graphs. See the [Windows CUDA profile](docs/WINDOWS_CUDA.md#qwen4-35b-a3b) and [measurements](docs/benchmarks/2026-12-18-qwen4-prepack-vector/README.md).

## [0.3.1] - 2026-12-18

### Added

- Tagged releases automatically build and verify a portable Windows x64 CUDA ZIP alongside the standard archives. The [Windows CUDA guide](docs/WINDOWS_CUDA.md) covers setup and GPU testing.

- Opt-in Llama CUDA MMQ prefill for Q4_K and Q6_K weights. The [benchmark report](docs/benchmarks/2026-12-17-llama-mmq-234/README.md) includes the tested 1B and 8B profiles, latency measurements and numerical checks.

### Changed

- Llama CUDA reuses packed weights in registers and groups Q8 activations by tile. The opt-in path also accelerates tiled attention and resident decode. Default settings are unchanged.
- BitNet I2_S reuses activations across AVX2 row panels. Q8_0 CPU prefill also runs faster.
- The CUDA benchmark checks HTTP and streaming responses for matching text, completion counts and finish reasons before accepting results.

### Fixed

- Qwen3 generation respects end-of-turn tokens.

## [0.3.0] - 2026-12-12

### Added

- Experimental native text inference for Qwen4-35B-A3B (`qwen4exp`) on CPU and hybrid CUDA. Keep all numbered GGUF shards together. The hybrid path can process prompt blocks of up to 128 tokens with `RBITNET_QWEN4_CUDA_CHUNK_TOKENS`. See [model limits](docs/LIMITATIONS.md).
- Opt-in CUDA projection and expert reuse with `RBITNET_CUDA_ORDERED_REUSE=1` and `RBITNET_CUDA_MOE_REUSE=1`. The new `RBITNET_CUDA_ORDERED_TILE=1` profile enables both and adds paired MXFP4 experts, fused GPT-OSS QKV decode and faster routing.
- An optional BitNet I2_S CPU profile selected by `RBITNET_EXECUTION_PROFILE=auto` with the automatic backend. The server exposes the active profile through `rbitnet_execution_profile_info` on `/metrics`.
- Experimental Llama prefill selection with `RBITNET_CUDA_PREFILL=auto`, ordered speculative verification with `RBITNET_CUDA_VERIFY_ORDERED=1` and indexed speculative lookup with `RBITNET_SPECULATIVE_INDEXED=1`. Mixed MLA expert execution can overlap CPU and CUDA work with `RBITNET_MOE_OVERLAP=1`.
- CPU attention diagnostics with `RBITNET_ATTN_EXACT=1`, Qwen3.5 NextN and DFlash research probes, and a separate [Windows CUDA archive](docs/WINDOWS_CUDA.md) with the native library and cuBLAS.

### Changed

- Fixed-bank GPT-OSS prefill now accepts up to 512 tokens per block via `RBITNET_CUDA_GPT_PREFILL_TOKENS`. It retries smaller workspaces on allocation failure. The default remains 16 tokens and segmented execution retains its 32-token limit.
- Standard release archives include the CLI, server, runner, proxy and model catalog. For CUDA, use the Windows CUDA ZIP or build the matching [native library](native/cuda_quant/README.md) separately. See the [GPT-OSS configuration and measurements](docs/benchmarks/2026-12-12-ordered-tiles/README.md).

## [0.2.1]

### Fixed

- Package the catalog and binaries together and test the published installer on Windows, Linux and macOS.
- Preserve user files on uninstall and support `--version` in the packaged server.
- Restore all dense BitNet prefix-cache layouts on a hit.
- Reject simulated multi-token prediction when a native MTP head is unavailable.

### Changed

- Reuse packed BitNet I2_S weight rows across tokens during CPU prefill.
- Keep packed CUDA I2_S and the experimental Qwen3 Q8 cache opt-in.
- Update Rust dependencies to address current security advisories.

## [0.2.0] - 2026-10-08

### Added

- CUDA Llama serving slice: Sarathi fused multi-seq decode and shared prefill (`RBITNET_CONTINUOUS_BATCHING` + `RBITNET_FUSED_MULTI_SEQ`), HTTP coalescing, and opt-in live SSE mux with measured 1/4/8 TTFT/ITL.
- Hierarchical session tiers for Llama/Qwen: RAM and SSD prefix restore, idle reload, and a measured Llama 3.2 1B CUDA TTFT (cold recompute vs RAM vs SSD).
- Opt-in adaptive admission for the CUDA Llama live worker (`RBITNET_CUDA_CONTINUOUS_ADMISSION=adaptive`).
- CUDA block prefill for Llama, Qwen, GPT-OSS, and GLM MLA, plus resident/paged KV decision records.
- HTTP **501** `vision_not_supported` when OpenAI/Anthropic requests include `image_url` / `image` / `input_image` (issue #143 phase 0 â€” no silent text drop).
- Explicit GGUF refuse for `spark2_5` / Spark-X2.5 (issue #142) so those files no longer fall through to the Llama loader.
- CPU MVP loader for Spark-X2.5 (`spark2_5`): fused QKV, ISWA, head-wise sigmoid gate, GELU FFN; 1.7B Q4_K_M `/v1` smoke (issue #142).
- `MmprojInfo` + `RBITNET_MMPROJ` / sibling `mmproj-*.gguf` discovery for inspect-only vision sidecars (issue #143; encoder still TODO).
- Research note [`docs/research/2026-10-06-inference-optima.md`](docs/research/2026-10-06-inference-optima.md) + TinyLlama PLD ablation (issue #144).

- GGML I-quant mmap GEMV + `tensor_to_f32` for **IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / IQ1_S / IQ1_M / IQ4_XS** (issue #138; GSQ-RCO mixed packs). `inspect_gguf` prints type names and decode flags. **Q2_K** mmap GEMV so mixed GSQ-RCO rows that use type 10 actually decode.
- [CHANGELOG.md](CHANGELOG.md) (this file), [docs/ENV_REFERENCE.md](docs/ENV_REFERENCE.md), [docs/profiling/](docs/profiling/README.md), [docs/INFERENCE_STACK_V2.md](docs/INFERENCE_STACK_V2.md).
- `rbitnet serve` / `rbitnet-server`: optional `--api-key` and `--bind` when env vars are unset.
- `RBITNET_MAX_PROMPT_TOKENS` optional HTTP guard; `Engine::count_prompt_tokens` / `ModelExecutor::count_prompt_tokens`.
- Startup validation for zero-valued caps; bundle install validates GGUF/tokenizer files on disk.
- Optional `optional_engine_load_from_env_smoke` (`RBITNET_TEST_GGUF` + tokenizer beside GGUF).
- **#22 Gate E hardware vertical:** ship `native/cuda_quant` (`librbitnet_cuda_quant` / `rbitnet_cuda_quant64.dll`) with host + device-resident Q4_0/Q8_0/Q4_K/Q6_K matvec ABI; `RBITNET_CUDA_QUANT_LIB`; CUDA 13 loader paths; `RBITNET_BACKEND=auto`; ROCm hipBLAS f32 GEMV; Intelâ†’Vulkan alias; smoke scripts `build_cuda_quant.*` / `smoke_cuda_quant_residency.ps1`.
- **#22 Gate E:** `CudaDeviceQuantMatrix` + `device_resident_quant_gemv_calls`; Llama `cuda`/`hybrid` prefers quantized device residency (Q4_0/Q8_0/Q4_K/Q6_K) with CPU golden fallback; CI tests in `cuda_quant_residency`; opt-in `RBITNET_BENCH_CUDA=1` rows + `scripts/smoke_cuda_quant_residency.sh`.

### Changed

- Default `RBITNET_BACKEND` is now **`auto`** (CUDAâ†’ROCmâ†’Metalâ†’Vulkanâ†’CPU) instead of `cpu`. Pin `RBITNET_BACKEND=cpu` for reproducible benches/goldens.
- Documentation: stubs/MVP audit refreshed after #25 close â€” epic #24 remainder is **#22 only**; removed merge-conflict markers from [docs/STUBS_AND_MVP_AUDIT.md](docs/STUBS_AND_MVP_AUDIT.md).
- Documentation: stubs/MVP audit refreshed post #51â€“#71 ([docs/STUBS_AND_MVP_AUDIT.md](docs/STUBS_AND_MVP_AUDIT.md)); #46/#39/#44 closed in the map.
- Documentation: published **real TinyLlama Q4_K_M CPU** throughput/RSS row (issue #23); frozen reference models in MODEL_MATRIX; release bench checklist; stub/MVP audit ([docs/STUBS_AND_MVP_AUDIT.md](docs/STUBS_AND_MVP_AUDIT.md)); LIMITATIONS/STATUS/INFERENCE_STACK_V2 synced for prefix-KV, Sarathi, PLD, tokenizer.model (issue #24); DEPLOYMENT rate-limit sketch, STATUS/USAGE cross-links.
- [docs/GPU_NATIVE_ROADMAP.md](docs/GPU_NATIVE_ROADMAP.md): Gate E quantized residency acceptance + hardware next step.
