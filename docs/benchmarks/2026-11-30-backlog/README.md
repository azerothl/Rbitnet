# Rbitnet backlog experiments, 30 November–1 December 2026

The Windows runs used a Ryzen 7 9800X3D, 16 Rayon workers, an RTX 4080 SUPER
16 GiB with driver 610.88 and a CUDA 13.3 library compiled from the working
tree on top of `6a7139f`. The GPU was already occupied (about 1.9 GiB and
17% utilization before the experiments). Treat the figures as same-session
comparisons. Each raw record carries the binary, GGUF, tokenizer and prompt
hashes. The harness is [bench_bitnet_ablation.py](../../../scripts/bench_bitnet_ablation.py).
[Raw measurements](raw/) omit local absolute paths.

## BitNet I2_S

Model SHA-256 `4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162`.
Same calibrated 61- and 381-token prompts from the [November prefill report](https://github.com/azerothl/Rbitnet/blob/fb4a31c7c9407ec857dcc24f9646c64d8fdcf099/docs/benchmarks/2026-11-09-i2s-prefill-batch-195/README.md).
One short warmup per process, one client, three measured repetitions per
prompt, greedy sampling, 32 output tokens, and a 6144 MiB CUDA offload budget.
The historical #197/#198 prompts had 70 and 390 tokens.

| Variant | 61-token prefill | 381-token prefill | 61-token decode | 381-token GEMV calls | Long greedy text vs CPU |
|---|---:|---:|---:|---:|---|
| CPU AVX2 | 1091 ms | 7598 ms | 14.98 tok/s | 0 | reference |
| CPU AVX-512 | 1129 ms | 7633 ms | 14.84 tok/s | 0 | same |
| Dense CUDA | 2171 ms | 15 089 ms | 13.99 tok/s | 66 332 | different |
| Dense CUDA batched | 976 ms | 6115 ms | 11.87 tok/s | 4991 | different |
| Packed CUDA I2_S | 1467 ms | 14 899 ms | 14.22 tok/s | 86 520 | same |
| Packed CUDA I2_S batched (second build) | 785 ms | 8026 ms | 12.32 tok/s | 6510 | same |

- [#188](https://github.com/azerothl/Rbitnet/issues/188) — The official GGUF
  serves requests. The [existing eight-turn report](https://github.com/azerothl/Rbitnet/blob/fb4a31c7c9407ec857dcc24f9646c64d8fdcf099/docs/benchmarks/2026-11-09-bitnet-long-conv-188/README.md)
  records 15.56 tok/s at the slowest turn with #211, below the 20 tok/s floor.
  The agent loop passed in that report. The new run with the repaired prefix
  cache reached 8.74 tok/s at the slowest turn and 13.42 tok/s at turn eight
  (1786 prompt tokens). The agent loop ended at 14.94 tok/s, with 2042 ms
  prefill. Both throughput gates failed on this host session. The new short
  prompt is from #195 and does not replace the #188 text fixture.
- [#195](https://github.com/azerothl/Rbitnet/issues/195) — [PR #211](https://github.com/azerothl/Rbitnet/pull/211)
  documents a 1.33× same-session prefill speedup on 381 tokens and exact greedy
  parity. Its 2× criterion remains unmet.
- [#196](https://github.com/azerothl/Rbitnet/issues/196) — The AVX-512
  experiment preserved both texts in the new run. The short decode median
  remained below the 30 tok/s target. This does not justify a default change.
- [#197](https://github.com/azerothl/Rbitnet/issues/197) — The opt-in kernel
  uses packed I2_S on CUDA and the CPU i8 activation quantizer. The counter
  recorded 19 320 I2_S calls for the short request and the outputs matched the
  CPU. A separate CUDA probe matched its independent scalar reference for
  widths 128, 256, 2560 and 6912 over three scale cases. GPU decode remains
  below 30 tok/s. With the earlier CUDA DLL, the short request fell back to
  CPU, preserved the same 32 tokens, and recorded zero native I2_S calls.
- [#198](https://github.com/azerothl/Rbitnet/issues/198) — The dense CUDA
  experiment reduced the long prefill by 2.47× and all GEMV calls by 13.29×.
  Both dense variants generated the same long answer, which differed from
  CPU I2_S. The individual decode method was unchanged, but decode timings
  regressed in this run. Individual copies were grouped, but activation bytes
  transferred for the long request rose from 844/864 MB to 1625/1662 MB
  (upload/download). The compact I2_S batch variant preserved CPU text on
  both prompts and used 630 batch projections on the long prompt. Compared
  with the earlier packed single-token projection run, long prefill improved
  by 1.86× and GEMV calls fell by 13.29×. The long decode median increased
  from 3050 ms to 4716 ms across the two binaries. This keeps #198 open.

## Other tickets

- [#190](https://github.com/azerothl/Rbitnet/issues/190) — On Windows, the newly
  built CLI and server both reported 0.2.0 from a temporary directory outside
  the checkout. With proxy endpoints unreachable, the offline quickstart
  resolved `bitnet:2b` to `microsoft/bitnet-b1.58-2B-4T-gguf` and
  `ggml-model-i2_s.gguf`. Release CI now checks the archive after extraction
  on each platform. The uninstall scripts now remove only installed Rbitnet
  files and an empty directory. A Windows test with a custom directory
  confirmed an unrelated file survives. The published installer, PATH
  registration and uninstall still need an end-to-end pass on all three
  platforms.
- [#199](https://github.com/azerothl/Rbitnet/issues/199) — A DFlash candidate is
  Qwen3.5-4B plus [z-lab's published draft](https://huggingface.co/z-lab/Qwen3.5-4B-DFlash/blob/main/config.json).
  Its published configuration calls for eight target layers, block size 16,
  and vocabulary dimension 248320. A Rbitnet test requires the corresponding
  GGUF, matching draft weights and a device interface for the hidden states.
  The current autoregressive GGUF draft cannot exercise that configuration.
- [#200](https://github.com/azerothl/Rbitnet/issues/200) — The scheduler no
  longer restarts generation to emulate MTP. With `RBITNET_MTP_K=4`, the
  server reported the missing native head through HTTP 503 at `/ready`.
  [The Qwen3.5-4B GGUF release](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF)
  lists separate MTP assets alongside the target. Native NextN loading,
  draft execution, verification, rollback and performance remain open.
- [#202](https://github.com/azerothl/Rbitnet/issues/202) — On Llama 3.2 1B
  Q4_K_M, CPU AVX2 with Q8_K activations changed 32-token decode from 2297 to
  2151 ms on the 405-token prompt (+6.8% tok/s). Prefill rose from 7581 to
  7898 ms (+4.2%), and both prompts retained identical greedy text and
  token counts. The three-run ranges overlap. The prototype remains opt-in
  pending an interleaved comparison and activation quantization cost breakdown.
- [#203](https://github.com/azerothl/Rbitnet/issues/203) — On that same model,
  the median time before the first Q4_K worker band started plus the time
  after the last finished was 349 ms for the 86-token prompt and 448 ms for
  the 405-token prompt (23% and 20% of decode time, respectively). This
  includes launch and return overhead and cannot identify the share due to
  thread wakeup or time stolen by the OS. In a separate run, the existing
  direct-output-bands path preserved both greedy texts, but the long decode
  went from 2297 to 2509 ms versus the earlier baseline. These measurements
  do not justify promoting that path or changing the wait policy.
- [#204](https://github.com/azerothl/Rbitnet/issues/204) — The earlier
  [#86 decision](../../MOE_HYBRID_DECISION.md) measured whole-FFN placement
  and async copies. For the new split, the routed IDs and coefficients must
  remain fixed, ready GPU groups must be pinned for the duration, and all
  partial results must be reduced in their original router order. None of the
  accessible local GGUFs was the referenced GPT-OSS or GLM MoE model. Actual
  overlap and a 10% end-to-end gain remain unmeasured.
- [#205](https://github.com/azerothl/Rbitnet/issues/205) — The CPU prototype
  uses the existing Q8 row codec in 32-token pages for dense Qwen3. The CUDA
  prefill ABI needs contiguous mutable F32 cache pointers. The experimental
  mode refuses that configuration. Qwen3.5 recurrent layers and MLA are
  outside this experiment. With Qwen3-0.6B Q4_K_M at a 2048-token capacity,
  the 437-token request lowered process RSS from 1186 to 648 MiB. The
  median prefill rose from 4832 to 12 960 ms, and decode rose from 2278 to
  2737 ms. The two prompts both changed greedy output. This prototype fails
  the latency gate and stays out of the default configuration.
- [#206](https://github.com/azerothl/Rbitnet/issues/206) — Isolated synchronous
  CUDA copies into pageable host memory (30 warmups, 300 measurements each)
  took 18.75 µs for 4 bytes, 82.20 µs for 151936 F32 logits, and 130.40 µs for
  248320 logits. These numbers include the call and copy, before sampler or
  queue effects. They are insufficient to establish the required 5% end-to-end
  win with equivalent sampling.
- [#207](https://github.com/azerothl/Rbitnet/issues/207) — On Llama 3.2 1B
  Q4_K_M, `llama-tokenize` b11429 using GGUF metadata and the canonical JSON
  tokenizer returned the same IDs in 24 checks across two BOS policies.
  The corpus covers Unicode, spacing, punctuation and embedded special
  tokens. A [standalone reconstruction](../../../scripts/bench_llama3_embedded_tokenizer.py)
  from the `llama-bpe` metadata also matched 24/24. Across three Python runs,
  median construction took 15.6 s via GGUFReader and 0.71 s via the sidecar.
  The former includes reading GGUF metadata again. These timings do not
  predict the cost inside Rbitnet, which has already parsed the GGUF. The
  sidecar remains the serving path until startup and provenance are validated.
- [#208](https://github.com/azerothl/Rbitnet/issues/208) — Before the fix,
  repeated BitNet prefix hits took 54–64 ms instead of 7.5–8.4 s, but
  returned zero generated tokens. Dense snapshots had restored only
  token-major KV. The CPU attention path reads additional head-major F32/F16
  representations. The fix restores all layouts and stores compact snapshots.
  After the fix, warm hits took a median of 248 ms versus 7793 ms with the
  cache disabled, a 96.8% reduction. Both 386/387-token prompts produced the
  same four tokens by HTTP and SSE, including a request after disconnecting
  an SSE client. With radix max 8 and execution max 4, hot RSS stabilized
  near 3394 MiB (3049 MiB uncached). This small workload did not fill every
  cache entry or exercise unrelated scopes.

## Validation

- Release Rust server and the native CUDA library built on Windows.
- All 9 scheduler tests passed. The core library suite reported 253 passes,
  3 failures at creation of temporary Windows directory junctions, and 1
  ignored test. The tests for Q4_K × Q8_K, paged Q8 causal attention and
  compact dense prefix restoration all passed.
- The CUDA I2_S batch returned bytes identical to independent CUDA GEMVs at
  token widths 2, 5, 17 and 128, including partial tiles.
