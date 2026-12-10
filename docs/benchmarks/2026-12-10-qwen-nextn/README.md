# Native Qwen3.5 NextN CPU probe

The ignored Rust test loads the separate Qwen3.5-4B NextN GGUF and runs its native attention and feed-forward block. The test compares the exact greedy IDs from the target with and without NextN proposals. The [asset report](../2026-12-01-backlog-acceptance/qwen-speculative-assets.json) pins the two GGUF files and their tokenizer metadata.

The head receives the embedding of the current token and the trunk activation from the preceding position, before the final normalization. A single draft round produces up to four proposals. Proposals advance the NextN KV cache and normalized hidden output. The verifier advances the target only with target-selected tokens, then overwrites the head's committed KV prefix using the corresponding target activations. It rejects the rest of a draft when a token differs.

This probe uses target token-by-token verification on CPU. It prints proposal and acceptance counts, rejected rounds, finish reasons and wall times for two short prompts. It exercises no HTTP route. The measurements can assess candidate quality and correction. A speed claim requires a separate block verifier on the serving path.

Run from the repository root with the pinned GGUFs and the matching Qwen3.5 tokenizer. For PowerShell:

~~~powershell
$env:RBITNET_TEST_QWEN_TARGET = 'path/to/Qwen3.5-4B-Q4_K_M.gguf'
$env:RBITNET_TEST_QWEN_NEXTN = 'path/to/mtp-Qwen3.5-4B-Q4_0.gguf'
$env:RBITNET_TEST_QWEN_TOKENIZER = 'path/to/tokenizer.json'
$env:RBITNET_MAX_SEQ = '256'
cargo test --release --locked -p bitnet-core --lib qwen35::runtime::mtp_probe::real_nextn_proposals_preserve_cpu_greedy_ids -- --ignored --nocapture
~~~

The next serving gate is to capture the same hidden rows from resident CUDA, run the head there, and pass the candidates to the existing native Qwen verifier. Greedy IDs, rejection with state restoration, EOS and cancellation must pass before benchmarking HTTP and SSE against the target-only route.

[Reference NextN graph](https://github.com/ggml-org/llama.cpp/blob/103b19e9ffff215509c9066a128dfea86cf68069/src/models/qwen35.cpp#L512-L671)

## Pinned GGUF results on Linux

The [validation job](https://github.com/azerothl/Rbitnet/actions/runs/48644908086/job/149504222827) verified the SHA-256 of both GGUFs and the public tokenizer before the test. The complete sequence of 24 greedy IDs and the finish reason matched the control for each prompt.

| Prompt | Input tokens | Proposals accepted | Rejected rounds | Total target only | Total with NextN |
|---|---:|---:|---:|---:|---:|
| sequence | 24 | 18 / 20 | 1 | 17.49 s | 19.13 s |
| tool inventory | 13 | 14 / 22 | 3 | 14.13 s | 15.10 s |

The serial verifier accepted 32 of 42 proposals and used the target's correction on four rejected rounds. Each mode ran once per prompt in the same process, target only first. The times describe the CPU probe on the hosted runner. They give no throughput qualification for resident CUDA.
