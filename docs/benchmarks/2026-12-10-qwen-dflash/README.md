# Offline DFlash block reference for Qwen3.5-4B

The [block reference](../../../scripts/qwen_dflash_block_oracle.py) computes one draft forward pass on CPU. It reads the pinned target and draft GGUFs and receives target features from the caller. The [asset report](../2026-12-01-backlog-acceptance/qwen-speculative-assets.json) records the model identities.

The input is a float32 NumPy file with shape `[committed tokens, 8, 2560]`. Each row contains the residual from target blocks 1, 5, 9, 13, 17, 21, 25 and 29 in that order, using zero-based block indices. Positions start at zero and end immediately before the bonus anchor. The anchor ID comes from the target.

The draft fuses the eight features through its encoder, projects context K/V in each draft layer and processes the anchor followed by fifteen mask tokens. It uses the per-layer causal and sliding-window flags in the draft GGUF. The target supplies token embeddings and the vocabulary projection. Rows 1 through 15 give greedy proposals, and the optional NumPy logits file follows that order.

```sh
python scripts/qwen_dflash_block_oracle.py \
  --target Qwen3.5-4B-Q4_K_M.gguf \
  --dflash Qwen3.5-4B-DFlash-Q8_0.gguf \
  --features target-taps.npy --anchor-id 42 --logits proposals.npy
```

The script requires NumPy and `gguf`. Analytical smoke tests covered the causal and bidirectional attention masks, grouped heads, temporal RoPE and RMS normalization. An end-to-end CLI smoke test with small synthetic GGUFs also checked the exact proposal IDs, tied-head logits and tap order. The full-size checkpoint forward was verified with native target activations as described below. A GPU comparison must use identical real target taps and the actual anchor on both paths.

## Resident CUDA integration

The existing target verifier can check an anchor plus up to eight proposals. Run the draft's full 16-position block and initially pass only its first eight proposals to the verifier. The last draft layer sees the whole block, so reducing the mask inputs would change the earlier proposals.

Capture taps after each selected block in the single-token and block execution paths. Verification uses the block path as well. A temporary float32 buffer costs 80 KiB per position before feature fusion. Reuse it across chunks, run the draft's context projection on its own stream or the target stream with explicit ordering, and retain the compact K/V for committed positions. The normal target recurrence snapshot and replay remains the authority for positions retained after rejection. A correction token whose state has not been computed yet becomes the next anchor. Reset the draft state on cancellation, request restart and verification failure.

The next integration gate is a real target-tap capture and matching proposal logits for one block, followed by target greedy parity across complete acceptance and partial rejection. Measure HTTP and SSE only after those checks pass. The offline forward is a reference for these checks and has no serving path.

[DFlash checkpoint](https://huggingface.co/magnitudedev/Qwen3.5-4B-DFlash-GGUF/tree/0094e74a88676605d53b79c7c3d26096335c9746) · [DFlash research implementation](https://github.com/z-lab/dflash/blob/07ebd93db9f472af339b644bb70221ad8428328a/dflash/model.py)

## Capture from the native target

The ignored Rust test captures the eight residual rows on the real CPU path for one synthetic prompt. It also records the first target-selected ID and up to eight subsequent greedy IDs for comparison. The binary file contains little-endian float32 values in `[positions, 8, 2560]` order. Convert it to NumPy with `numpy.fromfile(path, dtype="<f4").reshape(feature_shape)`, then pass the saved array and the reported anchor to the block reference.

~~~powershell
$env:RBITNET_TEST_QWEN_TARGET = 'path/to/Qwen3.5-4B-Q4_K_M.gguf'
$env:RBITNET_TEST_QWEN_TOKENIZER = 'path/to/tokenizer.json'
$env:RBITNET_TEST_DFLASH_DIR = 'target/dflash-taps'
$env:RBITNET_MAX_SEQ = '256'
cargo test --release --locked -p bitnet-core --lib qwen35::runtime::dflash_probe::capture_dflash_target_features -- --ignored --nocapture
~~~

## Pinned GGUF results on Linux

The [validation job](https://github.com/azerothl/Rbitnet/actions/runs/48645412161/job/149506029961) verified the SHA-256 of both GGUFs and the public tokenizer. The CPU target captured eight features per position for a 18-token prompt. The oracle ran the complete 16-position block and produced 15 finite-logit proposals. The first 3 matched the target's next IDs before the first difference, comparing up to 8 proposals. This uses one prompt and gives no estimate of production acceptance or throughput.
