#!/usr/bin/env python3
"""Compute the greedy proposals of one Qwen3.5-4B DFlash block on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from check_qwen_spec_assets import (
    check_dflash,
    expect_tensor,
    field,
    read_tokenizer,
    require,
    same_tokenizer,
    shapes,
)


def decode_tensor(tensor, rows=slice(None)):
    return dequantize(tensor.data[rows], tensor.tensor_type).astype(np.float32, copy=False)


def rms_norm(values, weight, epsilon):
    mean_square = np.mean(np.square(values), axis=-1, keepdims=True)
    return values * (weight / np.sqrt(mean_square + epsilon))


def rotary(values, positions, base):
    half = values.shape[-1] // 2
    frequencies = np.power(np.float32(base), -np.arange(half, dtype=np.float32) / half)
    angles = positions.astype(np.float32)[:, None, None] * frequencies
    first, second = np.split(values, 2, axis=-1)
    cos = np.cos(angles)
    sin = np.sin(angles)
    return np.concatenate((first * cos - second * sin, second * cos + first * sin), axis=-1)


def attention_mask(query_positions, key_positions, causal, window):
    distance = query_positions[:, None] - key_positions[None, :]
    visible = np.ones(distance.shape, dtype=np.bool_)
    if causal:
        visible &= distance >= 0
    if window is not None:
        visible &= np.abs(distance) < window
    return visible


def grouped_attention(query, key, value, visible):
    groups = query.shape[1] // key.shape[1]
    key = np.repeat(key, groups, axis=1)
    value = np.repeat(value, groups, axis=1)
    scores = np.einsum("qhd,khd->hqk", query, key) / np.float32(np.sqrt(query.shape[-1]))
    scores = np.where(visible, scores, -np.inf)
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    combined = np.einsum("hqk,khd->qhd", weights, value)
    return combined.reshape(query.shape[0], -1)


def checked_draft_tensors(archive, contract, width, n_head, n_kv, head_dim, ff_width):
    expected = {
        "fc.weight": tuple(contract["hidden_projection"]),
        "enc.output_norm.weight": (width,),
        "output_norm.weight": (width,),
    }
    for n in range(contract["draft_layers"]):
        prefix = f"blk.{n}."
        expected.update({
            prefix + "attn_norm.weight": (width,),
            prefix + "attn_q.weight": (width, n_head * head_dim),
            prefix + "attn_k.weight": (width, n_kv * head_dim),
            prefix + "attn_v.weight": (width, n_kv * head_dim),
            prefix + "attn_q_norm.weight": (head_dim,),
            prefix + "attn_k_norm.weight": (head_dim,),
            prefix + "attn_output.weight": (n_head * head_dim, width),
            prefix + "ffn_norm.weight": (width,),
            prefix + "ffn_gate.weight": (width, ff_width),
            prefix + "ffn_up.weight": (width, ff_width),
            prefix + "ffn_down.weight": (ff_width, width),
        })
    actual = shapes(archive)
    for name in expected:
        expect_tensor(actual, name, expected[name])
    unexpected = actual.keys() - expected.keys()
    require(not unexpected, f"unsupported DFlash tensors: {', '.join(sorted(unexpected))}")
    return {tensor.name: tensor for tensor in archive.tensors}


def layer_forward(hidden, context, tensors, layer, n_head, n_kv, head_dim, epsilon, base,
                  query_positions, key_positions, visible):
    def weight(name):
        return decode_tensor(tensors[f"blk.{layer}.{name}.weight"])

    noise = rms_norm(hidden, weight("attn_norm"), epsilon)
    kv_input = np.concatenate((context, noise))
    query = (noise @ weight("attn_q").T).reshape(-1, n_head, head_dim)
    key = (kv_input @ weight("attn_k").T).reshape(-1, n_kv, head_dim)
    value = (kv_input @ weight("attn_v").T).reshape(-1, n_kv, head_dim)
    query = rotary(rms_norm(query, weight("attn_q_norm"), epsilon), query_positions, base)
    key = rotary(rms_norm(key, weight("attn_k_norm"), epsilon), key_positions, base)
    hidden = hidden + grouped_attention(query, key, value, visible) @ weight("attn_output").T
    normalized = rms_norm(hidden, weight("ffn_norm"), epsilon)
    gate = normalized @ weight("ffn_gate").T
    with np.errstate(over="ignore"):
        activated = gate / (1.0 + np.exp(-gate))
    intermediate = activated * (normalized @ weight("ffn_up").T)
    return hidden + intermediate @ weight("ffn_down").T


def output_logits(hidden, head, vocab_size, batch_rows=1024):
    logits = np.empty((hidden.shape[0], vocab_size), dtype=np.float32)
    # Keep packed GGUF weights mapped. Dequantizing the full tied vocabulary
    # projection at once would allocate more than two GiB.
    for start in range(0, vocab_size, batch_rows):
        stop = min(start + batch_rows, vocab_size)
        weight = decode_tensor(head, slice(start, stop))
        logits[:, start:stop] = hidden @ weight.T
    return logits


def propose(target, draft, features, anchor_id):
    require(field(target, "general.architecture") == "qwen35", "expected a dense Qwen3.5 target")
    width = field(target, "qwen35.embedding_length")
    trunk_blocks = field(target, "qwen35.block_count")
    tokenizer = read_tokenizer(target)
    vocab_size = len(tokenizer["tokens"])
    same_tokenizer(tokenizer, draft)
    contract = check_dflash(draft, width, trunk_blocks, vocab_size)
    require(not contract["sample_from_anchor"], "expected a DFlash block with a bonus anchor")
    require(0 <= anchor_id < vocab_size, "anchor token ID is outside the vocabulary")

    n_head = field(draft, "dflash.attention.head_count")
    n_kv = field(draft, "dflash.attention.head_count_kv")
    head_dim = field(draft, "dflash.attention.key_length")
    ff_width = field(draft, "dflash.feed_forward_length")
    epsilon = field(draft, "dflash.attention.layer_norm_rms_epsilon")
    base = field(draft, "dflash.rope.freq_base")
    require(n_head >= n_kv > 0 and n_head % n_kv == 0, "invalid draft grouped attention")
    require(head_dim > 0 and head_dim % 2 == 0 and ff_width > 0, "invalid draft dimensions")
    require(field(draft, "dflash.attention.value_length") == head_dim, "draft K/V widths differ")
    require(field(draft, "dflash.rope.dimension_sections") == [head_dim // 2, 0, 0, 0],
            "expected fully rotated temporal RoPE")
    require(np.isfinite(epsilon) and epsilon > 0 and np.isfinite(base) and base > 0,
            "invalid draft RMS epsilon or RoPE base")
    tensors = checked_draft_tensors(draft, contract, width, n_head, n_kv, head_dim, ff_width)

    block_size = contract["block_size"]
    target_layers = contract["target_block_outputs"]
    require(isinstance(features, np.ndarray) and features.ndim == 3
            and features.shape[1:] == (len(target_layers), width) and features.shape[0] > 0,
            f"expected features shaped [committed_tokens, {len(target_layers)}, {width}]")
    committed = features.shape[0]
    require(committed + block_size <= field(draft, "dflash.context_length"),
            "draft context capacity exceeded")
    require(features.dtype == np.float32 and np.isfinite(features).all(),
            "target features must be finite float32")
    fused = features.reshape(committed, -1) @ decode_tensor(tensors["fc.weight"]).T
    context = rms_norm(fused, decode_tensor(tensors["enc.output_norm.weight"]), epsilon)

    target_tensors = {tensor.name: tensor for tensor in target.tensors}
    expect_tensor(shapes(target), "token_embd.weight", (width, vocab_size))
    embedding = target_tensors["token_embd.weight"]
    head = target_tensors.get("output.weight", embedding)
    require(tuple(head.shape) == (width, vocab_size), "incompatible target output head")
    anchor = decode_tensor(embedding, slice(anchor_id, anchor_id + 1))
    mask_id = contract["mask_token_id"]
    mask = decode_tensor(embedding, slice(mask_id, mask_id + 1))
    hidden = np.concatenate((anchor, np.repeat(mask, block_size - 1, axis=0)))

    key_positions = np.arange(committed + block_size)
    query_positions = key_positions[committed:]
    for layer, (causal, windowed) in enumerate(zip(contract["causal_by_layer"],
                                                 contract["windowed_by_layer"])):
        window = contract["sliding_window"] if windowed else None
        visible = attention_mask(query_positions, key_positions, causal, window)
        hidden = layer_forward(hidden, context, tensors, layer, n_head, n_kv, head_dim, epsilon,
                               base, query_positions, key_positions, visible)

    proposals = rms_norm(hidden[1:], decode_tensor(tensors["output_norm.weight"]), epsilon)
    logits = output_logits(proposals, head, vocab_size)
    require(np.isfinite(logits).all(), "DFlash produced non-finite logits")
    return {
        "committed_tokens": committed,
        "target_block_outputs": target_layers,
        "block_size": block_size,
        "proposed_ids": logits.argmax(axis=-1).tolist(),
    }, logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True, help="target GGUF with shared weights")
    parser.add_argument("--dflash", type=Path, required=True, help="plain DFlash draft GGUF")
    parser.add_argument("--features", type=Path, required=True,
                        help="float32 .npy target taps [committed tokens, taps, width]")
    parser.add_argument("--anchor-id", type=int, required=True, help="next target token ID")
    parser.add_argument("--logits", type=Path, help="optional .npy output for the proposal logits")
    args = parser.parse_args()
    try:
        features = np.load(args.features, mmap_mode="r", allow_pickle=False)
        report, logits = propose(GGUFReader(args.target), GGUFReader(args.dflash),
                                  features, args.anchor_id)
        if args.logits:
            np.save(args.logits, logits, allow_pickle=False)
    except (OSError, ValueError, IndexError, NotImplementedError) as error:
        parser.exit(1, f"DFlash block oracle: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
