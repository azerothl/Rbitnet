#!/usr/bin/env python3
"""Check the GGUF contracts for the Qwen3.5-4B DFlash and separate MTP assets."""

import argparse
import hashlib
import json
from pathlib import Path

from gguf import GGUFReader


def field(archive, key):
    value = archive.get_field(key)
    if value is None:
        raise ValueError(f"missing GGUF metadata {key}")
    return value.contents()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def expect_tensor(shapes, name, expected):
    actual = shapes.get(name)
    require(actual == expected, f"{name}: expected shape {expected}, found {actual}")


def shapes(archive):
    return {tensor.name: tuple(int(dim) for dim in tensor.shape) for tensor in archive.tensors}


def read_tokenizer(archive):
    keys = ("model", "pre", "tokens", "merges", "token_type", "eos_token_id")
    return {key: field(archive, f"tokenizer.ggml.{key}") for key in keys}


def same_tokenizer(expected, archive):
    for key, value in read_tokenizer(archive).items():
        require(value == expected[key], f"tokenizer.ggml.{key} differs from the target")


def check_dflash(draft, width, trunk_blocks, vocab_size):
    require(field(draft, "general.architecture") == "dflash", "expected a DFlash draft")
    require(field(draft, "dflash.embedding_length") == width, "DFlash target width differs")
    layers = field(draft, "dflash.block_count")
    block_size = field(draft, "dflash.block_size")
    inputs = field(draft, "dflash.target_layers")
    require(isinstance(inputs, list) and inputs and len(set(inputs)) == len(inputs)
            and all(1 <= index <= trunk_blocks for index in inputs), "invalid DFlash target layers")
    require(block_size >= 2, "DFlash block must contain an anchor and a proposal")
    causal = field(draft, "dflash.attention.causal")
    if isinstance(causal, bool):
        causal = [causal] * layers
    require(isinstance(causal, list) and len(causal) == layers
            and all(isinstance(value, bool) for value in causal), "invalid DFlash causal mask")
    uses_window = field(draft, "dflash.attention.sliding_window_pattern")
    require(isinstance(uses_window, list) and len(uses_window) == layers
            and all(isinstance(value, bool) for value in uses_window), "invalid DFlash window mask")
    window = field(draft, "dflash.attention.sliding_window")
    require(window > 0, "invalid DFlash sliding window")
    mask = field(draft, "tokenizer.ggml.mask_token_id")
    require(0 <= mask < vocab_size, "DFlash mask ID is outside the vocabulary")
    use_anchor = field(draft, "dflash.sample_from_anchor")
    require(isinstance(use_anchor, bool), "invalid DFlash anchor flag")
    tensors = shapes(draft)
    expect_tensor(tensors, "fc.weight", (width * len(inputs), width))
    expect_tensor(tensors, "enc.output_norm.weight", (width,))
    expect_tensor(tensors, "output_norm.weight", (width,))
    return {
        "draft_layers": layers,
        "block_size": block_size,
        "gguf_target_layer_inputs": inputs,
        "target_block_outputs": [index - 1 for index in inputs],
        "causal_by_layer": causal,
        "windowed_by_layer": uses_window,
        "sliding_window": window,
        "mask_token_id": mask,
        "sample_from_anchor": use_anchor,
        "hidden_projection": tensors["fc.weight"],
    }


def check_mtp(head, width, trunk_blocks, vocab_size):
    require(field(head, "general.architecture") == "qwen35", "expected a dense Qwen3.5 head")
    require(field(head, "qwen35.embedding_length") == width, "MTP target width differs")
    require(field(head, "qwen35.nextn_predict_layers") == 1, "expected one NextN layer")
    require(field(head, "qwen35.block_count") == trunk_blocks + 1,
            "MTP block count must include the target trunk and one NextN layer")
    tensors = shapes(head)
    prefix = f"blk.{trunk_blocks}."
    expect_tensor(tensors, "token_embd.weight", (width, vocab_size))
    expect_tensor(tensors, "output_norm.weight", (width,))
    expect_tensor(tensors, prefix + "nextn.eh_proj.weight", (2 * width, width))
    for name in ("enorm.weight", "hnorm.weight", "shared_head_norm.weight"):
        expect_tensor(tensors, prefix + "nextn." + name, (width,))
    for name in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                 "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"):
        require(prefix + name in tensors, f"missing NextN decoder tensor {prefix}{name}")
    require(all(not name.startswith("blk.") or name.startswith(prefix) for name in tensors),
            "expected a separate NextN head without trunk tensors")
    return {"nextn_block": trunk_blocks, "head_tensors": tensors}


def identity(path, include_hash):
    result = {"file": path.name, "bytes": path.stat().st_size}
    if include_hash:
        with path.open("rb") as file:
            result["sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--dflash", type=Path)
    parser.add_argument("--mtp-head", type=Path)
    parser.add_argument("--hash", action="store_true", help="include SHA-256 of each complete file")
    args = parser.parse_args()
    if args.dflash is None and args.mtp_head is None:
        parser.error("provide --dflash, --mtp-head or both")
    try:
        target = GGUFReader(args.target)
        require(field(target, "general.architecture") == "qwen35", "expected a dense Qwen3.5 target")
        width = field(target, "qwen35.embedding_length")
        trunk_blocks = field(target, "qwen35.block_count")
        tokenizer = read_tokenizer(target)
        vocab_size = len(tokenizer["tokens"])
        expect_tensor(shapes(target), "token_embd.weight", (width, vocab_size))
        report = {
            "target": identity(args.target, args.hash),
            "target_width": width,
            "target_trunk_blocks": trunk_blocks,
            "vocab_size": vocab_size,
            "eos_token_id": tokenizer["eos_token_id"],
        }
        for key, path, check in (("dflash", args.dflash, check_dflash),
                                 ("mtp", args.mtp_head, check_mtp)):
            if path is not None:
                auxiliary = GGUFReader(path)
                contract = check(auxiliary, width, trunk_blocks, vocab_size)
                same_tokenizer(tokenizer, auxiliary)
                report[key] = {**identity(path, args.hash), **contract}
    except (OSError, ValueError, IndexError) as error:
        parser.exit(1, f"Qwen speculative asset check: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
