#!/usr/bin/env python3
"""Reconstruct the Llama 3 BPE tokenizer from one GGUF and compare it to its sidecar."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics
import time

from gguf import GGUFReader
from tokenizers import Tokenizer


LLAMA3_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def reconstruct(path):
    gguf = GGUFReader(path)
    if gguf.fields["tokenizer.ggml.model"].contents() != "gpt2":
        raise ValueError("the prototype supports only the Llama 3 byte-level BPE")
    if gguf.fields["tokenizer.ggml.pre"].contents() != "llama-bpe":
        raise ValueError("the prototype requires the llama-bpe pretokenizer")
    tokens = gguf.fields["tokenizer.ggml.tokens"].contents()
    types = gguf.fields["tokenizer.ggml.token_type"].contents()
    if len(tokens) != len(types) or len(set(tokens)) != len(tokens) or set(types) - {1, 3}:
        raise ValueError("unexpected vocabulary structure or token type")
    bos_id = gguf.fields["tokenizer.ggml.bos_token_id"].contents()
    if tokens[bos_id] != "<|begin_of_text|>" or types[bos_id] != 3:
        raise ValueError("unexpected BOS convention")
    add_bos = gguf.fields.get("tokenizer.ggml.add_bos_token")
    add_eos = gguf.fields.get("tokenizer.ggml.add_eos_token")
    if add_eos is not None and add_eos.contents():
        raise ValueError("automatic EOS is outside the tested Llama 3 policy")
    added = [
        {"id": i, "content": value, "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": True}
        for i, (value, kind) in enumerate(zip(tokens, types)) if kind == 3
    ]
    # Keep the original IDs even where special tokens are interleaved.
    byte_level = {"type": "ByteLevel", "add_prefix_space": False,
                  "trim_offsets": True, "use_regex": False}
    post_processor = None
    if add_bos is None or add_bos.contents():
        bos = tokens[bos_id]
        post_processor = {
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": bos, "type_id": 0}},
                       {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [{"SpecialToken": {"id": bos, "type_id": 0}},
                     {"Sequence": {"id": "A", "type_id": 0}},
                     {"SpecialToken": {"id": bos, "type_id": 1}},
                     {"Sequence": {"id": "B", "type_id": 1}}],
            "special_tokens": {bos: {"id": bos, "ids": [bos_id], "tokens": [bos]}},
        }
    return Tokenizer.from_str(json.dumps({
        "version": "1.0", "normalizer": None, "truncation": None, "padding": None,
        "added_tokens": added, "post_processor": post_processor, "decoder": byte_level,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": LLAMA3_REGEX},
             "behavior": "Isolated", "invert": False}, byte_level,
        ]},
        "model": {
            "type": "BPE", "ignore_merges": True,
            "vocab": {value: i for i, value in enumerate(tokens)},
            "merges": [pair.split(" ", 1) for pair in gguf.fields["tokenizer.ggml.merges"].contents()],
        },
    }))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("gguf", "sidecar", "corpus", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    corpus = json.loads(args.corpus.read_text(encoding="utf-8"))["rows"]
    times = {"sidecar": [], "embedded": []}
    for _ in range(3):
        start = time.perf_counter()
        sidecar = Tokenizer.from_file(str(args.sidecar))
        times["sidecar"].append(1000 * (time.perf_counter() - start))
        start = time.perf_counter()
        embedded = reconstruct(args.gguf)
        times["embedded"].append(1000 * (time.perf_counter() - start))
    rows = []
    for row in corpus:
        expected = sidecar.encode(row["text"], add_special_tokens=row["add_bos"]).ids
        actual = embedded.encode(row["text"], add_special_tokens=row["add_bos"]).ids
        rows.append({"text": row["text"], "add_bos": row["add_bos"],
                     "sidecar": expected, "embedded": actual, "equal": actual == expected})
    hashes = {}
    for key in ("gguf", "sidecar", "corpus"):
        with getattr(args, key).open("rb") as stream:
            hashes[key] = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {
        "hashes": hashes, "libraries": {p: importlib.metadata.version(p) for p in ("gguf", "tokenizers")},
        "start_ms": times, "median_ms": {k: statistics.median(v) for k, v in times.items()},
        "rows": rows,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["median_ms"])
    print(f"{sum(r['equal'] for r in rows)}/{len(rows)} exact ID comparisons")


if __name__ == "__main__":
    main()
