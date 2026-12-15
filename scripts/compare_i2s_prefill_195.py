#!/usr/bin/env python3
"""Compare issue #195 JSON captures: A B, or A B B A in acquisition order.

Example (repository root):
  python scripts/compare_i2s_prefill_195.py baseline.json candidate.json

Use the same model, tokenizer, hardware, flags and idle machine for each
capture; the HTTP runner cannot attest those external conditions. Keep the
same --label for repeated blocks of one build. The reported targets cover
only the 61/381-token timing test, not #196, #188 or a merge decision.
Timing targets: at least 2x long prefill; at most 5% more short decode
latency. Old captures lack decode counters, so timing_targets_met is null
and HTTP residuals are shown separately. Exit 2 means invalid evidence;
for valid comparisons read timing_targets_met, not the process exit code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median


# SHA-256 of each decoded UTF-8 prompt, independent of JSON formatting.
FIXTURES = {
    "short": (61, "cf0186b4f28727b0dc2fedbe192f4b5aba7872fc4b3879cae66a606d8f0c3caf"),
    "long": (381, "f7842a1ba639b9dc87e1c9d0b19a319dcde5726c63df00b84ed8be74892f4e4f"),
}


def positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def validate(block, expected_protocol):
    label = block["label"]
    if not isinstance(label, str) or not label.strip():
        raise ValueError("each build needs a label")
    protocol = block.get("protocol")
    if protocol != expected_protocol:
        raise ValueError("cannot mix protocols or old and new captures")
    groups = {name: [] for name in FIXTURES}
    for row in block["rows"]:
        fixture = row["fixture"]
        expected_tokens, expected_hash = FIXTURES[fixture]
        if row["label"] != label or type(row["run"]) is not int:
            raise ValueError(f"{label}: invalid run identity")
        if (type(row["prompt_tokens"]) is not int or row["prompt_tokens"] != expected_tokens
                or type(row["completion_tokens"]) is not int or row["completion_tokens"] != 32):
            raise ValueError(
                f"{label} {fixture}: expected {expected_tokens} input and 32 output tokens"
            )
        text = row["text"]
        if (not isinstance(text, str) or not text.strip()
                or hashlib.sha256(text.encode()).hexdigest() != row["text_sha256"]):
            raise ValueError(f"{label} {fixture}: empty output or invalid text hash")
        prefill = positive(row["prefill_ms"], "prefill_ms")
        wall = positive(row["wall_ms"], "wall_ms")
        if protocol is not None:
            if row["prompt_sha256"] != expected_hash:
                raise ValueError(f"{label} {fixture}: not the canonical prompt")
            decode = positive(row["decode_ms"], "decode_ms")
            if prefill + decode > wall + 1:
                raise ValueError(f"{label} {fixture}: server phases exceed wall time")
        elif "decode_ms" in row or "prompt_sha256" in row:
            raise ValueError("counter captures need protocol metadata")
        else:
            positive(wall - prefill, "HTTP residual")
        groups[fixture].append(row)

    count = len(groups["short"])
    if protocol is not None:
        if (not isinstance(protocol["model"], str) or not protocol["model"].strip()
                or type(protocol["temperature"]) not in (int, float) or protocol["temperature"] != 0
                or type(protocol["warmup"]) is not int or protocol["warmup"] != 1
                or type(protocol["max_tokens"]) is not int or protocol["max_tokens"] != 32
                or type(protocol["runs"]) is not int or protocol["runs"] != count):
            raise ValueError(f"{label}: need greedy sampling, one warmup, 32 tokens and all runs")
    for fixture, rows in groups.items():
        if sorted(row["run"] for row in rows) != list(range(1, count + 1)):
            raise ValueError(f"{label} {fixture}: missing or duplicate runs")
    return groups


def compare(blocks):
    labels = [block["label"] for block in blocks]
    if (len(labels) not in (2, 4) or labels[0] == labels[1]
            or (len(labels) == 4 and labels != labels[::-1])):
        raise ValueError("expected two distinct builds in A B or A B B A order")
    protocol = blocks[0].get("protocol")
    if protocol is None and len(blocks) == 4:
        raise ValueError("A B B A requires distinct capture IDs from a counter-based run")
    if protocol is not None:
        ids = [block["capture_id"] for block in blocks]
        if not all(isinstance(s, str) and s.strip() for s in ids) or len(set(ids)) != len(ids):
            raise ValueError("expected distinct captures, not copies of one run")
    groups = [validate(block, protocol) for block in blocks]
    counts = [len(group["short"]) for group in groups]
    if len(set(counts)) != 1 or sum(counts) // 2 < 3:
        raise ValueError("expected balanced blocks and at least three samples per build and prompt")

    report = {"order": labels, "input_hashes_verified": protocol is not None, "fixtures": {}}
    for fixture in FIXTURES:
        times = []
        hashes = set()
        for label in labels[:2]:
            rows = [r for key, group in zip(labels, groups) if key == label for r in group[fixture]]
            hashes.update(r["text_sha256"] for r in rows)
            stats = {"label": label, "n": len(rows),
                     "prefill_ms": median(r["prefill_ms"] for r in rows)}
            if protocol is None:
                stats["http_minus_prefill_ms"] = round(
                    median(r["wall_ms"] - r["prefill_ms"] for r in rows), 3
                )
            else:
                stats["decode_ms"] = median(r["decode_ms"] for r in rows)
            times.append(stats)
        if len(hashes) != 1:
            raise ValueError(f"{fixture}: greedy text diverged within or between builds")
        report["fixtures"][fixture] = {
            "medians": times,
            "text_sha256": hashes.pop(),
            "prefill_speedup": times[0]["prefill_ms"] / times[1]["prefill_ms"],
        }

    report["timing_targets_met"] = None
    if protocol is not None:
        short = report["fixtures"]["short"]
        a, b = short["medians"]
        short["decode_latency_change_percent"] = 100 * (b["decode_ms"] / a["decode_ms"] - 1)
        report["timing_targets_met"] = (
            report["fixtures"]["long"]["prefill_speedup"] >= 2
            and 100 * b["decode_ms"] <= 105 * a["decode_ms"]
        )
    return report


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("captures", type=Path, nargs="+")
    args = parser.parse_args()
    if len(args.captures) not in (2, 4):
        parser.error("provide two A B captures or four A B B A captures")
    try:
        blocks = [json.loads(p.read_text(encoding="utf-8-sig")) for p in args.captures]
        print(json.dumps(compare(blocks), indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        parser.error(f"invalid comparison: {error}")


if __name__ == "__main__":
    main()
