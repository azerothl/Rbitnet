"""Compare logits captured with identical forced tokens. Output aggregate statistics only."""

import argparse
import json
from pathlib import Path

import numpy as np


def read_trace(metadata_path, logits_path, greedy_key, fed_key):
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    greedy = meta[greedy_key]
    fed = meta[fed_key]
    vocab = meta["vocab"]
    logits = np.fromfile(logits_path, dtype="<f4")
    if len(greedy) != len(fed) or not fed or logits.size != len(fed) * vocab:
        raise ValueError(f"{metadata_path.name}: inconsistent trace dimensions")
    logits = logits.reshape(len(fed), vocab)
    if not np.all(np.isfinite(logits)):
        raise ValueError(f"{metadata_path.name}: non-finite logits")
    for row, token in zip(logits, greedy, strict=True):
        if not 0 <= token < vocab or row[token] != row.max():
            raise ValueError(f"{metadata_path.name}: reported token is not an argmax")
    return meta["prompt_tokens"], greedy, fed, logits


def winner_rank(row, winner):
    return int(np.count_nonzero(row > row[winner])) + 1


def compare_row(expected, actual, expected_winner, actual_winner):
    ref_top = np.argpartition(expected, -5)[-5:]
    top = np.argpartition(actual, -5)[-5:]
    ref_margin = np.sort(expected[ref_top])[-2:]
    margin = np.sort(actual[top])[-2:]
    diff = actual.astype(np.float64) - expected
    return {
        "same_argmax": expected_winner == actual_winner,
        "reference_top1_margin": float(ref_margin[1] - ref_margin[0]),
        "rbitnet_top1_margin": float(margin[1] - margin[0]),
        "reference_winner_rank_in_rbitnet": winner_rank(actual, expected_winner),
        "rbitnet_winner_rank_in_reference": winner_rank(expected, actual_winner),
        "reference_top5_overlap": len(set(ref_top).intersection(top)),
        "reference_top5_max_abs_error": float(np.max(np.abs(diff[ref_top]))),
        "max_abs_error": float(np.max(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(np.square(diff)))),
    }


def compare(reference, rbitnet):
    prompt_count, reference_winners, forced_ids, reference_logits = reference
    actual_count, actual_winners, actual_fed, actual_logits = rbitnet
    if actual_count != prompt_count or actual_fed != forced_ids:
        raise ValueError("the two traces must share the same prompt length and forced IDs")
    if actual_logits.shape != reference_logits.shape:
        raise ValueError("the two traces must share the same logit shape")

    rows = [
        compare_row(expected, actual, expected_id, actual_id)
        for expected, actual, expected_id, actual_id in zip(
            reference_logits, actual_logits, reference_winners, actual_winners, strict=True
        )
    ]
    first = next((index for index, row in enumerate(rows) if not row["same_argmax"]), None)
    interesting = {0} if first is None else {0, max(0, first - 1), first}
    return {
        "prompt_tokens": prompt_count,
        "vocab": reference_logits.shape[1],
        "steps": len(rows),
        "matching_argmax": sum(row["same_argmax"] for row in rows),
        "first_argmax_difference_step": first,
        "max_abs_error": max(row["max_abs_error"] for row in rows),
        "median_step_rmse": float(np.median([row["rmse"] for row in rows])),
        "rows": [{"step": index, **rows[index]} for index in sorted(interesting)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="reference JSON path without extension")
    parser.add_argument("--rbitnet", type=Path, required=True, help="RbitNet JSON path without extension")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    reference = read_trace(args.reference.with_suffix(".json"), args.reference.with_suffix(".bin"),
                           "argmax_ids", "selected_ids")
    rbitnet = read_trace(args.rbitnet.with_suffix(".json"), args.rbitnet.with_suffix(".bin"),
                         "greedy_ids", "fed_ids")
    report = json.dumps(compare(reference, rbitnet), indent=2, allow_nan=False)
    if args.output is None:
        print(report)
    else:
        args.output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
