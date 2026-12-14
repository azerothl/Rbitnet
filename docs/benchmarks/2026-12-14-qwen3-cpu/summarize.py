# Recompute paired CPU request metrics from measurements.csv (standard library).

import csv
import statistics
import sys
from pathlib import Path


def summarize(rows, label, reference_tokens):
    def total(key):
        return sum(float(row[key]) for row in rows)

    prefill = total("prefill_ms")
    decode = total("decode_ms")
    wall = total("http_ms")
    print(
        f"  {label} n={len(rows)}: {total('input_tokens'):.0f} in, "
        f"{total('output_tokens'):.0f} out, {total('decode_steps'):.0f} steps; "
        f"prefill={1000 * total('input_tokens') / prefill:.2f} tok/s; "
        f"generated={1000 * total('output_tokens') / decode:.2f} tok/s; "
        f"compute={1000 * total('decode_steps') / decode:.2f} steps/s; "
        f"HTTP mean={wall / len(rows):.2f} ms; "
        f"median={statistics.median(float(row['http_ms']) for row in rows):.2f} ms; "
        f"matched-prefix budget={1000 * reference_tokens / wall:.2f} tok/s; "
        f"exact text={sum(r['text_sha256'] == r['target_sha256'] for r in rows)}/{len(rows)}"
    )
    return wall


def main(csv_path):
    with csv_path.open(encoding="utf-8", newline="") as stream:
        samples = list(csv.DictReader(stream))
    for label, prompts in [("short", ["0", "1", "2", "3"]), ("code", ["4"])]:
        print(label)
        rows = [r for r in samples if r["prompt"] in prompts]
        pairs = {}
        for r in rows:
            key = r["round"], r["prompt"]
            pair = pairs.setdefault(key, {})
            assert r["build"] not in pair
            pair[r["build"]] = r
            assert int(r["matvec_calls"]) == 1 + 197 * int(r["decode_steps"])
        assert len(rows) == 2 * len(pairs) == 8 * len(prompts)
        before, after = [], []
        for pair in pairs.values():
            a, b = pair["main"], pair["candidate"]
            assert a["input_tokens"] == b["input_tokens"]
            assert a["prompt_sha256"] == b["prompt_sha256"]
            assert a["target_sha256"] == b["target_sha256"] == b["text_sha256"]
            assert b["output_tokens"] == b["target_tokens"]
            assert int(b["decode_steps"]) == int(b["output_tokens"]) - (b["finish"] == "length")
            before.append(a)
            after.append(b)
        target = sum(int(r["target_tokens"]) for r in after)
        a_ms = summarize(before, "main", target)
        b_ms = summarize(after, "candidate", target)
        wins = sum(float(b["http_ms"]) < float(a["http_ms"]) for a, b in zip(before, after))
        print(f"  HTTP time change: {(b_ms / a_ms - 1) * 100:+.2f}%; wins={wins}/{len(after)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("measurements.csv"))
