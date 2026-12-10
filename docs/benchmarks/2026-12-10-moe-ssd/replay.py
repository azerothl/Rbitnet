"""Estimate cold expert reads on held-out routing traces without changing routes."""

import argparse
from collections import Counter, OrderedDict
import gzip
import hashlib
from itertools import groupby
import json
from pathlib import Path
import runpy
import statistics


ROOT = Path(__file__).resolve().parents[3]
CAPTURE = ROOT / "docs/benchmarks/2026-10-04-expert-policies"
FAMILIES = ("prose", "code", "capital")
MODELS = ("gpt-oss-20b", "glm47-flash")
BUDGETS_MIB = (512, 2048, 8192)


def load_requests(model):
    label = model + "-cache8192"
    trace = CAPTURE / "traces" / label / "lru.jsonl.gz"
    payload = gzip.decompress(trace.read_bytes())
    responses = json.loads((CAPTURE / "traced" / label / "results.json").read_bytes())
    responses = [row for row in responses["rows"] if row["mode"] == "lru"]
    events = [json.loads(line) for line in payload.splitlines()]
    requests = []
    for _, group in groupby(events, key=lambda row: row["pass"]):
        rows = list(group)
        first = rows[0]
        if first["phase"] == "prefill" and first["position"] == 0:
            if len(requests) == len(responses):
                break  # Sampling parity and stop requests follow the HTTP benchmark.
            response = responses[len(requests)]
            requests.append((FAMILIES[response["prompt"]], response["response"]["usage"], []))
        requests[-1][2].extend(rows)
    assert len(requests) == len(responses) == 9
    for _, usage, rows in requests:
        prefill = {row["pass"] for row in rows if row["phase"] == "prefill"}
        decode = {row["pass"] for row in rows if row["phase"] == "decode"}
        assert len(prefill) == usage["prompt_tokens"]
        # Prefill emits the first token. A final step can also discover EOS.
        assert usage["completion_tokens"] - 1 <= len(decode) <= usage["completion_tokens"]
    return requests, hashlib.sha256(payload).hexdigest()


def profile_experts(requests, held_out):
    counts = Counter()
    for family, _, rows in requests:
        if family != held_out:
            for row in rows:
                counts.update((row["layer"], expert) for expert in row["selected"])
    return sorted(counts, key=lambda expert: (-counts[expert], expert))


def replay(requests, budget_bytes, pinned, sizes, collect_misses=False):
    dynamic = OrderedDict()
    occupied = sum(sizes[layer] for layer, _ in pinned)
    totals = []
    sampled_decode_misses = []
    for rows in requests:
        misses = Counter()
        per_decode_step = {}
        for row in rows:
            selected = [(row["layer"], expert) for expert in row["selected"]]
            protected = set(selected)
            phase = row["phase"]
            size = row["group_bytes"]
            if phase == "decode":
                per_decode_step.setdefault(row["pass"], 0)
            for expert in selected:
                if expert in pinned:
                    continue
                if expert in dynamic:
                    dynamic.move_to_end(expert)
                    continue
                misses[phase] += size
                if phase == "decode":
                    per_decode_step[row["pass"]] += size
                    if collect_misses:
                        sampled_decode_misses.append(expert)
                while occupied + size > budget_bytes:
                    victim = next(key for key in dynamic if key not in protected)
                    occupied -= dynamic.pop(victim)
                dynamic[expert] = size
                occupied += size
        totals.append((dict(misses), list(per_decode_step.values())))
    return totals, sampled_decode_misses


def summarize(stats):
    prefill_bytes = sum(misses.get("prefill", 0) for misses, _ in stats)
    decode_bytes = sum(misses.get("decode", 0) for misses, _ in stats)
    decode_steps = [size for _, steps in stats for size in steps]
    return {
        "prefill_bytes": prefill_bytes,
        "decode_bytes": decode_bytes,
        "decode_steps": len(decode_steps),
        "mean_bytes_per_decode_step": statistics.mean(decode_steps),
    }


def analyze(model):
    requests, trace_sha256 = load_requests(model)
    sizes = {row["layer"]: row["group_bytes"] for _, _, rows in requests for row in rows}
    assert all(sizes[row["layer"]] == row["group_bytes"] for _, _, rows in requests for row in rows)
    max_routed_bytes = max(len(row["selected"]) * row["group_bytes"]
                           for _, _, rows in requests for row in rows)

    # Check that the faster replay uses the same LRU and protection semantics.
    prefix = requests[0][2][:1000]
    existing = runpy.run_path(str(ROOT / "scripts/simulate_expert_cache.py"))["simulate"]
    expected = existing(prefix, 512 * 1024**2, "lru")["upload_bytes"]
    prefix_stats, _ = replay([prefix], 512 * 1024**2, set(), sizes)
    assert sum(prefix_stats[0][0].values()) == expected

    results = []
    io_sample = []
    for held_out in FAMILIES:
        profile = profile_experts(requests, held_out)
        test = [rows for family, _, rows in requests if family == held_out]
        for budget in BUDGETS_MIB:
            budget_bytes = budget * 1024**2
            for reserve in (0, 25, 50):
                cap = min(budget_bytes * reserve // 100, budget_bytes - max_routed_bytes)
                pinned = set()
                pinned_bytes = 0
                for key in profile:
                    size = sizes[key[0]]
                    if pinned_bytes + size <= cap:
                        pinned.add(key)
                        pinned_bytes += size
                collect = budget == 2048 and held_out == "code" and reserve == 0
                stats, misses = replay(test, budget_bytes, pinned, sizes, collect)
                results.append({
                    "budget_mib": budget,
                    "held_out": held_out,
                    "pinned_percent": reserve,
                    "pinned_bytes_at_startup": pinned_bytes,
                    "cold_request": summarize(stats[:1]),
                    "warm_requests": summarize(stats[1:]),
                })
                if collect:
                    unique = list(dict.fromkeys(misses))
                    io_sample = [unique[i * len(unique) // 32] for i in range(32)]
    assert len(io_sample) == len(set(io_sample)) == 32
    return {"trace_sha256": trace_sha256, "group_bytes_by_layer": sizes,
            "results": results, "io_sample": io_sample}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = {model: analyze(model) for model in MODELS}
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
