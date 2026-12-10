#!/usr/bin/env python3
"""Attribute a cold-prefix Llama 8B HTTP series with its 256-token Nsight trace."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import median


PROJECTORS = {
    "llama_q4k_mmq_fp32",
    "llama_q4k_mmq_gate_up_silu",
    "llama_q6k_mmq_fp32",
    "q4k_q8_probe_gemm",
    "q4k_q8_shared_probe_gemm",
    "quant_prefill_tf32x3",
}
ROLES = ("query", "key", "value", "output", "gate", "up", "down")


def http_series(path, mode):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    cases = [
        row["cases"]["1024"]
        for row in data["rows"]
        if row["mode"].removesuffix("-run2") == mode
    ]
    if not cases:
        raise ValueError(f"No HTTP samples for {mode}")
    requests = [request for case in cases for request in case["requests"]]
    if not all(
        request["prompt_tokens"] == 1024
        and request["completion_tokens"] == 64
        and request["prompt_count_matches"]
        and request["sse_text_matches"]
        for request in requests
    ):
        raise ValueError("Expected matched HTTP/SSE for 1024 input and 64 output tokens")
    return {
        "complete_requests": len(requests),
        "streams": sum(len(case["ttft_ms"]) for case in cases),
        "prefill_ms_p50": median(request["prefill_ms"] for request in requests),
        "decode_ms_p50": median(request["decode_ms"] for request in requests),
        "decode_tok_s_p50": median(request["decode_tokens_per_second"] for request in requests),
        "residual_ms_p50": median(
            request["wall_ms"] - request["prefill_ms"] - request["decode_ms"]
            for request in requests
        ),
        "sse_ttft_ms_p50": median(ttft for case in cases for ttft in case["ttft_ms"]),
        "http_ms_p50": median(request["wall_ms"] for request in requests),
    }


def phase(rows):
    timings = Counter()
    projections = 0
    for start, end, kernel, *_ in rows:
        duration_ms = (end - start) / 1e6
        if kernel == "llama_q4k_mmq_gate_up_silu":
            if ROLES[projections % 7] != "gate":
                raise ValueError("Fused projection is out of layer order")
            timings["gate/up/SiLU fused"] += duration_ms
            projections += 2
        elif kernel in PROJECTORS:
            role = ROLES[projections % 7]
            if kernel == "quant_prefill_tf32x3":
                complexity = "TF32x3"
            elif kernel == "llama_q4k_mmq_fp32":
                complexity = "Q4_K MMQ"
            elif kernel == "llama_q6k_mmq_fp32":
                complexity = "Q6_K MMQ"
            else:
                complexity = "Q4_K Q8"
            timings[f"{role} {complexity}"] += duration_ms
            projections += 1
        elif kernel == "llama_tiled_prefill_attention_f32":
            timings["attention F32 tiled"] += duration_ms
        else:
            timings["other"] += duration_ms
    if projections != 32 * 7:
        raise ValueError(f"Expected 32 layers and seven projections, got {projections}")
    timings["GPU sum"] = sum(timings.values())
    timings["GPU span"] = (max(row[1] for row in rows) - rows[0][0]) / 1e6
    timings["kernel launches"] = len(rows)
    return timings


def trace_series(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute(
            """SELECT k.start,k.end,s.value,k.registersPerThread,
                      k.staticSharedMemory+k.dynamicSharedMemory
               FROM CUPTI_ACTIVITY_KIND_KERNEL k
               JOIN StringIds s ON s.id=k.shortName
               ORDER BY k.start"""
        ).fetchall()
    grouped = []
    end = -10**12
    for row in rows:
        if row[0] - end > 350_000_000:
            grouped.append([])
        grouped[-1].append(row)
        end = max(end, row[1])
    blocks = [
        block for block in grouped
        if Counter(row[2] for row in block)["resident_rope_kv"] == 32
    ]
    if len(blocks) != 6:
        raise ValueError(f"Expected one warmup and five traced blocks, got {len(blocks)}")
    measures = [phase(block) for block in blocks[1:]]
    keys = sorted(set().union(*measures))
    fused_shape = sorted({
        (row[3], row[4])
        for block in blocks[1:]
        for row in block
        if row[2] == "llama_q4k_mmq_gate_up_silu"
    })
    return {
        "tokens": 256,
        "blocks": len(measures),
        "fused_registers_and_smem_bytes": fused_shape,
        "medians": {key: median(block[key] for block in measures) for key in keys},
    }



def decode_series(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute(
            """SELECT k.correlationId,k.start,k.end,s.value
               FROM CUPTI_ACTIVITY_KIND_KERNEL k
               JOIN StringIds s ON s.id=k.shortName
               WHERE k.graphId > 0 ORDER BY k.start"""
        ).fetchall()
    graphs = defaultdict(list)
    for correlation, start, end, kernel in rows:
        graphs[correlation].append((start, end, kernel))
    measurements = []
    for graph in graphs.values():
        counts = Counter(kernel for _, _, kernel in graph)
        if counts["resident_rope_kv"] != 32 or counts["quant_matvec_kernel"] != 225:
            continue
        timings = Counter()
        projection = 0
        for start, end, kernel in graph:
            ms = (end - start) / 1e6
            if kernel == "quant_matvec_kernel":
                role = ROLES[projection % len(ROLES)] if projection < 224 else "head"
                timings[f"{role} GEMV"] += ms
                timings["all GEMV"] += ms
                if role in ("gate", "up", "down"):
                    timings["all FFN GEMV"] += ms
                projection += 1
            if kernel in ("attention_merge", "attention_partials", "resident_attention"):
                timings["attention"] += ms
            timings["GPU sum"] += ms
        timings["GPU span"] = (max(row[1] for row in graph) - graph[0][0]) / 1e6
        timings["within-graph kernel gap"] = timings["GPU span"] - timings["GPU sum"]
        timings["GEMV share percent"] = 100 * timings["all GEMV"] / timings["GPU sum"]
        measurements.append(timings)
    if not measurements:
        raise ValueError("No complete single-token Llama 8B graphs found")
    return {
        "graphs": len(measurements),
        "medians": {key: median(graph[key] for graph in measurements) for key in measurements[0]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--http", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--mode", default="control")
    parser.add_argument("--decode-trace", type=Path)
    parser.add_argument("--reference-http-ms", type=float, default=823.8)
    parser.add_argument("--reference-multiple", type=float, default=1.2)
    parser.add_argument("--reference-decode-tok-s", type=float, default=105.299)
    args = parser.parse_args()
    http = http_series(args.http, args.mode)
    trace = trace_series(args.trace)
    target_ms = args.reference_http_ms * args.reference_multiple
    residual = http["residual_ms_p50"]
    prefill_budget = target_ms - residual - http["decode_ms_p50"]
    decode_budget = target_ms - residual - http["prefill_ms_p50"]
    report = {
        "mode": args.mode,
        "historical_reference_ms": args.reference_http_ms,
        "target_ms": target_ms,
        "gap_http_ms": http["http_ms_p50"] - target_ms,
        "http": http,
        "trace": trace,
        "planning_budgets": {
            "prefill_budget_ms_at_observed_decode": prefill_budget,
            "prefill_budget_ms_at_reference_decode": target_ms - residual - 64_000 / args.reference_decode_tok_s,
            "decode_budget_ms_at_observed_prefill": decode_budget,
            "decode_tok_s_at_observed_prefill": 64_000 / decode_budget if decode_budget > 0 else None,
        },
        "four_block_linear_fusion_ceiling_ms": trace["medians"]["gate/up/SiLU fused"] * 4,
    }
    if args.decode_trace:
        report["short_decode_trace"] = decode_series(args.decode_trace)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
