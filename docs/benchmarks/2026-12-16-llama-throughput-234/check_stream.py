#!/usr/bin/env python3
"""Exercise Llama MMQ boundaries, generation limits, text stops and SSE disconnects."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from benchmark_llama_cuda_prefill import (
    MMQ_MODEL_HASHES, MODES, fixture, open_port, validate_mmq, validate_mmq_selection,
)
from benchmark_engines import Server, http, save_report, sha256


def check_stream(server, case, profile):
    graph = "rbitnet_core_cuda_graph_replays_total"
    endpoint = server.base + "/v1/chat/completions"
    payload = dict(model=server.model["id"], messages=[dict(role="user", content=case["prompt"])],
                   max_tokens=16, temperature=0)
    before = server.metrics()
    raw = http(endpoint, payload)
    after = server.metrics()
    validate_mmq(64, before, after, profile)
    choice = raw["choices"][0]
    assert raw["usage"]["completion_tokens"] == 16 and choice["finish_reason"] == "length"
    text = choice["message"]["content"]
    assert len(text) > 12
    stop = text[5:12]
    prefix = text.split(stop, 1)[0]
    stopped = http(endpoint, dict(payload, stop=stop))["choices"][0]
    assert stopped["message"]["content"] == prefix and stopped["finish_reason"] == "stop"

    def stream(**options):
        with requests.post(endpoint, json=dict(payload, stream=True, **options),
                           stream=True, timeout=(10, 90)) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=1):
                if not line.startswith(b"data: "):
                    continue
                if line == b"data: [DONE]":
                    return
                chunk = json.loads(line[6:])["choices"][0]
                yield chunk["delta"].get("content", ""), chunk["finish_reason"]
            raise ValueError("SSE ended without [DONE]")

    chunks = list(stream(stop=stop))
    assert "".join(t for t, _ in chunks) == prefix and chunks[-1][1] == "stop"
    chunks = list(stream())
    assert "".join(t for t, _ in chunks) == text and chunks[-1][1] == "length"
    # Close a long request after the first visible text. Observe the replay
    # counter before issuing the next request, then test slot reuse.
    start = server.metrics()
    live = stream(max_tokens=512)
    try:
        assert next(piece for piece, _ in live if piece)
    finally:
        live.close()
    time.sleep(0.35)
    first = server.metrics()
    time.sleep(0.35)
    last = server.metrics()
    counts = validate_mmq(64, start, last, profile)
    replays = last[graph] - start[graph]
    assert first[graph] == last[graph] and 0 <= replays < 64, replays
    recovery = http(endpoint, payload)
    assert recovery["choices"][0]["message"]["content"] == text
    assert server.metrics()[graph] - last[graph] == after[graph] - before[graph] == 15
    return dict(budget=16, budget_finish="length", http_sse_agree=True,
                text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                stop_matches_prefix=True, stop_finish="stop", interrupted_budget=512,
                interrupted_graph_replays=replays, interrupted_mmq=counts,
                stable_at_ms=[350, 700], recovery_matches=True, recovery_graph_replays=15)


def run(config, model, profile, output):
    validate_mmq_selection([profile], [model], config.get("rbitnet_env"))
    ref = Server(dict(config, port=open_port()), model, "llama.cpp", "gpu", output)
    try:
        ref.start()
        fixtures = {n: fixture(ref.base, n, 0) for n in (63, 64, 128, 256, 257)}
    finally:
        ref.close()
    opts = dict(config, port=open_port(), rbitnet_env={**MODES[profile], "RBITNET_MAX_SEQ": "2048"})
    server = Server(opts, model, "rbitnet", "gpu", output)
    report = dict(profile=profile, dll_sha256=sha256(config["cuda_quant_library"]), cases={})
    try:
        server.start()
        for n, case in fixtures.items():
            before = server.metrics()
            row = server.request(case, 7)
            counts = validate_mmq(n, before, server.metrics(), profile)
            assert row["prompt_count_matches"] and row["completion_tokens"] == 7
            report["cases"][n] = dict(mmq=counts, completion_tokens=row["completion_tokens"])
        report["stream"] = check_stream(server, fixtures[64], profile)
    finally:
        server.close()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--profile", choices=MMQ_MODEL_HASHES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    conf = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    assert conf["context"] == 2048
    target, = [m for m in conf["models"] if m["id"] == args.model]
    result = run(conf, target, args.profile, args.output)
    save_report(args.output / (args.profile + ".json"), result)
    print(args.profile, result["stream"])
