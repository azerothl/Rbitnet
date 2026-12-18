#!/usr/bin/env python3
"""Run a cold-prefix CUDA Llama comparison and optional Nsight captures."""

import argparse
import hashlib
import json
import math
import os
import socket
import statistics
import subprocess
import time
from pathlib import Path

from benchmark_engines import Server, http, save_report, sha256


MMQ_GGUF_SHA256 = "667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29"

MMQ_MODEL_HASHES = {
    "mmq-1b": "3f5a22426976ab26cfe84dba63c1d08391717abb1af893e10f1b2968d862dcc1",
    "mmq-8b": MMQ_GGUF_SHA256,
}

MODES = {
    "llama.cpp": {},
    "serial": {"RBITNET_CUDA_PREFILL": "0", "RBITNET_CUDA_PREFILL_TF32X3": "0"},
    "simt": {"RBITNET_CUDA_PREFILL": "1", "RBITNET_CUDA_PREFILL_TF32X3": "0"},
    "tensor": {"RBITNET_CUDA_PREFILL": "1", "RBITNET_CUDA_PREFILL_TF32X3": "1"},
    # All 16 layers use Q4_K MMQ on the pinned Llama 3.2 1B Q4_K_M.
    "mmq-1b": {
        "RBITNET_CUDA_PREFILL": "1",
        "RBITNET_CUDA_PREFILL_TF32X3": "1",
        "RBITNET_CUDA_PREFILL_TOKENS": "256",
        "RBITNET_CUDA_PREFILL_Q4K_MMQ": "mask:ffff",
        "RBITNET_CUDA_PREFILL_Q4K_MMQ_FUSED": "1",
        "RBITNET_CUDA_PREFILL_Q4K_MMQ_FUSED_TILE": "64",
        "RBITNET_CUDA_PREFILL_Q4K_Q8_DOWN": "1",
        "RBITNET_CUDA_PREFILL_Q4K_MMQ_DOWN": "all",
        "RBITNET_CUDA_PREFILL_Q6K_Q8": "down",
        "RBITNET_CUDA_PREFILL_Q6K_MMQ_DOWN": "64",
        "RBITNET_PREFILL_CHUNK_TOKENS": "256",
    },
    # Opt-in profile for the tested Llama 3.1 8B Q4_K_M tensor layout.
    "mmq-8b": {
        "RBITNET_CUDA_PREFILL": "1",
        "RBITNET_CUDA_PREFILL_TF32X3": "1",
        "RBITNET_CUDA_PREFILL_TOKENS": "256",
        "RBITNET_CUDA_PREFILL_Q4K_Q8": "gate-up:32:24",
        "RBITNET_CUDA_PREFILL_Q4K_Q8_TILE32": "1",
        "RBITNET_CUDA_PREFILL_Q4K_Q8_SHARED": "4",
        "RBITNET_CUDA_PREFILL_Q4K_Q8_TILE64": "shared2",
        "RBITNET_CUDA_PREFILL_Q4K_Q8_ATTN": "3",
        "RBITNET_CUDA_PREFILL_Q4K_Q8_ATTN_SHARED": "2",
        "RBITNET_CUDA_PREFILL_Q4K_Q8_DOWN": "1",
        "RBITNET_CUDA_PREFILL_Q6K_Q8": "auto",
        "RBITNET_CUDA_PREFILL_Q6K_Q8_TILE32": "direct",
        "RBITNET_CUDA_PREFILL_TILED_ATTN": "1",
        "RBITNET_CUDA_PREFILL_Q4K_MMQ": "mask:ffffffc0",
        "RBITNET_CUDA_PREFILL_Q4K_MMQ_FUSED": "1",
        "RBITNET_CUDA_PREFILL_Q4K_MMQ_FUSED_TILE": "64",
        "RBITNET_CUDA_PREFILL_Q4K_MMQ_FUSED_SCOPE": "all",
        "RBITNET_CUDA_PREFILL_Q4K_MMQ_DOWN": "all",
        "RBITNET_CUDA_PREFILL_Q6K_MMQ_DOWN": "64",
        "RBITNET_PREFILL_CHUNK_TOKENS": "256",
    },
    "auto": {"RBITNET_CUDA_PREFILL": "auto"},
    "ollama": {},
}


def open_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def fixture(base, length, index):
    prefix = (f"<|start_header_id|>system<|end_header_id|>\n\nReference {index}. "
              "These are optional setting notes:")
    suffix = ("<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
              "Write a detailed story of at least 300 words about a robot exploring a forest. "
              "Start the story immediately.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    padding = max(length - 40, 0)
    for _ in range(8):
        prompt = prefix + " technical" * padding + suffix
        ids = http(base + "/tokenize", {"content": prompt, "add_special": True})["tokens"]
        if len(ids) == length:
            return {"prompt": prompt, "token_ids": ids}
        padding += length - len(ids)
    raise RuntimeError(f"Could not calibrate a {length}-token prompt")


def summarize(rows, ttft):
    def p95(values):
        return sorted(values)[math.ceil(len(values) * 0.95) - 1]

    return {
        "prefill_ms_p50": statistics.median(r["prefill_ms"] for r in rows),
        "decode_tps_p50": statistics.median(r["decode_tokens_per_second"] for r in rows),
        "wall_ms_p50": statistics.median(r["wall_ms"] for r in rows),
        "wall_ms_p95": p95([r["wall_ms"] for r in rows]),
        "ttft_ms_p50": statistics.median(ttft),
        "ttft_ms_p95": p95(ttft),
    }


def measure(server, fixtures, repetitions, *, mmq=False):
    if mmq is True:  # Existing callers enabled the 8B profile with a boolean.
        mmq = "mmq-8b"
    if mmq is not False and mmq not in MMQ_MODEL_HASHES:
        raise ValueError(f"Unknown MMQ profile: {mmq}")

    def request(case, count, stream=False):
        before = server.metrics() if server.engine == "rbitnet" else None
        row = server.request(case, count, stream=stream)
        if before is None:
            return row

        # Rbitnet's SSE chunks carry text, not token counts. Read counters
        # outside the timed interval and only attribute a single cold call.
        after = server.metrics()
        calls = after["rbitnet_inference_calls_total"] - before["rbitnet_inference_calls_total"]
        tokens = after["rbitnet_completion_tokens_total"] - before["rbitnet_completion_tokens_total"]
        hits = after["rbitnet_core_prefix_cache_hits_total"] - before["rbitnet_core_prefix_cache_hits_total"]
        expected = count if stream else row["completion_tokens"]
        if calls != 1 or tokens != expected or hits:
            raise RuntimeError(f"Unaligned Rbitnet counters: {calls} calls, {tokens}/{expected} tokens, {hits} prefix hits")
        if stream:
            if not row["done"] or row["finish_reason"] not in ("stop", "length"):
                raise RuntimeError("Incomplete Rbitnet SSE response: expected finish_reason followed by [DONE]")
            row["completion_tokens"] = int(tokens)
        if mmq:
            row["mmq_counts"] = validate_mmq(len(case["token_ids"]), before, after, profile=mmq)
        return row

    request(fixtures[0], 64)
    rows = []
    first_content = []
    for i in range(repetitions):
        if server.engine == "ollama":
            server.unload_and_preload()
        row = request(fixtures[1 + i], 64)
        if not row["prompt_count_matches"] or row["completion_tokens"] != 64:
            raise RuntimeError(f"Unaligned request: {row['prompt_tokens']} input and {row['completion_tokens']} output")
        text = row.pop("text")
        row["text_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        row.pop("thinking", None)
        rows.append(row)
        if server.engine == "ollama":
            server.unload_and_preload()
        stream = request(fixtures[1 + i], 64, stream=True)
        if stream["first_content_ms"] is None:
            raise RuntimeError("The SSE response contained no text")
        first_content.append(stream["first_content_ms"])
        row["sse_text_matches"] = stream["text"] == text
        if server.engine == "rbitnet":
            if not row["sse_text_matches"] or stream["finish_reason"] != row["finish_reason"]:
                raise RuntimeError("Rbitnet text or finish reason differs between HTTP and SSE")
            row["sse_done"] = stream["done"]
            row["sse_finish_reason"] = stream["finish_reason"]
            row["sse_completion_tokens"] = stream["completion_tokens"]
            if mmq:
                row["sse_mmq_counts"] = stream["mmq_counts"]
    return {"summary": summarize(rows, first_content), "requests": rows, "ttft_ms": first_content}


def validate_mmq(length, before, after, profile="mmq-8b"):
    """Check individual HTTP and SSE requests against the pinned layer layout."""
    wide, tail = divmod(length, 256)
    half, tail = divmod(tail, 128)
    full = wide + half
    blocks = full + int(tail == 64)
    if profile == "mmq-1b":
        layers, extra, q4_down, q6_down = 16, 0, 8, 8
    elif profile == "mmq-8b":
        layers, extra, q4_down, q6_down = 26, 6, 16, 14
    else:
        raise ValueError(f"Unknown MMQ profile: {profile}")
    # Q/K/O + gate/up for each selected layer. Only wide tiles fuse the
    # extra gate/up pairs, and down projections require a full tile.
    expected = {
        "q4k_mmq": 5 * layers * blocks + 2 * extra * wide,
        "q4k_mmq_fused": layers * blocks + extra * wide,
        "q4k_mmq_down": q4_down * full,
        "q6k_mmq_down": q6_down * full,
    }
    counters = {op: f"rbitnet_core_gpu_llama_{op}_calls_total" for op in expected}
    counters["prefix_hits"] = "rbitnet_core_prefix_cache_hits_total"
    counts = {op: after[key] - before[key] for op, key in counters.items()}
    if counts != {**expected, "prefix_hits": 0}:
        raise RuntimeError(f"Unexpected {profile} counts at length {length}: {counts}, expected {expected} with cold KV")
    return counts


def capture(args, model, config, mode, request, output):
    env = {k: v for k, v in os.environ.items() if not k.startswith("RBITNET_")}
    base = f"http://127.0.0.1:{config['port']}"
    env.update(RBITNET_MODEL=model["gguf"], RBITNET_TOKENIZER=model["tokenizer"],
               RBITNET_BACKEND="cuda", RBITNET_BIND=base.removeprefix("http://"),
               RBITNET_CHAT_TEMPLATE="{user}", RBITNET_LLAMA_ENCODE_ADD_SPECIAL="1",
               RBITNET_CUDA_QUANT_LIB=config["cuda_quant_library"], RBITNET_MAX_SEQ=str(config["context"]),
               RBITNET_MAX_CONCURRENT="1", RBITNET_PREFIX_KV="0", **MODES[mode])
    name = output / f"{model['id']}-{mode}"
    started = time.monotonic()
    with name.with_suffix(".log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen([str(args.nsys), "profile", "--trace=cuda", "--sample=none",
                                    "--cuda-graph-trace=node", "--delay=5", "--duration=18",
                                    "--force-overwrite=true", "-o", str(name), config["rbitnet"], "serve"],
                                   env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            while time.monotonic() - started < 17:
                if process.poll() is not None:
                    raise RuntimeError(f"Nsight exited before capture, see {name.with_suffix('.log')}")
                try:
                    if http(base + "/v1/models", timeout=1)["data"]:
                        break
                except (RuntimeError, OSError):
                    pass
                time.sleep(0.25)
            else:
                raise RuntimeError("Profile server did not start")
            time.sleep(max(0, 5.7 - (time.monotonic() - started)))
            server = Server(config, model, "rbitnet", "gpu", output)
            before = server.metrics() if mode in MMQ_MODEL_HASHES else None
            row = server.request(request, 1)
            if mode in MMQ_MODEL_HASHES:
                validate_mmq(len(request["token_ids"]), before, server.metrics(), profile=mode)
            if not row["prompt_count_matches"]:
                raise RuntimeError("Profile request uses a different token count")
            if process.wait(timeout=45) != 0:
                raise RuntimeError(f"Nsight capture failed, see {name.with_suffix('.log')}")
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


def validate_mmq_selection(modes, models, overrides):
    """Check all measured and traced modes before starting any engine."""
    profiles = set(modes).intersection(MMQ_MODEL_HASHES)
    if not profiles:
        return
    if len(profiles) != 1:
        raise ValueError("Run mmq-1b and mmq-8b separately with their matching GGUF")
    profile = profiles.pop()
    if overrides:
        raise ValueError(f"Use a clean manifest without rbitnet_env for the controlled {profile} comparison")
    if not models or any(sha256(m["gguf"]) != MMQ_MODEL_HASHES[profile] for m in models):
        raise ValueError(f"{profile} requires its pinned Q4_K_M GGUF (see #234)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--serial-repeats", type=int, help="Use a smaller sample for the slow serial control")
    parser.add_argument("--ollama-repeats", type=int, default=3)
    parser.add_argument("--nsys", type=Path)
    parser.add_argument("--profile-modes", nargs="+", choices=("serial", "simt", "tensor", "auto", *MMQ_MODEL_HASHES),
                        default=["serial", "simt", "tensor"])
    parser.add_argument("--modes", nargs="+", choices=MODES,
                        default=["llama.cpp", "serial", "simt", "tensor", "ollama"])
    parser.add_argument("--models", nargs="+", help="Limit the run to these manifest model IDs")
    parser.add_argument("--lengths", nargs="+", type=int, default=[64, 633, 1024])
    args = parser.parse_args()
    repeats = {"ollama": args.ollama_repeats, "serial": args.serial_repeats or args.repeats}
    if min(args.repeats, *repeats.values(), *args.lengths) < 1:
        parser.error("Token lengths and repetition counts must be positive")
    config = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    selected = [m for m in config["models"] if not args.models or m["id"] in args.models]
    try:
        validate_mmq_selection(args.modes + (args.profile_modes if args.nsys else []),
                               selected, config.get("rbitnet_env"))
    except ValueError as exc:
        parser.error(str(exc))
    config.setdefault("port", open_port())
    config.setdefault("context", 2048)
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"context": config["context"], "environment": config.get("environment", {}), "models": [], "rows": []}
    for model in selected:
        report["models"].append({"id": model["id"], "sha256": sha256(model["gguf"]),
                                 "tokenizer_sha256": sha256(model["tokenizer"])})
        ref = Server(config, model, "llama.cpp", "gpu", args.output)
        try:
            ref.start()
            count = max(args.repeats, *repeats.values()) + 1
            requests = {n: [fixture(ref.base, n, i) for i in range(count)] for n in args.lengths}
        finally:
            ref.close()
        for mode in args.modes:
            engine = mode if mode in ("llama.cpp", "ollama") else "rbitnet"
            options = dict(config, rbitnet_env={**config.get("rbitnet_env", {}), **MODES[mode],
                                                "RBITNET_MAX_SEQ": str(config["context"])})
            server = Server(options, model, engine, "gpu", args.output)
            server.log_path = args.output / f"{model['id']}-{mode}.log"
            row = {"model": model["id"], "mode": mode, "cases": {}}
            try:
                server.start()
                for n, cases in requests.items():
                    result = measure(server, cases, repeats.get(mode, args.repeats),
                                     mmq=mode if mode in MMQ_MODEL_HASHES else False)
                    row["cases"][n] = result
                    print(model["id"], mode, n, result["summary"], flush=True)
                if engine == "rbitnet":
                    row["metrics"] = server.metrics()
            finally:
                row["memory"] = server.close()
                report["rows"].append(row)
                save_report(args.output / "measurements.json", report)
        if args.nsys:
            trace_dir = args.output / "traces"
            trace_dir.mkdir(exist_ok=True)
            for mode in args.profile_modes:
                capture(args, model, config, mode, requests[max(requests)][0], trace_dir)


if __name__ == "__main__":
    main()
