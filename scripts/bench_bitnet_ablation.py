#!/usr/bin/env python3
"""Compare inference variants on one server build with real HTTP requests."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import time
import urllib.request


METRICS = (
    "rbitnet_inference_prefill_ms_sum",
    "rbitnet_inference_decode_ms_sum",
    "rbitnet_core_gpu_gemv_calls_total",
    "rbitnet_core_gpu_upload_bytes_total",
    "rbitnet_core_gpu_download_bytes_total",
    "rbitnet_core_llama_cuda_batch_projections_total",
    "rbitnet_core_i2s_cuda_gemv_calls_total",
    "rbitnet_core_prefix_cache_hits_total",
    "rbitnet_core_q4k_pool_ns_total",
    "rbitnet_core_q4k_pool_outside_work_ns_total",
    "rbitnet_core_q4k_pool_dispatch_ns_total",
    "rbitnet_core_q4k_pool_return_ns_total",
    "rbitnet_core_q4k_pool_assembly_ns_total",
)

VARIANTS = {
    "cpu": {},
    "cpu-avx512": {"RBITNET_I2S_AVX512": "1"},
    "cpu-prefix": {"RBITNET_PREFIX_KV": "1", "RBITNET_PREFIX_KV_RADIX_MAX": "8",
                   "RBITNET_PREFIX_KV_MAX_ENTRIES": "4"},
    "cpu-q8k": {"RBITNET_Q4K_Q8K": "1"},
    "cpu-pool-profile": {"RBITNET_PROFILE_Q4K_POOL": "1"},
    "cpu-direct-rows": {"RBITNET_CPU_DIRECT_ROWS": "1"},
    "cpu-qwen-paged-q8": {"RBITNET_QWEN3_PAGED_Q8": "1"},
    "cuda-dense": {"RBITNET_BACKEND": "cuda"},
    "cuda-dense-batch": {"RBITNET_BACKEND": "cuda", "RBITNET_LLAMA_CUDA_BATCH": "1"},
    "cuda-i2s": {"RBITNET_BACKEND": "cuda", "RBITNET_I2S_CUDA": "1"},
    "cuda-i2s-batch": {
        "RBITNET_BACKEND": "cuda", "RBITNET_I2S_CUDA": "1", "RBITNET_LLAMA_CUDA_BATCH": "1",
    },
}


def request(url, path, payload=None, timeout=600):
    kwargs = {} if payload is None else {
        "data": json.dumps(payload).encode(),
        "headers": {"Content-Type": "application/json"},
    }
    with urllib.request.urlopen(urllib.request.Request(url + path, **kwargs), timeout=timeout) as stream:
        return stream.read().decode()


def snapshot(url):
    data = {}
    for line in request(url, "/metrics").splitlines():
        if not line.startswith("#"):
            key, _, value = line.partition(" ")
            if key in METRICS or key in ("rbitnet_process_rss_bytes", "rbitnet_completion_tokens_total"):
                data[key] = int(value)
    return data


def measure(url, model, prompt, tokens, stream=False):
    before = snapshot(url)
    start = time.perf_counter()
    payload = {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": tokens, "temperature": 0,
    }
    if stream:
        payload.update(stream=True, stream_options={"include_usage": True})
    response = request(url, "/v1/chat/completions", payload)
    elapsed = time.perf_counter() - start
    after = snapshot(url)
    if stream:
        usage, finish = None, None
        text_chunks = []
        for line in response.splitlines():
            if not line.startswith("data: ") or line[6:] == "[DONE]":
                continue
            frame = json.loads(line[6:])
            if frame.get("usage") is not None:
                usage = frame["usage"]
            for choice in frame["choices"]:
                text_chunks.append(choice["delta"].get("content") or "")
                finish = choice.get("finish_reason") or finish
        if finish is None:
            raise RuntimeError("stream ended without a finish reason")
        if usage is None:
            # The current SSE route publishes completion counts via /metrics.
            count = after["rbitnet_completion_tokens_total"] - before["rbitnet_completion_tokens_total"]
            usage = {"prompt_tokens": None, "completion_tokens": count}
        text = "".join(text_chunks)
    else:
        result = json.loads(response)
        choice = result["choices"][0]
        text = choice["message"]["content"]
        usage, finish = result["usage"], choice["finish_reason"]
    return {
        "wall_ms": 1000 * elapsed, "usage": usage,
        "text": text, "finish_reason": finish,
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "rss_bytes": after.get("rbitnet_process_rss_bytes"),
        "delta": {k: after[k] - before.get(k, 0) for k in METRICS if k in after},
    }


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cancel_after_content(url, model, prompt):
    payload = {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 64, "temperature": 0, "stream": True,
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data: ") or line[6:].strip() == b"[DONE]":
                continue
            frame = json.loads(line[6:])
            if any(c["delta"].get("content") for c in frame["choices"]):
                return
    raise RuntimeError("no content arrived before cancellation")


def compare_variant(args, variant, prompts):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    config = {
        "RBITNET_MODEL": str(args.gguf.absolute()),
        "RBITNET_TOKENIZER": str(args.tokenizer.absolute()),
        "RBITNET_BACKEND": "cpu",
        "RBITNET_HYBRID_MAX_VRAM_MB": "6144",
        "RBITNET_HYBRID_OUTPUT": "0",
        "RBITNET_BIND": f"127.0.0.1:{port}",
        "RAYON_NUM_THREADS": "16",
    }
    if args.cuda_library:
        config["RBITNET_CUDA_QUANT_LIB"] = str(args.cuda_library.resolve())
    if args.context is not None:
        config["RBITNET_MAX_SEQ"] = str(args.context)
    config.update(VARIANTS[variant])
    env = {key: value for key, value in os.environ.items() if not key.startswith("RBITNET_")}
    env.update(config)
    log_path = args.out / f"{variant}.log"
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            [str(args.server.resolve())], env=env, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            for _ in range(600):
                if process.poll() is not None:
                    raise RuntimeError(f"server exited {process.returncode}; see {log_path}")
                try:
                    request(url, "/ready", timeout=1)
                    models = json.loads(request(url, "/v1/models", timeout=1))["data"]
                    if models:
                        break
                except OSError:
                    pass
                time.sleep(0.25)
            else:
                raise RuntimeError(f"server did not become ready; see {log_path}")
            model = models[0]["id"]
            measure(url, model, "Warmup request.", 1)
            rows = {}
            for name, prompt in prompts.items():
                if isinstance(prompt, str):
                    rows[name] = [
                        measure(url, model, prompt, args.tokens, args.stream) for _ in range(args.runs)
                    ]
                else:
                    # Interleave two distinct requests that share a prefix.
                    rows[name] = [
                        [measure(url, model, message, args.tokens, args.stream) for message in prompt]
                        for _ in range(args.runs)
                    ]
            result = {"config": config, "model": models[0], "rows": rows}
            if args.cancel_probe or args.sse_probe:
                pair = next((p for p in prompts.values() if isinstance(p, list) and len(p) >= 2), None)
                if pair is None:
                    raise ValueError("the prefix probes require two prompts with a shared prefix")
            if args.sse_probe:
                result["sse"] = [measure(url, model, message, args.tokens, True) for message in pair]
            if args.cancel_probe:
                cancel_after_content(url, model, pair[0])
                result["after_cancel"] = measure(url, model, pair[1], args.tokens, args.stream)
            return result
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "gguf", "tokenizer", "prompts", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cuda-library", type=Path)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--context", type=int)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--cancel-probe", action="store_true")
    parser.add_argument("--sse-probe", action="store_true")
    args = parser.parse_args()
    if args.runs < 1 or args.tokens < 1 or (args.context is not None and args.context < 1):
        parser.error("runs, tokens and context must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    prompts = json.loads(args.prompts.read_text(encoding="utf-8-sig"))
    metadata = {
        "platform": platform.platform(),
        "hashes": {key: digest(getattr(args, key)) for key in ("server", "gguf", "tokenizer", "prompts")},
    }
    if args.cuda_library:
        metadata["hashes"]["cuda_library"] = digest(args.cuda_library)
    for name in args.variants:
        print(f"Measuring {name}", flush=True)
        result = compare_variant(args, name, prompts)
        (args.out / f"{name}.json").write_text(
            json.dumps({"metadata": metadata, **result}, indent=2) + "\n", encoding="utf-8",
        )


if __name__ == "__main__":
    main()
