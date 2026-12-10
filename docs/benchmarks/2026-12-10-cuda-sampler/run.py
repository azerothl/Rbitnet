"""Compare the reference and exact heap host samplers on resident CUDA Qwen."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.request


SETTINGS = {
    "RBITNET_BACKEND": "cuda",
    "RBITNET_CUDA_QWEN_FULL": "1",
    "RBITNET_CUDA_QWEN_PREFILL": "1",
    "RBITNET_MAX_SEQ": "2048",
    "RBITNET_PREFIX_KV": "0",
    "RAYON_NUM_THREADS": "16",
    "RBITNET_CHAT_FORMAT": "auto",
}
PROMPTS = {
    "short": "Write a concise story about an engineer who finds a forgotten clock in a station. Start directly.",
    "long": (
        "Write a story about an engineer who discovers a forgotten clock in an abandoned train station. "
        "The clock stops whenever the river floods. "
        + " ".join(f"At platform {i} there is a broken sign and a wooden bench." for i in range(1, 13))
        + " Start directly with the discovery and describe the decision they make."
    ),
}
OPTIONS = {
    "greedy": {"temperature": 0.0},
    "multinomial": {"temperature": 0.7},
    "nucleus": {"temperature": 0.7, "top_p": 0.9, "frequency_penalty": 0.1},
}
RUN_ORDER = (0, 1, 1, 0)
REPETITIONS = 3
MAX_TOKENS = 32
SEED = 42
COUNTERS = {
    "rbitnet_inference_prefill_ms_sum",
    "rbitnet_inference_decode_ms_sum",
    "rbitnet_core_gpu_qwen_full_tokens_total",
    "rbitnet_core_gpu_prefill_blocks_total",
    "rbitnet_core_gpu_prefill_tokens_total",
    "rbitnet_core_gpu_download_bytes_total",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def available_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def get(url, path, body=None, timeout=15):
    request = urllib.request.Request(
        url + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def wait_for_model(url, process):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited with status {process.returncode}")
        try:
            models = json.loads(get(url, "/v1/models", timeout=1))["data"]
            loaded = next((model for model in models if model.get("loaded")), None)
            if loaded is not None:
                return loaded
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(0.15)
    raise RuntimeError("server did not load within 60 seconds")


def resident_qwen_metadata(model):
    metadata = model["metadata"]
    full_cuda = metadata.get("hybrid_offload", "").startswith("native dense Qwen CUDA pipeline")
    if metadata["backend"] != "cuda" or not metadata["backend_accelerated"] or not full_cuda:
        raise RuntimeError("the model must use the full CUDA Qwen path")
    return {
        "id": model["id"],
        "architecture": metadata["architecture"],
        "backend": metadata["backend"],
        "backend_accelerated": metadata["backend_accelerated"],
        "context_capacity": metadata["context_capacity"],
        "full_cuda_qwen": full_cuda,
    }


def metrics(url):
    values = {}
    for line in get(url, "/metrics").decode().splitlines():
        name, _, value = line.partition(" ")
        if name in COUNTERS:
            values[name] = float(value)
    if COUNTERS.difference(values):
        raise RuntimeError(f"missing counters: {sorted(COUNTERS.difference(values))}")
    return values


def payload(model, prompt, options):
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "seed": SEED,
        **options,
    }


def measure_requests(url, model, run, heap):
    for prompt in PROMPTS.values():
        get(url, "/v1/chat/completions", payload(model, prompt, OPTIONS["nucleus"]))

    tags = tuple(OPTIONS)
    if run % 2:
        tags = tags[::-1]
    rows = []
    for repeat in range(REPETITIONS):
        for tag in tags:
            for name, prompt in PROMPTS.items():
                request = payload(model, prompt, OPTIONS[tag])
                before = metrics(url)
                start = time.perf_counter_ns()
                response = json.loads(get(url, "/v1/chat/completions", request))
                wall_ms = (time.perf_counter_ns() - start) / 1e6
                after = metrics(url)
                choice = response["choices"][0]
                usage = response["usage"]
                if usage["completion_tokens"] <= 0:
                    raise RuntimeError("empty generation cannot be timed")
                rows.append({
                    "run": run,
                    "heap": heap,
                    "repeat": repeat,
                    "tag": tag,
                    "prompt": name,
                    "wall_ms": wall_ms,
                    "usage": usage,
                    "finish": choice["finish_reason"],
                    "text_sha": hashlib.sha256(choice["message"]["content"].encode()).hexdigest(),
                    "metrics": {
                        name: round(value - before[name], 6)
                        for name, value in after.items()
                        if value != before[name]
                    },
                })
    return rows


def run_trial(server, url, env, run, heap, output):
    with (output.parent / f"server-{run}.log").open("wb") as log:
        process = subprocess.Popen(
            [str(server)],
            env=env | {"RBITNET_CPU_TOP_P_HEAP": str(heap)},
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            model = resident_qwen_metadata(wait_for_model(url, process))
            print(f"Ready: trial {run}, heap={heap}", flush=True)
            return model, measure_requests(url, model["id"], run, heap)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("server", "dll", "model", "tokenizer"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("target/cuda-sampler/measurements.json"))
    args = parser.parse_args()
    inputs = {name: getattr(args, name).resolve() for name in ("server", "dll", "model", "tokenizer")}
    for path in inputs.values():
        if not path.is_file():
            parser.error(f"file not found: {path}")

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    port = available_port()
    env = {name: value for name, value in os.environ.items() if not name.startswith("RBITNET_")}
    env.update(SETTINGS)
    env.update({
        "RBITNET_MODEL": str(inputs["model"]),
        "RBITNET_TOKENIZER": str(inputs["tokenizer"]),
        "RBITNET_CUDA_QUANT_LIB": str(inputs["dll"]),
        "RBITNET_BIND": f"127.0.0.1:{port}",
    })

    report = {
        "sha256": {name: sha256_file(path) for name, path in inputs.items()},
        "settings": SETTINGS,
        "protocol": {
            "run_order": RUN_ORDER,
            "repetitions_per_trial": REPETITIONS,
            "prompts": PROMPTS,
            "options": OPTIONS,
            "max_tokens": MAX_TOKENS,
            "seed": SEED,
        },
        "model_metadata": [],
        "rows": [],
    }
    url = f"http://127.0.0.1:{port}"
    for run, heap in enumerate(RUN_ORDER):
        model, rows = run_trial(inputs["server"], url, env, run, heap, output)
        report["model_metadata"].append(model)
        report["rows"].extend(rows)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Completed: trial {run}", flush=True)


if __name__ == "__main__":
    main()
