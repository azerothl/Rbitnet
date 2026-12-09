"""Successive multi-size comparison of Rbitnet, Ollama and llama.cpp.

Same GGUF per model. Prompt cache is off. The model stays loaded while three
requests of one size run back to back, then the next size starts.
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("RBITNET_WORKSPACE", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_engines as bench  # noqa: E402

OUT = Path(__file__).resolve().parent / "size-sweep"
MANIFEST = json.loads((Path(__file__).resolve().parent / "manifest.json").read_text(encoding="utf-8"))
MANIFEST["context"] = 2048
MANIFEST["startup_timeout"] = 300
MANIFEST.pop("ollama_pid", None)

MODELS = [
    {
        "id": "tinyllama-1.1b",
        "architecture": "llama",
        "gguf": os.environ.get("TINYLLAMA_GGUF", ""),
        "tokenizer": os.environ.get("TINYLLAMA_TOKENIZER", str(ROOT / "models" / "tinyllama-direct" / "tokenizer.json")),
        "ollama": "tinyllama:latest",
        "quantization": "Q4_0",
        "parameters": "1.1B",
    },
    {
        "id": "llama32-1b",
        "architecture": "llama",
        "gguf": os.environ.get("LLAMA32_1B_GGUF", ""),
        "tokenizer": os.environ.get("LLAMA_TOKENIZER", str(ROOT / "models" / "exported-llama" / "tokenizer.json")),
        "ollama": "rbitnet-bench-llama32-1b:q4_k_m",
        "quantization": "Q4_K_M",
        "parameters": "1.2B",
    },
    {
        "id": "llama32-3b",
        "architecture": "llama",
        "gguf": os.environ.get("LLAMA32_1B_OLLAMA_GGUF", ""),
        "tokenizer": os.environ.get("LLAMA_TOKENIZER", str(ROOT / "models" / "exported-llama" / "tokenizer.json")),
        "ollama": "llama3.2:latest",
        "quantization": "Q4_K_M",
        "parameters": "3.2B",
    },
    {
        "id": "llama31-8b",
        "architecture": "llama",
        "gguf": os.environ.get("LLAMA31_8B_GGUF", ""),
        "tokenizer": os.environ.get("LLAMA_TOKENIZER", str(ROOT / "models" / "exported-llama" / "tokenizer.json")),
        "ollama": "llama3.1:latest",
        "quantization": "Q4_K_M",
        "parameters": "8.0B",
    },
]
SIZES = [
    {"id": "p64-n32", "prompt_tokens": 64, "max_tokens": 32},
    {"id": "p256-n32", "prompt_tokens": 256, "max_tokens": 32},
    {"id": "p1024-n32", "prompt_tokens": 1024, "max_tokens": 32},
    {"id": "p128-n128", "prompt_tokens": 128, "max_tokens": 128},
    {"id": "p128-n512", "prompt_tokens": 128, "max_tokens": 512},
    {"id": "p1024-n256", "prompt_tokens": 1024, "max_tokens": 256},
]
SUCCESSIVE = 3
CPU_MODELS = {"tinyllama-1.1b", "llama32-1b"}
ENGINES = ["llama.cpp", "ollama", "rbitnet"]


def tokenize(base, text):
    return bench.http(base + "/tokenize", {"content": text, "add_special": True})["tokens"]


def fit_prompt(base, target, salt):
    prefix = (
        f"<|start_header_id|>user<|end_header_id|>\n\n"
        f"Series {salt}. Continue this inventory. Do not conclude.\n"
    )
    suffix = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    line = "Item {n}: cedar box, glass lamp, river stone, copper key.\n"
    count = 1
    while True:
        text = prefix + "".join(line.format(n=i) for i in range(count)) + suffix
        if len(tokenize(base, text)) >= target or count > 4000:
            break
        count *= 2
    best_text, best_n = text, len(tokenize(base, text))
    low, high = 0, count
    while low <= high:
        mid = (low + high) // 2
        text = prefix + "".join(line.format(n=i) for i in range(mid)) + suffix
        n = len(tokenize(base, text))
        if n <= target:
            best_text, best_n = text, n
            low = mid + 1
        else:
            high = mid - 1
    pad = " lamp"
    while best_n < target and len(pad) < 400:
        trial = best_text[: -len(suffix)] + pad + suffix
        n = len(tokenize(base, trial))
        if n > target:
            break
        best_text, best_n = trial, n
        pad += " lamp"
    ids = tokenize(base, best_text)
    return {"prompt": best_text, "token_ids": ids, "actual_prompt_tokens": len(ids)}


def build_fixtures(model):
    path = OUT / f"{model['id']}-prompts.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    log_dir = OUT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    server = bench.Server(MANIFEST, model, "llama.cpp", "cpu", log_dir)
    fixtures = []
    try:
        server.start()
        warm = fit_prompt(server.base, 64, 0)
        warm.update(id="warmup", prompt_tokens=64, max_tokens=8)
        fixtures.append(warm)
        for size in SIZES:
            for index in range(1, SUCCESSIVE + 1):
                item = fit_prompt(server.base, size["prompt_tokens"], index * 100 + size["prompt_tokens"])
                item.update(id=f"{size['id']}-{index}", prompt_tokens=size["prompt_tokens"], max_tokens=size["max_tokens"], successive=index)
                fixtures.append(item)
                bench.emit({"fixture": [model["id"], item["id"], item["actual_prompt_tokens"]]})
    finally:
        server.close()
    path.write_text(json.dumps(fixtures), encoding="utf-8")
    return fixtures


def unload_ollama():
    try:
        loaded = bench.http(MANIFEST["ollama_url"] + "/api/ps").get("models", [])
    except Exception:
        return
    for model in loaded:
        name = model.get("name") or model.get("model")
        if name:
            bench.http(MANIFEST["ollama_url"] + "/api/generate", {"model": name, "keep_alive": 0, "prompt": ""})


def key(model, engine, backend):
    return f"{model}|{engine}|{backend}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    result_path = OUT / "results.json"
    report = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol": {
            "successive_requests": SUCCESSIVE,
            "sizes": SIZES,
            "temperature": 0,
            "cache_prompt": False,
            "context": 2048,
            "kv_dtype": {"rbitnet": "f32", "llama.cpp": "f32", "ollama": "default f16"},
            "threads": MANIFEST["threads"],
            "notes": "Model stays loaded across successive requests and sizes. Prompt cache disabled. Qwen2 skipped: Rbitnet rejects that architecture.",
        },
        "environment": MANIFEST["environment"],
        "rows": [],
    }
    done = {key(row["model"], row["engine"], row["backend"]) for row in report["rows"] if row.get("status") in ("ok", "prompt_mismatch")}
    for model in MODELS:
        fixtures = build_fixtures(model)
        for backend in ("gpu", "cpu"):
            if backend == "cpu" and model["id"] not in CPU_MODELS:
                continue
            for engine in ENGINES:
                if key(model["id"], engine, backend) in done:
                    continue
                unload_ollama()
                bench.emit({"starting": [model["id"], engine, backend]})
                row = {"model": model["id"], "parameters": model["parameters"], "quantization": model["quantization"], "engine": engine, "backend": backend, "status": "running", "samples": []}
                server = bench.Server(MANIFEST, model, engine, backend, OUT / "logs")
                try:
                    started = time.perf_counter()
                    server.start()
                    row["server_ready_ms"] = (time.perf_counter() - started) * 1000
                    warmup = next(item for item in fixtures if item["id"] == "warmup")
                    server.request(warmup, warmup["max_tokens"])
                    for fixture in fixtures:
                        if fixture["id"] == "warmup":
                            continue
                        sample = server.request(fixture, fixture["max_tokens"])
                        sample["fixture"] = fixture["id"]
                        sample["requested_prompt_tokens"] = fixture["prompt_tokens"]
                        sample["requested_max_tokens"] = fixture["max_tokens"]
                        sample["successive"] = fixture["successive"]
                        row["samples"].append(sample)
                        bench.emit({
                            "sample": [model["id"], engine, backend, fixture["id"]],
                            "decode_tps": sample.get("decode_tokens_per_second"),
                            "prefill_ms": sample.get("prefill_ms"),
                            "completion_tokens": sample.get("completion_tokens"),
                            "prompt_count_matches": sample.get("prompt_count_matches"),
                        })
                    aligned = all(sample["prompt_count_matches"] for sample in row["samples"])
                    row["status"] = "ok" if aligned else "prompt_mismatch"
                except Exception as error:
                    row["status"] = "error"
                    row["error"] = str(error)
                    bench.emit({"failed": [model["id"], engine, backend], "error": str(error)[:800]})
                finally:
                    try:
                        row["memory"] = server.close()
                    except Exception as error:
                        row["close_error"] = str(error)
                    report["rows"].append(row)
                    result_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                bench.emit({"completed": [model["id"], engine, backend], "status": row["status"]})
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    result_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
