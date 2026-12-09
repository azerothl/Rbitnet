"""GPU comparison for Qwen3.5, Qwen3-8B and GLM-4.7-Flash.

Same GGUF per model, greedy decoding, prompt cache off, three successive
requests at each prompt length. Qwen3-8B was not installed in Ollama; the
runner waits for the downloaded Q4_K_M file and registers that exact file.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(os.environ.get("RBITNET_WORKSPACE", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_engines as bench  # noqa: E402

OUT = Path(__file__).resolve().parent / "family-sweep"
MANIFEST = json.loads((Path(__file__).resolve().parent / "manifest.json").read_text(encoding="utf-8"))
MANIFEST["context"] = 2048
MANIFEST["startup_timeout"] = 600
MANIFEST.pop("ollama_pid", None)

TOKENIZERS = Path(os.environ.get("TOKENIZER_ROOT", ROOT / "models" / "tokenizers"))
QWEN3_8B = Path(os.environ.get("QWEN3_8B_GGUF", ""))
OLLAMA = Path(os.environ.get("OLLAMA_EXE", "ollama"))

MODELS = [
    {
        "id": "qwen35-2b",
        "architecture": "qwen35",
        "gguf": os.environ.get("QWEN35_2B_GGUF", ""),
        "tokenizer": str(TOKENIZERS / "qwen35" / "tokenizer.json"),
        "ollama": "qwen3.5:2b",
        "quantization": "Q8_0",
        "parameters": "2.3B",
    },
    {
        "id": "qwen35-9b",
        "architecture": "qwen35",
        "gguf": os.environ.get("QWEN35_9B_GGUF", ""),
        "tokenizer": str(TOKENIZERS / "qwen35" / "tokenizer.json"),
        "ollama": "qwen3.5:9b",
        "quantization": "Q4_K_M",
        "parameters": "9.7B",
    },
    {
        "id": "qwen3-8b",
        "architecture": "qwen3",
        "gguf": str(QWEN3_8B),
        "tokenizer": str(TOKENIZERS / "qwen3-8b" / "tokenizer.json"),
        "ollama": "rbitnet-bench-qwen3-8b:q4_k_m",
        "quantization": "Q4_K_M",
        "parameters": "8.2B",
    },
    {
        "id": "glm47-flash",
        "architecture": "glm4moelite",
        "gguf": os.environ.get("GLM47_FLASH_GGUF", ""),
        "tokenizer": str(TOKENIZERS / "glm47" / "tokenizer.json"),
        "ollama": "glm-4.7-flash:latest",
        "quantization": "Q4_K_M",
        "parameters": "29.9B",
    },
]
SIZES = [
    {"id": "p64-n32", "prompt_tokens": 64, "max_tokens": 32},
    {"id": "p256-n32", "prompt_tokens": 256, "max_tokens": 32},
    {"id": "p1024-n32", "prompt_tokens": 1024, "max_tokens": 32},
]
SUCCESSIVE = 3
ENGINES = ["llama.cpp", "ollama", "rbitnet"]
BACKEND = os.environ.get("FAMILY_BACKEND", "gpu")
ONLY = {item for item in os.environ.get("FAMILY_MODELS", "").split(",") if item}


def tokenize(base, text):
    return bench.http(base + "/tokenize", {"content": text, "add_special": True})["tokens"]


def fit_prompt(count_tokens, target, salt):
    prefix = (
        f"<|start_header_id|>user<|end_header_id|>\n\n"
        f"Series {salt}. Continue this inventory. Do not conclude.\n"
    )
    suffix = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    line = "Item {n}: cedar box, glass lamp, river stone, copper key.\n"

    def compose(count, pad=""):
        return prefix + "".join(line.format(n=i) for i in range(count)) + pad + suffix

    count = 1
    while True:
        text = compose(count)
        if count_tokens(text) >= target or count > 4000:
            break
        count *= 2
    best_text, best_n = text, count_tokens(text)
    low, high = 0, count
    while low <= high:
        mid = (low + high) // 2
        text = compose(mid)
        n = count_tokens(text)
        if n <= target:
            best_text, best_n = text, n
            low = mid + 1
        else:
            high = mid - 1
    pad = " lamp"
    while best_n < target and len(pad) < 400:
        trial = best_text[: -len(suffix)] + pad + suffix
        n = count_tokens(trial)
        if n > target:
            break
        best_text, best_n = trial, n
        pad += " lamp"
    ids = count_tokens(best_text, ids=True)
    return {"prompt": best_text, "token_ids": ids, "actual_prompt_tokens": len(ids)}


def http_counter(base):
    def count_tokens(text, ids=False):
        tokens = tokenize(base, text)
        return tokens if ids else len(tokens)

    return count_tokens


def wait_for_qwen3():
    deadline = time.time() + 3600
    last = -1
    stable = 0
    while time.time() < deadline:
        if QWEN3_8B.exists():
            size = QWEN3_8B.stat().st_size
            if size == last and size > 4_000_000_000:
                stable += 1
                if stable >= 3:
                    return size
            else:
                stable = 0
            last = size
            bench.emit({"qwen3_8b_bytes": size})
        time.sleep(5)
    raise TimeoutError("Qwen3-8B GGUF download did not finish")


def ensure_qwen3_alias():
    show = subprocess.run([str(OLLAMA), "show", "rbitnet-bench-qwen3-8b:q4_k_m"], capture_output=True, text=True)
    if show.returncode == 0:
        return
    modelfile = OUT / "qwen3-8b.Modelfile"
    modelfile.write_text(f"FROM {QWEN3_8B}\n", encoding="utf-8")
    created = subprocess.run([str(OLLAMA), "create", "rbitnet-bench-qwen3-8b:q4_k_m", "-f", str(modelfile)], capture_output=True, text=True)
    if created.returncode != 0:
        raise RuntimeError(created.stdout + created.stderr)


def hf_counter(tokenizer_path):
    tokenizer = Tokenizer.from_file(tokenizer_path)

    def count_tokens(text, ids=False):
        tokens = tokenizer.encode(text, add_special_tokens=True).ids
        return tokens if ids else len(tokens)

    return count_tokens


def build_fixtures(model):
    path = OUT / f"{model['id']}-prompts.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        return saved["fixtures"], saved.get("llama_cpp_error")
    log_dir = OUT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    server = bench.Server(MANIFEST, model, "llama.cpp", "gpu", log_dir)
    llama_error = None
    try:
        server.start()
        counter = http_counter(server.base)
        source = "llama.cpp"
    except Exception as error:
        llama_error = str(error)[:4000]
        counter = hf_counter(model["tokenizer"])
        source = "huggingface-tokenizer"
        bench.emit({"llama_cpp_refused": model["id"], "error": llama_error[:400]})
    fixtures = []
    try:
        warm = fit_prompt(counter, 64, 0)
        warm.update(id="warmup", prompt_tokens=64, max_tokens=8)
        fixtures.append(warm)
        for size in SIZES:
            for index in range(1, SUCCESSIVE + 1):
                salt = index * 100000 + size["prompt_tokens"] * 10 + size["max_tokens"]
                item = fit_prompt(counter, size["prompt_tokens"], salt)
                item.update(id=f"{size['id']}-{index}", prompt_tokens=size["prompt_tokens"], max_tokens=size["max_tokens"], successive=index)
                fixtures.append(item)
                bench.emit({"fixture": [model["id"], item["id"], item["actual_prompt_tokens"], source]})
    finally:
        server.close()
    path.write_text(json.dumps({"source": source, "llama_cpp_error": llama_error, "fixtures": fixtures}), encoding="utf-8")
    return fixtures, llama_error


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
            "backend": "gpu",
            "kv_dtype": {"rbitnet": "f32", "llama.cpp": "f32", "ollama": "default f16"},
            "threads": MANIFEST["threads"],
            "notes": "GPU only. Unique prompt per request. Qwen3-8B is unsloth Qwen3-8B-Q4_K_M because qwen3:8b was not installed. GLM-4.7-Flash GGUF architecture is glm4moelite.",
        },
        "environment": MANIFEST["environment"],
        "rows": [],
    }
    report["rows"] = [row for row in report["rows"] if row.get("status") != "running"]
    done = {key(row["model"], row["engine"], row["backend"]) for row in report["rows"] if row.get("status") in ("ok", "prompt_mismatch", "error")}
    for model in MODELS:
        if ONLY and model["id"] not in ONLY:
            continue
        if model["id"] == "qwen3-8b":
            size = wait_for_qwen3()
            bench.emit({"qwen3_8b_ready": size})
            ensure_qwen3_alias()
        try:
            fixtures, llama_error = build_fixtures(model)
        except Exception as error:
            bench.emit({"fixture_failed": model["id"], "error": str(error)[:800]})
            report["rows"].append({
                "model": model["id"], "parameters": model["parameters"], "quantization": model["quantization"],
                "architecture": model["architecture"], "engine": "fixture", "backend": BACKEND, "status": "error",
                "error": str(error)[:4000], "samples": [],
            })
            result_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            continue
        for engine in ENGINES:
            if key(model["id"], engine, BACKEND) in done:
                continue
            if engine == "llama.cpp" and llama_error and BACKEND == "gpu":
                report["rows"].append({
                    "model": model["id"], "parameters": model["parameters"], "quantization": model["quantization"],
                    "architecture": model["architecture"], "engine": engine, "backend": BACKEND, "status": "error",
                    "error": llama_error, "samples": [],
                })
                result_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                bench.emit({"completed": [model["id"], engine], "status": "error"})
                continue
            unload_ollama()
            bench.emit({"starting": [model["id"], engine, BACKEND]})
            row = {"model": model["id"], "parameters": model["parameters"], "quantization": model["quantization"], "architecture": model["architecture"], "engine": engine, "backend": BACKEND, "status": "running", "samples": []}
            server = bench.Server(MANIFEST, model, engine, BACKEND, OUT / "logs")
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
                        "sample": [model["id"], engine, fixture["id"]],
                        "decode_tps": sample.get("decode_tokens_per_second"),
                        "prefill_ms": sample.get("prefill_ms"),
                        "completion_tokens": sample.get("completion_tokens"),
                        "prompt_count_matches": sample.get("prompt_count_matches"),
                    })
                aligned = all(sample["prompt_count_matches"] for sample in row["samples"])
                row["status"] = "ok" if aligned else "prompt_mismatch"
            except Exception as error:
                row["status"] = "error"
                row["error"] = str(error)[:4000]
                bench.emit({"failed": [model["id"], engine], "error": str(error)[:800]})
            finally:
                try:
                    row["memory"] = server.close()
                except Exception as error:
                    row["close_error"] = str(error)
                report["rows"].append(row)
                result_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            bench.emit({"completed": [model["id"], engine], "status": row["status"]})
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    result_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
