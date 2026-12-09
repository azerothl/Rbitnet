"""BitNet b1.58 2B ternary comparison.

There is no BitNet 1B GGUF in the curated catalog. This measures the Microsoft
ternary 2B export, the same file for every engine.
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("RBITNET_WORKSPACE", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_engines as bench  # noqa: E402
import family_sweep as fam  # noqa: E402

OUT = Path(__file__).resolve().parent / "bitnet-sweep"
MANIFEST = json.loads((Path(__file__).resolve().parent / "manifest.json").read_text(encoding="utf-8"))
MANIFEST["context"] = 2048
MANIFEST["startup_timeout"] = 600
MANIFEST.pop("ollama_pid", None)

MODEL = {
    "id": "bitnet-b158-2b-tq2",
    "architecture": "bitnet",
    "gguf": os.environ.get("BITNET_TQ2_GGUF", ""),
    "tokenizer": os.environ.get("BITNET_TOKENIZER", str(ROOT / "models" / "bitnet-b158-2b" / "tokenizer.json")),
    "ollama": "rbitnet-bench-bitnet-b158-2b:tq2_0",
    "quantization": "TQ2_0",
    "parameters": "2.4B",
}
LONG_PROMPTS = [128, 384, 640, 896, 1152, 1408, 1664, 1920]
SIZES = fam.SIZES
SUCCESSIVE = 3
ENGINES = ["llama.cpp", "ollama", "rbitnet"]
BACKENDS = ["cpu", "gpu"]


def build_fixtures():
    path = OUT / f"{MODEL['id']}-prompts.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        return saved["fixtures"], saved.get("llama_cpp_error")
    log_dir = OUT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    server = bench.Server(MANIFEST, MODEL, "llama.cpp", "cpu", log_dir)
    llama_error = None
    try:
        server.start()
        counter = fam.http_counter(server.base)
        source = "llama.cpp"
    except Exception as error:
        llama_error = str(error)[:4000]
        counter = fam.hf_counter(MODEL["tokenizer"])
        source = "huggingface-tokenizer"
        bench.emit({"llama_cpp_refused": MODEL["id"], "error": llama_error[:400]})
    fixtures = []
    try:
        warm = fam.fit_prompt(counter, 64, 0)
        warm.update(id="warmup", prompt_tokens=64, max_tokens=8)
        fixtures.append(warm)
        for size in SIZES:
            for index in range(1, SUCCESSIVE + 1):
                salt = index * 100000 + size["prompt_tokens"] * 10 + size["max_tokens"]
                item = fam.fit_prompt(counter, size["prompt_tokens"], salt)
                item.update(
                    id=f"{size['id']}-{index}",
                    prompt_tokens=size["prompt_tokens"],
                    max_tokens=size["max_tokens"],
                    successive=index,
                )
                fixtures.append(item)
                bench.emit({"fixture": [MODEL["id"], item["id"], item["actual_prompt_tokens"], source]})
        for turn, target in enumerate(LONG_PROMPTS, start=1):
            item = fam.fit_prompt(counter, target, 900000 + turn)
            item.update(id=f"long-{turn}", prompt_tokens=target, max_tokens=32, successive=turn)
            fixtures.append(item)
            bench.emit({"fixture": [MODEL["id"], item["id"], item["actual_prompt_tokens"], source]})
    finally:
        server.close()
    path.write_text(json.dumps({"source": source, "llama_cpp_error": llama_error, "fixtures": fixtures}), encoding="utf-8")
    return fixtures, llama_error


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    gguf = Path(MODEL["gguf"])
    if not gguf.exists() or gguf.stat().st_size < 1_000_000_000:
        raise SystemExit(f"missing GGUF {gguf}")
    show = __import__("subprocess").run(
        [str(fam.OLLAMA), "show", MODEL["ollama"]],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    ollama_error = None
    if show.returncode != 0:
        modelfile = OUT / "bitnet.Modelfile"
        modelfile.write_text(f"FROM {gguf}\n", encoding="utf-8")
        created = __import__("subprocess").run(
            [str(fam.OLLAMA), "create", MODEL["ollama"], "-f", str(modelfile)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if created.returncode != 0:
            ollama_error = (created.stdout + created.stderr)[-2000:]
            bench.emit({"ollama_create_failed": ollama_error[-400:]})
    result_path = OUT / "results-tq2.json"
    report = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol": {
            "model": "Synapticode/bitnet-b1.58-2B-4T-tq2_0-gguf bitnet-2b4t-tq2_0.gguf",
            "note": "No BitNet 1B GGUF is in the curated catalog. The official microsoft/bitnet-b1.58-2B-4T-gguf file is architecture bitnet-b1.58 with ggml type 36 and is refused by llama.cpp, Ollama, and Rbitnet (see results-i2s.json). This file is the same 2.4B ternary model repacked as architecture bitnet and TQ2_0. Rbitnet has no ffn_sub_norm op, so a successful request measures speed, not logit parity. Long turns keep the model loaded and grow the prompt from 128 to 1920 tokens.",
            "successive_requests": SUCCESSIVE,
            "sizes": SIZES,
            "temperature": 0,
            "cache_prompt": False,
            "context": 2048,
        },
        "environment": MANIFEST["environment"],
        "rows": [],
    }
    fixtures, llama_error = build_fixtures()
    for backend in BACKENDS:
        for engine in ENGINES:
            if engine == "ollama" and ollama_error:
                report["rows"].append({
                    "model": MODEL["id"], "engine": engine, "backend": backend, "status": "error",
                    "error": ollama_error, "samples": [],
                })
                result_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                continue
            if engine == "llama.cpp" and llama_error and backend == "cpu":
                report["rows"].append({
                    "model": MODEL["id"], "engine": engine, "backend": backend, "status": "error",
                    "error": llama_error, "samples": [],
                })
                result_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                continue
            fam.unload_ollama()
            bench.emit({"starting": [MODEL["id"], engine, backend]})
            row = {
                "model": MODEL["id"], "parameters": MODEL["parameters"], "quantization": MODEL["quantization"],
                "architecture": MODEL["architecture"], "engine": engine, "backend": backend,
                "status": "running", "samples": [],
            }
            server = bench.Server(MANIFEST, MODEL, engine, backend, OUT / "logs")
            try:
                server.start()
                warmup = next(item for item in fixtures if item["id"] == "warmup")
                server.request(warmup, warmup["max_tokens"])
                for fixture in fixtures:
                    if fixture["id"] == "warmup" or str(fixture["id"]).startswith("long-"):
                        continue
                    sample = server.request(fixture, fixture["max_tokens"])
                    sample["fixture"] = fixture["id"]
                    sample["requested_prompt_tokens"] = fixture["prompt_tokens"]
                    sample["requested_max_tokens"] = fixture["max_tokens"]
                    sample["successive"] = fixture["successive"]
                    row["samples"].append(sample)
                    bench.emit({
                        "sample": [engine, backend, fixture["id"]],
                        "decode_tps": sample.get("decode_tokens_per_second"),
                        "prefill_ms": sample.get("prefill_ms"),
                        "completion_tokens": sample.get("completion_tokens"),
                        "prompt_count_matches": sample.get("prompt_count_matches"),
                    })
                row["status"] = "ok" if row["samples"] and all(sample["prompt_count_matches"] for sample in row["samples"]) else "prompt_mismatch"
                if row["status"] == "ok":
                    row["long_conversation"] = []
                    for fixture in fixtures:
                        if not str(fixture["id"]).startswith("long-"):
                            continue
                        sample = server.request(fixture, fixture["max_tokens"])
                        sample["fixture"] = fixture["id"]
                        sample["requested_prompt_tokens"] = fixture["prompt_tokens"]
                        sample["requested_max_tokens"] = fixture["max_tokens"]
                        row["long_conversation"].append(sample)
                        bench.emit({
                            "long": [engine, backend, fixture["id"]],
                            "decode_tps": sample.get("decode_tokens_per_second"),
                            "prefill_ms": sample.get("prefill_ms"),
                            "prompt_tokens": sample.get("prompt_tokens"),
                            "prompt_count_matches": sample.get("prompt_count_matches"),
                        })
                        if (sample.get("prefill_ms") or 0) > 180000:
                            row["long_stopped"] = "prefill exceeded 180s"
                            break
            except Exception as error:
                row["status"] = "error"
                row["error"] = str(error)[:4000]
                bench.emit({"failed": [engine, backend], "error": str(error)[:800]})
            finally:
                try:
                    row["memory"] = server.close()
                except Exception as error:
                    row["close_error"] = str(error)
                report["rows"].append(row)
                result_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            bench.emit({"completed": [engine, backend], "status": row["status"]})
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    result_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
