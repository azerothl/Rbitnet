"""Run from the root of the measured Rbitnet checkout. Uses local files only."""

from pathlib import Path
import argparse, os, shutil, socket, statistics, subprocess, sys, time

sys.path.insert(0, str(Path.cwd() / "scripts"))
from benchmark_engines import Server, http, save_report
import requests, psutil
from tokenizers import Tokenizer

if not __debug__:
    raise RuntimeError("Run without -O so that all validation checks are active.")
ap = argparse.ArgumentParser()
ap.add_argument("--prime", action="store_true")
ap.add_argument("--gguf", type=Path, required=True)
ap.add_argument("--tokenizer", type=Path, required=True)
ap.add_argument("--dll", type=Path, required=True)
ap.add_argument("--llama", type=Path, required=True)
ap.add_argument("--ollama-models", type=Path, required=True)
ap.add_argument(
    "--modes",
    nargs="+",
    default=["baseline", "combined", "reuse", "combined", "baseline", "llama.cpp", "ollama"],
)
ap.add_argument("--repeat", type=int, default=3)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--length", type=int, default=512, choices=[512])
args = ap.parse_args()
if args.repeat < 1:
    ap.error("--repeat must be positive")
args.out.mkdir(exist_ok=False, parents=True)
rb = Path("target/release/rbitnet-server.exe").resolve()
model = dict(
    id="gpt-oss-20b",
    gguf=str(args.gguf),
    tokenizer=str(args.tokenizer),
    ollama="rbitnet-bench-gpt-oss-20b:q4_k_m",
)
tok = Tokenizer.from_file(str(args.tokenizer))


def fixture(case):
    prefix = (
        "<|start|>system<|message|>You are a helpful assistant. Use the reference notes below.\n"
    )
    suffix = f"<|end|><|start|>user<|message|>Case {case}. Write a detailed story of at least 300 words about a robot exploring a forest. Start the story immediately.<|end|><|start|>assistant<|channel|>final<|message|>"
    words = "The city has gardens, museums, rivers, a library and a busy railway station. The forest grows on the hill near the sea. "
    notes = words * (args.length // 20 + 3)
    n = args.length - len(tok.encode(prefix + suffix).ids) - 2
    for _ in range(10):
        prompt = prefix + tok.decode(tok.encode(notes).ids[:n]) + suffix
        ids = tok.encode(prompt).ids
        if len(ids) == args.length:
            return dict(prompt=prompt, token_ids=ids)
        n += args.length - len(ids)
    raise RuntimeError("prompt calibration")


fixtures = [fixture(i) for i in range(args.repeat + 1)]
save_report(args.out / "inputs.json", fixtures)


def gpu():
    return [
        int(x)
        for x in subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).split(",")
    ]


def idle():
    quiet = 0
    for i in range(120):
        mem, util = gpu()
        cpu = psutil.cpu_percent(interval=0.5)
        quiet = quiet + 1 if mem < 3200 and util < 32 and cpu < 45 else 0
        if quiet >= 3:
            return [mem, util]
        time.sleep(1)
    raise RuntimeError("GPU busy")


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# Previous combined dispatch and exact tiled prefill use the same setup.
tiled = {f"tile{n}": n for n in (32, 128, 256, 512)}


def measure(mode, idx):
    capacity = tiled.get(mode, 32)
    target = args.out / f"{idx}-{mode}"
    target.mkdir(exist_ok=True)
    engine = mode if mode in ["llama.cpp", "ollama"] else "rbitnet"
    config = dict(context=2048, threads=16, port=port())
    address = "127.0.0.1:" + str(config["port"])
    config["ollama_url"] = "http://" + address
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RBITNET_", "OLLAMA_"))}
    if engine == "rbitnet":
        cmd = [str(rb)]
        env.update(
            RBITNET_MODEL=model["gguf"],
            RBITNET_TOKENIZER=model["tokenizer"],
            RBITNET_BACKEND="cuda",
            RBITNET_CHAT_TEMPLATE="{user}",
            RBITNET_CHAT_FORMAT="raw",
            RBITNET_BIND=address,
            RAYON_NUM_THREADS="16",
            RBITNET_CUDA_QUANT_LIB=str(args.dll),
            RBITNET_MAX_SEQ="2048",
            RBITNET_CUDA_DEVICE_BUDGET_MB="12288",
            RBITNET_CUDA_DEVICE_MARGIN_MB="256",
            RBITNET_MAX_CONCURRENT="1",
            RBITNET_PREFIX_KV="0",
            RBITNET_MOE_CACHE_MB="0",
            RBITNET_MOE_EXECUTION="cache",
            RBITNET_CUDA_GPT_FULL="1",
            RBITNET_REQUIRE_GPT_FULL="1",
            RBITNET_CUDA_GPT_FULL_GRAPH="1",
            RBITNET_CUDA_GPT_SEGMENTED="0",
            RBITNET_CUDA_SPLIT_KV="1",
            RBITNET_CUDA_GPT_PREFILL="1",
            RBITNET_REQUIRE_GPT_PREFILL="1",
            RBITNET_CUDA_GPT_PREFILL_TOKENS=str(capacity),
            RBITNET_CUDA_ORDERED_TILE="1" if mode in tiled else "0",
            RBITNET_CUDA_GPT_PREFILL_TILE="0",
            RBITNET_CUDA_MOE_REUSE="1" if mode in ("reuse", "combined") else "0",
            RBITNET_CUDA_ORDERED_REUSE="1" if mode in ("dense", "combined") else "0",
        )
        health = "/ready"
    elif engine == "llama.cpp":
        cmd = [
            str(args.llama),
            "-m",
            model["gguf"],
            "-ngl",
            "999",
            "-c",
            "2048",
            "-np",
            "1",
            "--host",
            "127.0.0.1",
            "--port",
            str(config["port"]),
            "-ctk",
            "f32",
            "-ctv",
            "f32",
            "--no-warmup",
        ]
        health = "/health"
    else:
        cmd = [shutil.which("ollama"), "serve"]
        env.update(
            OLLAMA_HOST=address,
            OLLAMA_MODELS=str(args.ollama_models),
            OLLAMA_NO_CLOUD="1",
            OLLAMA_NUM_PARALLEL="1",
        )
        health = "/api/version"
    print("Waiting for GPU", mode, flush=True)
    before = idle()
    server = Server(config, model, engine, "gpu", target)
    report = dict(
        mode=mode,
        command=cmd,
        env={k: v for k, v in env.items() if k.startswith(("RBITNET_", "OLLAMA_"))},
        gpu=before,
        rows=[],
    )
    with (target / "server.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        server.memory.pid = proc.pid
        server.memory.thread.start()
        try:
            for i in range(300):
                if proc.poll() is not None:
                    raise RuntimeError("server failed " + str(target))
                try:
                    res = requests.get(server.base + health, timeout=1)
                    if res.ok:
                        report["health"] = res.text[:300]
                        break
                    if "LoadFailed" in res.text:
                        raise RuntimeError(res.text)
                except requests.RequestException:
                    pass
                time.sleep(0.25)
            else:
                raise RuntimeError("readiness timeout")
            if engine == "ollama":
                assert not http(server.base + "/api/ps")["models"]
                assert model["ollama"] in [
                    m["name"] for m in http(server.base + "/api/tags")["models"]
                ]
                server.owns_ollama_model = True
            if engine == "llama.cpp":
                for sample in fixtures:
                    assert (
                        http(
                            server.base + "/tokenize",
                            dict(content=sample["prompt"], add_special=True, parse_special=True),
                        )["tokens"]
                        == sample["token_ids"]
                    )
            for i, sample in enumerate(fixtures):
                if engine == "ollama":
                    server.unload_and_preload()
                    if args.prime:
                        alternate = "!" + " warm" * (args.length - 1)
                        alt_ids = tok.encode(alternate).ids
                        assert len(alt_ids) == args.length and alt_ids[0] != sample["token_ids"][0]
                        warm = server.request(dict(prompt=alternate, token_ids=alt_ids), 8)
                        assert warm["prompt_count_matches"]
                        report.setdefault("primes", []).append(warm)
                counters = server.metrics() if engine == "rbitnet" else {}
                psutil.cpu_percent()
                row = server.request(sample, 64)
                row["cpu_pct"] = psutil.cpu_percent()
                row["gpu"] = gpu()
                row["clock_mhz"] = int(
                    subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
                        text=True,
                    )
                )
                if counters:
                    after = server.metrics()
                    row["blocks"] = (
                        after["rbitnet_core_gpu_prefill_blocks_total"]
                        - counters["rbitnet_core_gpu_prefill_blocks_total"]
                    )
                    row["full_tokens"] = (
                        after["rbitnet_core_gpu_gpt_full_tokens_total"]
                        - counters["rbitnet_core_gpu_gpt_full_tokens_total"]
                    )
                print(
                    mode,
                    i,
                    row["prompt_tokens"],
                    row["completion_tokens"],
                    row["prefill_ms"],
                    round(row["decode_tokens_per_second"], 2),
                    round(row["wall_ms"], 2),
                    row["gpu"],
                    flush=True,
                )
                report["rows"].append(row)
                save_report(target / "samples.json", report)
                if counters:
                    assert row["blocks"] == args.length // capacity
                    assert row["full_tokens"] == args.length + 63
                assert (
                    row["completion_tokens"] == 64
                    and row["prompt_count_matches"]
                    and row["prefill_ms"] > 0
                    and row["text"]
                )
                if engine == "ollama":
                    assert row["cached_prompt_tokens"] == 0
                if engine == "llama.cpp":
                    assert (
                        row["raw_timing"]["prompt_n"] == args.length
                        and row["raw_timing"]["cache_n"] == 0
                    )
                assert row["gpu"][0] < 15200, "GPU contention"
            report["medians"] = {
                k: statistics.median(r[k] for r in report["rows"][1:])
                for k in ("prefill_ms", "decode_tokens_per_second", "wall_ms")
            }
        finally:
            try:
                report["memory"] = server.close()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=20)
    assert report["memory"]["gpu_global_peak_mib"] < 15200, "GPU contention"
    return report


reference = None
for idx, mode in enumerate(args.modes):
    assert mode in tiled or mode in ("baseline", "reuse", "dense", "combined", "llama.cpp", "ollama")
    row = measure(mode, idx)
    if mode in tiled or mode in ("baseline", "combined", "reuse", "dense"):
        outputs = [sample["text"] for sample in row["rows"]]
        if reference is None:
            reference = outputs
        if reference != outputs:
            raise RuntimeError("Rbitnet output mismatch")
    save_report(args.out / f"{idx}-{mode}" / "verified.json", row)
    print(mode, row["medians"], flush=True)
