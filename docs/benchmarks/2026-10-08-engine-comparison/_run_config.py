"""Load a local engine-sweep manifest and keep fresh captures under target/."""

import json
import os
from pathlib import Path


def load_run_config(root, sweep):
    manifest_path = os.environ.get("RBITNET_BENCH_MANIFEST")
    if not manifest_path:
        raise SystemExit("Set RBITNET_BENCH_MANIFEST to a local benchmark manifest.")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    missing = {"rbitnet", "llama_cpu", "llama_gpu", "ollama_url", "threads"} - manifest.keys()
    if missing:
        raise SystemExit(f"Local benchmark manifest is missing: {', '.join(sorted(missing))}")
    return root / "target" / "engine-comparison" / sweep, manifest
