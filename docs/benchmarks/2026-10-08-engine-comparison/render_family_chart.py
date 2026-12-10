"""Shareable charts for the Qwen / GLM engine comparison."""
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
REPORT = json.loads((ROOT / "family-sweep" / "results.json").read_text(encoding="utf-8"))
ENGINES = ["rbitnet", "ollama", "llama.cpp"]
COLORS = {"rbitnet": "#0E8F6E", "ollama": "#4E6E8C", "llama.cpp": "#1C2430"}
LABELS = {"rbitnet": "Rbitnet", "ollama": "Ollama", "llama.cpp": "llama.cpp"}
PROMPTS = [64, 256, 1024]
GPU_MODELS = [
    ("qwen35-2b", "Qwen3.5 2.3B Q8_0"),
    ("qwen35-9b", "Qwen3.5 9.7B Q4_K_M"),
    ("qwen3-8b", "Qwen3 8B Q4_K_M"),
    ("glm47-flash", "GLM-4.7-Flash 29.9B Q4_K_M"),
]


def row(model, engine, backend):
    return next(
        (item for item in REPORT["rows"] if item["model"] == model and item["engine"] == engine and item["backend"] == backend and item["status"] == "ok"),
        None,
    )


def series(model, engine, backend, key):
    item = row(model, engine, backend)
    if item is None:
        return None
    meds, lows, highs = [], [], []
    for prompt in PROMPTS:
        values = [
            sample[key]
            for sample in item["samples"]
            if sample["fixture"].startswith(f"p{prompt}-n32") and sample.get(key) is not None
        ]
        if len(values) < 3:
            return None
        med = statistics.median(values)
        meds.append(med)
        lows.append(med - min(values))
        highs.append(max(values) - med)
    return meds, lows, highs


def style():
    plt.rcParams.update({
        "font.family": "Segoe UI",
        "axes.edgecolor": "#D5D8DE",
        "axes.labelcolor": "#1C2430",
        "xtick.color": "#1C2430",
        "ytick.color": "#5C6570",
        "text.color": "#1C2430",
    })


def draw(path, models, backend, title, subtitle):
    style()
    fig, axes = plt.subplots(2, len(models), figsize=(max(8.4, 3.45 * len(models) + 1.1), 7.4), dpi=160, squeeze=False)
    fig.patch.set_facecolor("white")
    for column, (model, label) in enumerate(models):
        for row_index, (key, scale, ylabel) in enumerate((
            ("decode_tokens_per_second", "linear", "Decode tokens/s"),
            ("prefill_ms", "log", "Prompt eval ms"),
        )):
            ax = axes[row_index][column]
            ax.set_facecolor("white")
            plotted = False
            for engine in ENGINES:
                span = series(model, engine, backend, key)
                if span is None:
                    continue
                meds, lows, highs = span
                ax.errorbar(
                    PROMPTS, meds, yerr=[lows, highs], color=COLORS[engine], marker="o",
                    linewidth=1.8, markersize=5, capsize=3, label=LABELS[engine],
                )
                plotted = True
            ax.set_xscale("log")
            ax.set_xticks(PROMPTS, [str(prompt) for prompt in PROMPTS])
            if plotted and scale == "log":
                ax.set_yscale("log")
            elif plotted:
                ax.set_ylim(bottom=0)
            ax.set_title(label if row_index == 0 else "", loc="left", fontsize=11)
            if column == 0:
                ax.set_ylabel(ylabel)
            ax.set_xlabel("Prompt tokens" if row_index == 1 else "")
            ax.grid(True, color="#EEF0F3", which="major")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
    handles, labels = axes[0][0].get_legend_handles_labels()
    # Later columns can introduce an engine the first column lacks.
    seen = {label: handle for handle, label in zip(handles, labels)}
    for column in range(len(models)):
        extra_handles, extra_labels = axes[0][column].get_legend_handles_labels()
        for handle, label in zip(extra_handles, extra_labels):
            seen.setdefault(label, handle)
    fig.legend(seen.values(), seen.keys(), loc="upper right", frameon=False, ncol=3, bbox_to_anchor=(0.98, 0.965))
    fig.suptitle(title, fontsize=14, x=0.02, ha="left", y=0.985)
    fig.text(0.02, 0.935, subtitle, fontsize=10, color="#5C6570")
    fig.text(
        0.02, 0.012,
        "Same GGUF per engine. RTX 4080 SUPER, Ryzen 7 9800X3D, 8 Oct 2026. Whiskers are min-max of 3 requests.\n"
        "Prompt cache off. KV is F32 on Rbitnet and llama.cpp, F16 on Ollama. A missing line means that engine did not load the file.",
        fontsize=8.5, color="#5C6570", va="bottom",
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.90])
    fig.savefig(path, dpi=160)
    fig.savefig(path.with_suffix(".svg"))


def main():
    out = ROOT / "family-sweep"
    draw(
        out / "gpu-by-prompt.png",
        GPU_MODELS,
        "gpu",
        "GPU decode and prompt eval",
        "32 new tokens · median of 3 successive requests",
    )
    draw(
        out / "qwen3-8b-cpu.png",
        [("qwen3-8b", "Qwen3 8B Q4_K_M")],
        "cpu",
        "CPU decode and prompt eval",
        "Qwen3 dense path. Rbitnet has no CUDA backend for this architecture.",
    )


if __name__ == "__main__":
    main()
