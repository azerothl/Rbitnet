"""Chart the successive multi-size sweep. Prefill uses the cold 32-token generations."""
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
REPORT = json.loads((ROOT / "size-sweep" / "results.json").read_text(encoding="utf-8"))
ENGINES = ["rbitnet", "ollama", "llama.cpp"]
COLORS = {"rbitnet": "#0E8F6E", "ollama": "#4E6E8C", "llama.cpp": "#1C2430"}
LABELS = {"rbitnet": "Rbitnet", "ollama": "Ollama", "llama.cpp": "llama.cpp"}
MODELS = [
    ("tinyllama-1.1b", "TinyLlama 1.1B Q4_0"),
    ("llama32-1b", "Llama 3.2 1B Q4_K_M"),
    ("llama32-3b", "Llama 3.2 3B Q4_K_M"),
    ("llama31-8b", "Llama 3.1 8B Q4_K_M"),
]
PROMPTS = [64, 256, 1024]


def samples(model, engine, backend, size):
    row = next(item for item in REPORT["rows"] if item["model"] == model and item["engine"] == engine and item["backend"] == backend)
    return [sample for sample in row["samples"] if sample["fixture"].startswith(size + "-")]


def median_span(values):
    return statistics.median(values), min(values), max(values)


def series(model, engine, backend, key):
    meds, lows, highs = [], [], []
    for prompt in PROMPTS:
        values = [sample[key] for sample in samples(model, engine, backend, f"p{prompt}-n32")]
        med, lo, hi = median_span(values)
        meds.append(med)
        lows.append(med - lo)
        highs.append(hi - med)
    return meds, lows, highs


def draw(path, models, backends_title):
    plt.rcParams.update({
        "font.family": "Segoe UI",
        "axes.edgecolor": "#D5D8DE",
        "axes.labelcolor": "#1C2430",
        "xtick.color": "#1C2430",
        "ytick.color": "#5C6570",
        "text.color": "#1C2430",
    })
    fig, axes = plt.subplots(2, len(models), figsize=(3.35 * len(models) + 1.2, 7.6), dpi=160, squeeze=False)
    fig.patch.set_facecolor("white")
    backend = "gpu" if "GPU" in backends_title else "cpu"
    for column, (model, title) in enumerate(models):
        for row_index, (key, scale, ylabel) in enumerate((
            ("decode_tokens_per_second", "linear", "Decode tokens/s"),
            ("prefill_ms", "log", "Prompt eval ms"),
        )):
            ax = axes[row_index][column]
            ax.set_facecolor("white")
            for engine in ENGINES:
                meds, lows, highs = series(model, engine, backend, key)
                ax.errorbar(
                    PROMPTS, meds, yerr=[lows, highs], color=COLORS[engine], marker="o",
                    linewidth=1.8, markersize=5, capsize=3, label=LABELS[engine],
                )
            ax.set_xscale("log")
            ax.set_xticks(PROMPTS, [str(prompt) for prompt in PROMPTS])
            ax.set_yscale(scale)
            ax.set_title(title if row_index == 0 else "", loc="left", fontsize=11)
            if column == 0:
                ax.set_ylabel(ylabel)
            ax.set_xlabel("Prompt tokens" if row_index == 1 else "")
            ax.grid(True, color="#EEF0F3", which="major")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, ncol=3, bbox_to_anchor=(0.98, 0.965))
    fig.suptitle(backends_title, fontsize=14, x=0.02, ha="left", y=0.985)
    fig.text(0.02, 0.935, "32 new tokens · median of 3 successive requests", fontsize=10, color="#5C6570")
    fig.text(
        0.02, 0.012,
        "Same GGUF per model. RTX 4080 SUPER, Ryzen 7 9800X3D, 8 Oct 2026. Whiskers are min-max.\n"
        "Prompt cache off. KV is F32 on Rbitnet and llama.cpp, F16 on Ollama. Prompt-eval axis is logarithmic.",
        fontsize=8.5, color="#5C6570", va="bottom",
    )
    fig.tight_layout(rect=[0, 0.07, 1, 0.90])
    fig.savefig(path, dpi=160)
    fig.savefig(path.with_suffix(".svg"))


def main():
    draw(ROOT / "size-sweep" / "gpu-by-prompt.png", MODELS, "GPU decode and prompt eval")
    cpu_models = [item for item in MODELS if item[0] in ("tinyllama-1.1b", "llama32-1b")]
    draw(ROOT / "size-sweep" / "cpu-by-prompt.png", cpu_models, "CPU decode and prompt eval")


if __name__ == "__main__":
    main()
