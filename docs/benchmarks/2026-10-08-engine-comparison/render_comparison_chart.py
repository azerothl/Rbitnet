"""Render the shareable Llama 3.2 1B engine chart from results.json."""
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
ORDER = ["rbitnet", "ollama", "llama.cpp"]
COLORS = {"rbitnet": "#0E8F6E", "ollama": "#4E6E8C", "llama.cpp": "#1C2430"}
LABELS = {"rbitnet": "Rbitnet", "ollama": "Ollama", "llama.cpp": "llama.cpp"}


def main():
    report = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))

    def samples(engine, backend, key):
        row = next(item for item in report["rows"] if item["engine"] == engine and item["backend"] == backend)
        return [sample[key] for sample in row["samples"]]

    plt.rcParams.update({
        "font.family": "Segoe UI",
        "axes.edgecolor": "#D5D8DE",
        "axes.labelcolor": "#1C2430",
        "xtick.color": "#1C2430",
        "ytick.color": "#5C6570",
        "text.color": "#1C2430",
    })
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.4), dpi=160)
    fig.patch.set_facecolor("white")
    panels = [
        (axes[0, 0], "gpu", "decode_tokens_per_second", "GPU decode", "Tokens / second"),
        (axes[0, 1], "cpu", "decode_tokens_per_second", "CPU decode", "Tokens / second"),
        (axes[1, 0], "gpu", "prefill_ms", "GPU prompt eval", "Milliseconds"),
        (axes[1, 1], "cpu", "prefill_ms", "CPU prompt eval", "Milliseconds"),
    ]
    for ax, backend, key, title, ylabel in panels:
        ax.set_facecolor("white")
        meds, lows, highs = [], [], []
        for engine in ORDER:
            values = samples(engine, backend, key)
            med = statistics.median(values)
            meds.append(med)
            lows.append(med - min(values))
            highs.append(max(values) - med)
        xs = list(range(len(ORDER)))
        ax.bar(xs, meds, color=[COLORS[engine] for engine in ORDER], width=0.72, zorder=3)
        ax.errorbar(xs, meds, yerr=[lows, highs], fmt="none", ecolor="#1C2430", elinewidth=1, capsize=4, zorder=4)
        top = max(med + high for med, high in zip(meds, highs))
        ax.set_ylim(0, top * 1.22)
        for x, med in zip(xs, meds):
            text = f"{med:.0f}" if med >= 100 else f"{med:.1f}"
            ax.text(x, med + top * 0.03, text, ha="center", va="bottom", fontsize=10)
        ax.set_title(title, loc="left", pad=8)
        ax.set_ylabel(ylabel)
        ax.set_xticks(xs, [LABELS[engine] for engine in ORDER])
        ax.grid(axis="y", color="#EEF0F3", zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Llama 3.2 1B Instruct Q4_K_M  ·  same GGUF", fontsize=16, x=0.02, ha="left")
    fig.text(0.02, 0.935, "Rbitnet 289fb78   ·   Ollama 0.40.1   ·   llama.cpp b11429 CUDA 12.4", fontsize=10, color="#5C6570")
    caption = (
        "RTX 4080 SUPER · Ryzen 7 9800X3D · 8 Oct 2026 · median of 3 greedy requests, whiskers min-max.\n"
        "36 prompt tokens, 32 generated tokens, one request at a time. Prompt time is each engine counter. "
        "KV is F32 on Rbitnet and llama.cpp, F16 on Ollama."
    )
    fig.text(0.02, 0.012, caption, fontsize=8.5, color="#5C6570", va="bottom")
    fig.tight_layout(rect=[0, 0.07, 1, 0.90])
    fig.savefig(ROOT / "comparison.png", dpi=160)
    fig.savefig(ROOT / "comparison.svg")


if __name__ == "__main__":
    main()
