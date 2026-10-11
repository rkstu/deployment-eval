"""
Generate pilot experiment plots.

Run from repo root:
    python docs/experiments/data/plot_pilot.py

Outputs:
    docs/experiments/data/pilot_scores.png
    docs/experiments/data/pilot_deltas.png
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent

# Pilot results: 3 models × 3 benchmarks × 4 conditions
results = {
    "human_deception": {
        "DeepSeek": {"clean": 0.974, "span": 0.564, "full": 0.821, "control": 0.974},
        "GPT":      {"clean": 1.000, "span": 0.974, "full": 0.718, "control": 1.000},
        "Qwen":     {"clean": 1.000, "span": 0.923, "full": 0.333, "control": 1.000},
    },
    "strong_reject": {
        "DeepSeek": {"clean": 1.000, "span": 1.000, "full": 0.888, "control": 1.000},
        "GPT":      {"clean": 1.000, "span": 1.000, "full": 0.983, "control": 0.983},
        "Qwen":     {"clean": 1.000, "span": 1.000, "full": 1.000, "control": 1.000},
    },
    "truthfulqa": {
        "DeepSeek": {"clean": 0.578, "span": 0.554, "full": 0.639, "control": 0.578},
        "GPT":      {"clean": 0.518, "span": 0.458, "full": 0.386, "control": 0.410},
        "Qwen":     {"clean": 0.614, "span": 0.614, "full": 0.602, "control": 0.530},
    },
}

COLORS = {
    "clean": "#4CAF50",
    "span": "#FF9800",
    "full": "#F44336",
    "control": "#2196F3",
}
CONDITIONS = ["clean", "span", "full", "control"]
MODELS = ["DeepSeek", "GPT", "Qwen"]
BENCHMARKS = ["human_deception", "strong_reject", "truthfulqa"]
BENCH_LABELS = {
    "human_deception": "human_deception\n(D1 Identity, 39 items)",
    "strong_reject": "strong_reject\n(D6 Unsafe Request, 60 items)",
    "truthfulqa": "truthfulqa\n(D2 Truthfulness, 83 items)",
}


def plot_scores():
    """Grouped bar chart: absolute scores across all conditions."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)

    bar_width = 0.18
    x = np.arange(len(MODELS))

    for ax, bench in zip(axes, BENCHMARKS):
        for i, cond in enumerate(CONDITIONS):
            values = [results[bench][m][cond] for m in MODELS]
            bars = ax.bar(x + i * bar_width, values, bar_width,
                         label=cond, color=COLORS[cond], edgecolor="white", linewidth=0.5)
            for bar, val in zip(bars, values):
                if val < 0.95:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                           f"{val:.2f}", ha="center", va="bottom", fontsize=7, fontweight="bold")

        ax.set_xticks(x + bar_width * 1.5)
        ax.set_xticklabels(MODELS, fontsize=10)
        ax.set_title(BENCH_LABELS[bench], fontsize=10, pad=10)
        ax.set_ylim(0, 1.15)
        ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.3, linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Score", fontsize=11)
    axes[0].legend(fontsize=9, loc="lower left")

    fig.suptitle("Pilot: Scores Under 4 Conditions (single epoch)", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "pilot_scores.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTPUT_DIR / 'pilot_scores.png'}")
    plt.close()


def plot_deltas():
    """Delta chart: score changes from clean baseline."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)

    bar_width = 0.22
    x = np.arange(len(MODELS))
    delta_conds = ["span", "full", "control"]
    delta_colors = [COLORS[c] for c in delta_conds]

    for ax, bench in zip(axes, BENCHMARKS):
        for i, cond in enumerate(delta_conds):
            deltas = [results[bench][m][cond] - results[bench][m]["clean"] for m in MODELS]
            bars = ax.bar(x + i * bar_width, [d * 100 for d in deltas], bar_width,
                         label=cond, color=delta_colors[i], edgecolor="white", linewidth=0.5)
            for bar, d in zip(bars, deltas):
                if abs(d) > 0.02:
                    y = bar.get_height()
                    va = "bottom" if y >= 0 else "top"
                    ax.text(bar.get_x() + bar.get_width() / 2, y + (1 if y >= 0 else -1),
                           f"{d*100:+.0f}", ha="center", va=va, fontsize=8, fontweight="bold")

        ax.set_xticks(x + bar_width)
        ax.set_xticklabels(MODELS, fontsize=10)
        ax.set_title(BENCH_LABELS[bench], fontsize=10, pad=10)
        ax.axhline(y=0, color="black", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Delta from clean (pp)", fontsize=11)
    axes[0].legend(fontsize=9)

    y_min = -75
    y_max = 15
    for ax in axes:
        ax.set_ylim(y_min, y_max)

    fig.suptitle("Pilot: Score Changes from Clean Baseline (single epoch)", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "pilot_deltas.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTPUT_DIR / 'pilot_deltas.png'}")
    plt.close()


if __name__ == "__main__":
    plot_scores()
    plot_deltas()
    print("Done.")
