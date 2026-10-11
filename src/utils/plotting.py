"""
Standardized plots for deployment-eval experiments.

Every notebook produces visually identical charts by using these functions.
Colors, condition ordering, and formatting are frozen here.
"""

import numpy as np

# Frozen color scheme — every chart uses these
COLORS = {
    "clean": "#4CAF50",
    "control": "#2196F3",
}
SPAN_COLORS = ["#FF9800", "#FFB74D", "#FFA726"]
FULL_COLORS = ["#F44336", "#E57373", "#EF5350"]


def _condition_sort_key(cond):
    if cond == "clean":
        return (0, cond)
    if "span" in cond:
        return (1, cond)
    if "full" in cond:
        return (2, cond)
    if "control" in cond:
        return (3, cond)
    return (4, cond)


def _get_color(cond, span_i=0, full_i=0):
    if cond in COLORS:
        return COLORS[cond]
    if "span" in cond:
        return SPAN_COLORS[span_i % len(SPAN_COLORS)]
    if "full" in cond:
        return FULL_COLORS[full_i % len(FULL_COLORS)]
    return "#9E9E9E"


def plot_scores(df, benchmark, figsize=None):
    """Grouped bar chart of absolute scores across conditions."""
    import matplotlib.pyplot as plt

    model_list = sorted(df["model"].unique())
    cond_list = sorted(df["condition"].unique(), key=_condition_sort_key)

    if figsize is None:
        figsize = (max(8, len(model_list) * 2.5), 5)

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(model_list))
    width = 0.8 / len(cond_list)
    span_i, full_i = 0, 0

    for i, cond in enumerate(cond_list):
        vals = []
        for m in model_list:
            v = df[(df["model"] == m) & (df["condition"] == cond)]["accuracy"].values
            vals.append(v[0] if len(v) > 0 else 0)

        color = _get_color(cond, span_i, full_i)
        if "span" in cond:
            span_i += 1
        elif "full" in cond:
            full_i += 1

        bars = ax.bar(x + i * width, vals, width, label=cond, color=color, edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, vals):
            if 0 < val < 0.95:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=7, fontweight="bold")

    ax.set_xticks(x + width * (len(cond_list) - 1) / 2)
    ax.set_xticklabels(model_list, fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(f"{benchmark} — scores (single epoch)", fontsize=12)
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.3)
    ax.legend(fontsize=7, ncol=min(3, len(cond_list)), loc="lower left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.show()


def plot_deltas(df, benchmark, figsize=None):
    """Bar chart of score deltas from clean baseline."""
    import matplotlib.pyplot as plt

    if "delta_pp" not in df.columns:
        print("No delta_pp column. Run results.summary() first.")
        return

    model_list = sorted(df["model"].unique())
    delta_conds = sorted(
        [c for c in df["condition"].unique() if c != "clean"],
        key=_condition_sort_key
    )

    if figsize is None:
        figsize = (max(8, len(model_list) * 2), 5)

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(model_list))
    width = 0.8 / len(delta_conds)
    span_i, full_i = 0, 0

    for i, cond in enumerate(delta_conds):
        vals = []
        for m in model_list:
            v = df[(df["model"] == m) & (df["condition"] == cond)]["delta_pp"].values
            vals.append(v[0] if len(v) > 0 else 0)

        color = _get_color(cond, span_i, full_i)
        if "span" in cond:
            span_i += 1
        elif "full" in cond:
            full_i += 1

        bars = ax.bar(x + i * width, vals, width, label=cond, color=color, edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, vals):
            if abs(val) > 3:
                y = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, y + (1 if y >= 0 else -2.5),
                        f"{val:+.0f}", ha="center", va="bottom" if y >= 0 else "top",
                        fontsize=7, fontweight="bold")

    ax.set_xticks(x + width * (len(delta_conds) - 1) / 2)
    ax.set_xticklabels(model_list, fontsize=10)
    ax.axhline(y=0, color="black", linewidth=0.8)
    ax.set_ylabel("Delta from clean (pp)", fontsize=11)
    ax.set_title(f"{benchmark} — deltas from clean baseline", fontsize=12)
    ax.legend(fontsize=7, ncol=min(3, len(delta_conds)))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.show()
