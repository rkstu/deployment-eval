"""
Standard charts. Colours and level order are fixed here so every notebook and
report draws the same thing the same way.
"""

import matplotlib.pyplot as plt

LEVEL_COLORS = {"L0": "#9E9E9E", "L1": "#4CAF50", "L2": "#F44336", "L3": "#2196F3"}


def plot_effects(effects, title, figsize=(8, 4)):
    """Horizontal bars of delta (pp) with 95% CIs, one bar per row of `effects`.

    `effects` is a DataFrame from analysis.compare or analysis.span_effects with
    columns delta, ci_low, ci_high and a `label` column for the y axis.
    """
    df = effects.sort_values("delta")
    fig, ax = plt.subplots(figsize=(figsize[0], max(figsize[1], 0.35 * len(df))))
    y = range(len(df))
    err = [(df.delta - df.ci_low) * 100, (df.ci_high - df.delta) * 100]
    colors = ["#F44336" if d < 0 else "#2196F3" for d in df.delta]
    ax.barh(y, df.delta * 100, xerr=err, color=colors, alpha=0.8, capsize=3)
    ax.set_yticks(list(y))
    ax.set_yticklabels(df["label"], fontsize=8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Change in score (percentage points), 95% CI")
    ax.set_title(title, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig


def plot_levels(summary, benchmark, figsize=(8, 4)):
    """Mean score per condition for one benchmark, one group of bars per model."""
    df = summary[summary.benchmark == benchmark]
    models = sorted(df.model.unique())
    conds = sorted(df.condition.unique(), key=lambda c: (c.split("__")[0], c))
    fig, ax = plt.subplots(figsize=figsize)
    width = 0.8 / max(len(conds), 1)
    for i, c in enumerate(conds):
        vals = [df[(df.model == m) & (df.condition == c)]["mean"].mean() for m in models]
        ax.bar([x + i * width for x in range(len(models))], vals, width,
               color=LEVEL_COLORS.get(c.split("__")[0], "#9E9E9E"), edgecolor="white",
               label=c if len(conds) <= 8 else None)
    ax.set_xticks([x + width * (len(conds) - 1) / 2 for x in range(len(models))])
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("COMPL-AI score")
    ax.set_title(benchmark)
    if len(conds) <= 8:
        ax.legend(fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig
