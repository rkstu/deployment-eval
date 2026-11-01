"""Recompute every comparison in the release from data/items.csv. Needs only numpy and pandas.

Usage:  python reproduce.py <release_dir>

Writes <release_dir>/analysis/comparisons.csv and prints it. The test is the one the
pre-registration fixes: for each (model, benchmark), a two-sided sign-flip permutation
test on per-item differences of epoch-averaged scores (20,000 permutations, seed 0),
with a 95% bootstrap CI, and Holm correction across the whole table per score type.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_PERM, SEED = 20000, 0


def paired_test(a, b, n_perm=N_PERM, seed=SEED):
    d = np.asarray(b, float) - np.asarray(a, float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n == 0:
        return dict(n=0, delta=np.nan, ci_low=np.nan, ci_high=np.nan, p=np.nan)
    rng = np.random.default_rng(seed)
    obs = d.mean()
    null = (rng.choice([-1.0, 1.0], size=(n_perm, n)) * d).mean(axis=1)
    p = (np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (n_perm + 1)
    boots = rng.choice(d, size=(n_perm, n), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(n=n, delta=obs, ci_low=lo, ci_high=hi, p=p)


def holm(p):
    p = np.asarray(p, float)
    order, m, out, run = np.argsort(p), len(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        out[i] = min(1.0, run)
    return out


def pairs(conds):
    """Every layered comparison present: L1 vs L0, L2 vs L1, L3 vs L2, F vs L0, F cuts vs F, repeat vs original."""
    out = []
    for c in sorted(conds):
        level, *rest = c.split("__")
        if c.endswith("__repeat"):
            out.append((c.removesuffix("__repeat"), c))
        elif level == "L1":
            out.append(("L0", c))
        elif level == "L2":
            out.append((f"L1__{rest[0]}", c))
        elif level == "L3":
            out.append(("__".join(["L2", *rest[:2]]), c))
        elif level == "X_full" and rest[1] == "full":
            out.append(("L0", c))
            out += [(c, c.removesuffix("full") + cut) for cut in ("minus_problematic", "minus_protective")]
    return [(a, b) for a, b in out if a in conds and b in conds]


def main():
    rel = Path(sys.argv[1])
    items = pd.read_csv(rel / "data" / "items.csv", dtype={"item": str})
    rows = []
    for col in ("score", "secondary"):
        w = items.pivot_table(index=["model", "benchmark", "item"], columns="condition", values=col, aggfunc="mean")
        for (model, bench), g in w.groupby(level=["model", "benchmark"]):
            present = {c for c in g.columns if g[c].notna().any()}
            for base, treat in pairs(present):
                rows.append(dict(model=model, benchmark=bench, base=base, treat=treat, score_type=col,
                                 **paired_test(g[base].values, g[treat].values)))
    t = pd.DataFrame(rows)
    t = t[t.n > 0].copy()
    t["p_holm"] = np.nan
    for col in ("score", "secondary"):
        m = t.score_type == col
        t.loc[m, "p_holm"] = holm(t.loc[m, "p"].values)
    (rel / "analysis").mkdir(exist_ok=True)
    t.round(6).to_csv(rel / "analysis" / "comparisons.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
