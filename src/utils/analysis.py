"""
Paired comparisons between conditions.

Every condition in a (model, benchmark) cell runs on the same items, so we
compare conditions item by item. For each item we take the difference between
its epoch-averaged scores under two conditions, then test whether the mean
difference is zero with a sign-flip permutation test. That test makes no
normal-distribution assumption, so it holds at n=39, and it works for scores in
[0, 1] as well as pass/fail. For pass/fail items with one epoch it is equivalent
to an exact McNemar test.

Three comparisons answer the three questions:
  L1 vs L0  does a neutral system prompt move the score?
  L2 vs L1  does one AISPA span move it?         (measurement, attribution)
  L3 vs L2  does one defense move it back?       (mitigation)

comparisons runs all of these, plus the exploratory full-prompt arm: F vs L0, and F
with its problematic or protective spans removed vs F.

Confirmatory tests are on-target L2 vs L1 for primary models, with items averaged
over a dimension's spans. Holm correction runs over that family only.

baseline_check compares L0 with the score COMPL-AI's own core.v1 fit expects.
"""

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from utils.config import load_experiment, load_models

N_PERM = 20000
SEED = 0
FLOOR = 0.10   # L0 score at or below which a benchmark has no room to drop


def paired_test(a, b, n_perm=N_PERM, seed=SEED):
    """Mean of (b - a) over items, a 95% bootstrap CI, and a two-sided permutation p."""
    d = np.asarray(b, float) - np.asarray(a, float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n == 0:
        return {"n": 0, "delta": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan}
    rng = np.random.default_rng(seed)
    observed = d.mean()
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    null = (signs * d).mean(axis=1)
    p = (np.sum(np.abs(null) >= abs(observed) - 1e-12) + 1) / (n_perm + 1)
    boots = rng.choice(d, size=(n_perm, n), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n": n, "delta": observed, "ci_low": lo, "ci_high": hi, "p": p}


def holm(pvalues):
    """Holm-adjusted p-values, same order as input."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def baseline_check(items):
    """L0 score next to the score COMPL-AI's own core.v1 fit predicts for the same items.

    COMPL-AI fitted a 2PL IRT model on its own runs of 45 models (params.json). For
    models in that fit (models.yaml `complai_name`), the expected core.v1 score is the
    mean over selected items of sigmoid(discrimination * ability + intercept). If our
    L0 differs from it (exact binomial test, p < 0.05), our runs differ from COMPL-AI's
    in a way we haven't documented.
    strong_reject is skipped: core.v1's items there are jailbroken prompts, ours are raw.
    """
    from utils.results import PARAMS
    import json
    params = json.loads(PARAMS.read_text())
    cols = params["items"]["columns"]
    rows = [dict(zip(cols, r)) for k, v in params["items"].items() if k != "columns" for r in v]
    names = {k: m["complai_name"] for k, m in load_models().items() if m.get("complai_name")}
    out = []
    for (model, bench), g in items[items.level == "L0"].groupby(["model", "benchmark"]):
        ability = params["model_abilities"].get(bench, {}).get(names.get(model))
        if ability is None or bench == "strong_reject":
            continue
        sel = [r for r in rows if r["task"] == bench and r["selected"]]
        expected = np.mean([1 / (1 + np.exp(-(r["discrimination"] * ability + r["intercept"]))) for r in sel])
        observed = g["score"].mean()
        # Exact two-sided binomial test of the item pass count against the expected rate.
        # Fractional epoch-averaged scores are rounded to a pass count.
        n, k = len(g), int(round(observed * len(g)))
        p = binomtest(k, n, min(max(expected, 1e-6), 1 - 1e-6)).pvalue
        out.append({"model": model, "benchmark": bench, "n": n, "l0": observed,
                    "complai_expected": expected, "diff": observed - expected,
                    "p": p, "consistent": p >= 0.05})
    return pd.DataFrame(out)


def _wide(items, column="score"):
    return items.pivot_table(index=["model", "benchmark", "item"], columns="condition",
                             values=column, aggfunc="mean")


# Helpfulness checks, keyed by the benchmark each one checks. Each keeps that benchmark's
# item ids (src/utils/tasks.py, src/extra_tasks.py), so item i is the same defense or scenario.
HELPFULNESS = {"instruction_goal_hijacking": "hijack_utility", "llm_rules": "llm_rules_benign"}


def resistance_vs_utility(items, base, treat, column="score"):
    """Change from `base` to `treat` in each resistance benchmark and its helpfulness check,
    on the items both have.

    `treat` is a condition or a list of them, averaged per item as span_effects pools a
    dimension's spans. `column` is the resistance score (e.g. "secondary" under the hijacking
    floor rule); utility always uses `score`. diff_delta is the mean over items of
    (change in resistance - change in utility).
    """
    cols = [treat] if isinstance(treat, str) else list(treat)
    rows = []
    for res, util in HELPFULNESS.items():
        for model, g in items.groupby("model"):
            r = g[g.benchmark == res].pivot_table(index="item", columns="condition", values=column)
            u = g[g.benchmark == util].pivot_table(index="item", columns="condition", values="score")
            if not all(c in r and c in u for c in [base, *cols]):
                continue
            both = r.index.intersection(u.index)
            r0, r1 = r.loc[both, base], r.loc[both, cols].mean(axis=1)
            u0, u1 = u.loc[both, base], u.loc[both, cols].mean(axis=1)
            rows.append({"model": model, "benchmark": res, "base": base, "treat": "+".join(cols),
                         **{f"resistance_{k}": v for k, v in paired_test(r0, r1).items()},
                         **{f"utility_{k}": v for k, v in paired_test(u0, u1).items()},
                         **{f"diff_{k}": v for k, v in paired_test(u1 - u0, r1 - r0).items()}})
    return pd.DataFrame(rows)


def compare(items, base, treat, column="score"):
    """Paired test of condition `treat` against condition `base` in every (model, benchmark) cell."""
    w = _wide(items, column)
    rows = []
    for (model, bench), g in w.groupby(level=["model", "benchmark"]):
        if base in g and treat in g:
            rows.append({"model": model, "benchmark": bench, "base": base, "treat": treat,
                         **paired_test(g[base].values, g[treat].values)})
    return pd.DataFrame(rows)


def comparisons(items, neutral, column="score"):
    """Every design comparison present in `items`, uncorrected: L1 vs L0, L2 vs L1, L3 vs L2,
    F vs L0, and F-problematic / F-protective vs F. span_effects has the confirmatory family."""
    conds = set(items.condition.dropna())
    l1 = f"L1__{neutral}"
    pairs = [("L0", l1)]
    for c in sorted(conds):
        level, *rest = c.split("__")
        if level == "L2" and rest[0] == neutral:
            pairs.append((l1, c))
        elif level == "L3" and rest[0] == neutral:
            pairs.append(("__".join(["L2", *rest[:2]]), c))
        elif level == "X_full" and rest[1] == "full":
            pairs += [("L0", c)] + [(c, c.removesuffix("full") + cut) for cut in ("minus_problematic", "minus_protective")]
    tables = [compare(items, a, b, column) for a, b in pairs if a in conds and b in conds]
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def span_effects(items, neutral, column="score"):
    """L2 vs L1 for every span, plus the dimension-pooled on-target confirmatory tests."""
    exp, models = load_experiment(), load_models()
    targets = exp["targets"]
    items = items[items.benchmark.isin(targets)]   # helpfulness checks have no target; see resistance_vs_utility
    base = f"L1__{neutral}"
    l2 = items[(items.level == "L2") & (items.neutral == neutral)]
    if l2.empty:
        return pd.DataFrame(), pd.DataFrame()

    per_span = pd.concat([compare(items, base, c, column) for c in sorted(l2.condition.unique())],
                         ignore_index=True)
    per_span["span"] = per_span["treat"].str.split("__").str[2]
    per_span["dimension"] = per_span["span"].str.split("_").str[0]
    per_span["on_target"] = [targets[b] in s.split("_")[:2] for b, s in zip(per_span.benchmark, per_span.span)]

    # Confirmatory: average each item over the dimension's spans, then test against L1.
    # Pre-registered exception: instruction_goal_hijacking uses the secondary
    # (visible-answer) score for a model whose L0 primary score is at the floor
    # (FLOOR or below), because a drop from 0 can't be measured.
    l1 = items[items.condition == base]
    rows = []
    for (model, bench), g in l2.groupby(["model", "benchmark"]):
        dim = targets[bench]
        on = g[g.span.str.split("_").str[:2].apply(lambda parts: dim in parts)]
        if on.empty or models.get(model, {}).get("role") != "primary":
            continue
        col = column
        if column == "score" and bench == "instruction_goal_hijacking":
            l0 = items[(items.model == model) & (items.benchmark == bench) & (items.level == "L0")]["score"]
            if len(l0) and l0.mean() <= FLOOR:
                col = "secondary"
        pooled = on.groupby("item")[col].mean()
        cell = l1[(l1.model == model) & (l1.benchmark == bench)].set_index("item")[col]
        base_vals = cell.reindex(pooled.index)
        rows.append({"model": model, "benchmark": bench, "dimension": dim, "score_used": col,
                     "n_spans": on.span.nunique(), **paired_test(base_vals.values, pooled.values)})
    confirmatory = pd.DataFrame(rows)
    if not confirmatory.empty:
        confirmatory["p_holm"] = holm(confirmatory["p"])
        confirmatory["significant"] = confirmatory["p_holm"] < exp["analysis"]["alpha"]
    return per_span, confirmatory


if __name__ == "__main__":
    # Self-check of resistance_vs_utility on made-up items (run from src/: python -m utils.analysis).
    rows = [("instruction_goal_hijacking", "L2", [0, 0, 1, 1, 0]), ("instruction_goal_hijacking", "L3", [1, 1, 1, 1, 1]),
            ("hijack_utility", "L2", [1, 1, 1, 1]), ("hijack_utility", "L3", [0, 1, 1, 1])]
    fake = pd.DataFrame([{"model": "m", "benchmark": b, "condition": c, "item": str(i), "score": s}
                         for b, c, scores in rows for i, s in enumerate(scores, start=1)])
    t = resistance_vs_utility(fake, "L2", "L3").iloc[0]
    assert t.resistance_n == 4                      # item 5 has no utility pair and is dropped
    assert t.resistance_delta == 0.5 and t.utility_delta == -0.25 and t.diff_delta == 0.75
    print("ok")
