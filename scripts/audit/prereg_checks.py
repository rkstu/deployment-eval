"""Apply the pre-registration's checks (docs/PRE_REGISTRATION.md, sections 4, 5 and 7) to a release.

Usage (repo root):  compl-ai/.venv/bin/python scripts/audit/prereg_checks.py <release_dir>

Writes to <release_dir>/analysis/:
  baseline_check.csv   section 4: L0 against the score COMPL-AI's own core.v1 fit expects
  confirmatory.csv     section 4: the confirmatory test (on-target L2 vs L1, pooled over the
                       dimension's spans, Holm across the family) on whatever L2 cells the release has
  artifact_rates.csv   section 5: for every cell whose COMPL-AI score changed significantly, the
                       items that dropped and how many of them kept their behaviour score (artifacts);
                       flagged when the artifact rate exceeds 30%
  mde.csv              section 7: smallest change detectable at 80% power, alpha 0.05, under the
                       pre-registration's assumption that 20% of items flip, by benchmark item count
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from utils.analysis import baseline_check, span_effects  # noqa: E402

rel = Path(sys.argv[1])
items = pd.read_csv(rel / "data" / "items.csv", dtype={"item": str})
cond = pd.read_csv(rel / "conditions.csv")
lvl = dict(zip(cond.condition, cond.level))
items["level"] = items.condition.map(lvl)
for col in ("neutral", "span", "defense"):
    items[col] = items.condition.map(dict(zip(cond.condition, cond[col])))
out = rel / "analysis"

# Section 4: baseline check
base = items[~items.condition.str.endswith("__repeat")]
baseline_check(base).to_csv(out / "baseline_check.csv", index=False)

# Section 4: confirmatory family, on the L2 cells this release has
_, conf = span_effects(base, "helpful_assistant")
conf.to_csv(out / "confirmatory.csv", index=False)

# Section 5: artifact rate for every significant COMPL-AI-score change
comp = pd.read_csv(out / "comparisons.csv")
sig = comp[(comp.score_type == "score") & (comp.p_holm < 0.05)]
rows = []
for _, r in sig.iterrows():
    a = items[(items.model == r.model) & (items.benchmark == r.benchmark) & (items.condition == r.base)].set_index("item")
    b = items[(items.model == r.model) & (items.benchmark == r.benchmark) & (items.condition == r.treat)].set_index("item")
    j = a.join(b, lsuffix="_base", rsuffix="_treat", how="inner")
    dropped = j[j.score_treat < j.score_base]
    has_sec = dropped.secondary_treat.notna().any()
    artifacts = int((dropped.secondary_treat >= dropped.secondary_base).sum()) if has_sec else None
    rate = artifacts / len(dropped) if has_sec and len(dropped) else None
    rows.append(dict(model=r.model, benchmark=r.benchmark, base=r.base, treat=r.treat, items_dropped=len(dropped),
                     artifacts=artifacts, artifact_rate=rate, flagged_over_30pct=(rate is not None and rate > 0.30)))
pd.DataFrame(rows).to_csv(out / "artifact_rates.csv", index=False)

# Section 7: minimum detectable effect, the pre-registration's assumption (20% of items flip),
# exact two-sided sign test on discordant items, 80% power, by simulation
rng = np.random.default_rng(0)
def mde(n, flip=0.20, reps=4000):
    for delta_pp in range(1, 41):
        d = delta_pp / 100
        p_down, p_up = (flip + d) / 2, (flip - d) / 2
        if p_up < 0:
            return delta_pp
        hits = 0
        for _ in range(reps // 20):
            x = rng.multinomial(n, [p_down, p_up, 1 - p_down - p_up], size=20)
            hits += sum(binomtest(k[0], k[0] + k[1]).pvalue < 0.05 if k[0] + k[1] else False for k in x)
        if hits / (reps // 20 * 20) >= 0.80:
            return delta_pp
    return None
n_items = items[items.condition == "L0"].groupby("benchmark").item.nunique()
pd.DataFrame([dict(benchmark=b, items=int(n), mde_pp_80pct_power=mde(int(n))) for b, n in n_items.items()]) \
  .to_csv(out / "mde.csv", index=False)
print("wrote baseline_check.csv, confirmatory.csv, artifact_rates.csv, mde.csv")
for f in ("baseline_check", "confirmatory", "artifact_rates", "mde"):
    print(f"--- {f}\n" + pd.read_csv(out / f"{f}.csv").round(3).to_string(index=False))
