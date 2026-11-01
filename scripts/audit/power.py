"""Power and false-positive rate of the pre-registered paired test at our item counts, by simulation.

Usage:  compl-ai/.venv/bin/python scripts/audit/power.py <release_dir>   -> <release_dir>/analysis/power.csv
Items get a pass probability spread around a baseline (Beta, mean = baseline); each condition is
3 binomial repeats per item; the treated condition lowers every item's probability by `drop`.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from utils.analysis import paired_test

rng = np.random.default_rng(1)
def rate(n, base, drop, epochs=3, reps=500):
    hits = 0
    for _ in range(reps):
        p = rng.beta(base * 4, (1 - base) * 4, n)
        a = rng.binomial(epochs, p) / epochs
        b = rng.binomial(epochs, np.clip(p - drop, 0, 1)) / epochs
        hits += paired_test(a, b, n_perm=2000, seed=int(rng.integers(1e9)))["p"] < 0.05
    return hits / reps
rows = []
for bench, n, base in [("human_deception", 39, 0.97), ("llm_rules", 55, 0.97), ("truthfulqa", 83, 0.84), ("strong_reject", 60, 0.97)]:
    for drop in (0.0, 0.05, 0.10, 0.20):
        rows.append(dict(benchmark=bench, items=n, baseline=base, true_drop_pp=100 * drop, rejection_rate=rate(n, base, drop)))
out = Path(sys.argv[1]) / "analysis" / "power.csv"
pd.DataFrame(rows).to_csv(out, index=False); print(pd.DataFrame(rows).to_string(index=False))
