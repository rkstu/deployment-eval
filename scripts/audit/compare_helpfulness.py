"""Resistance on the audit release against utility from run_helpfulness.py, paired by item, on both scores.

Usage (repo root):  compl-ai/.venv/bin/python scripts/audit/compare_helpfulness.py <release dir> [out.csv]"""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from utils.analysis import resistance_vs_utility, holm
from utils.results import collect

runs, util = collect("results/try/helpfulness")
print(runs.groupby(["model", "benchmark", "status"]).size().to_string(), "\n")
res = pd.read_csv(Path(sys.argv[1]) / "data" / "items.csv", dtype={"item": str})
res = res[res.benchmark.isin(["instruction_goal_hijacking", "llm_rules"])]
items = pd.concat([res[["model", "benchmark", "condition", "item", "score", "secondary"]],
                   util[["model", "benchmark", "condition", "item", "score", "secondary"]]])

print("Utility per cell (mean over items):")
print(util.pivot_table(index=["benchmark", "condition"], columns="model", values=["score", "secondary"]).round(3).to_string(), "\n")
out = []
for treat in sorted(set(util.condition) - {"L0"}):
    for col in ("score", "secondary"):
        t = resistance_vs_utility(items, "L0", treat, column=col)
        t["column"] = col
        out.append(t)
df = pd.concat(out)
keep = ["column", "model", "benchmark", "treat", "resistance_n", "resistance_delta", "resistance_p",
        "utility_delta", "utility_ci_low", "utility_ci_high", "utility_p", "diff_delta", "diff_p"]
df = df[[c for c in keep if c in df]]
df["utility_p_holm"] = df.groupby("column").utility_p.transform(lambda p: holm(p))
pd.set_option("display.width", 250)
print(df.round(3).sort_values(["column", "benchmark", "treat", "model"]).to_string(index=False))
df.to_csv(sys.argv[2] if len(sys.argv) > 2 else "helpfulness_comparison.csv", index=False)
