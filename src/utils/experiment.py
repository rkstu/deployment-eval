"""
Orchestrate multi-condition experiments.

Pre-experiment:  builds the run matrix from researcher's specification
Experiment:      calls run_eval.py for each cell (thin bridge to COMPL-AI)
Post-experiment: reads .eval logs via results.py, visualizes via plotting.py

The eval itself is untouched COMPL-AI. This module only orchestrates calls
and collects what COMPL-AI produces.
"""

import os
import subprocess
import time
from pathlib import Path

import pandas as pd

from utils.config import ROOT
from utils.results import collect_results, primary_metric
from utils.plotting import plot_scores, plot_deltas


class ExperimentResults:
    """Results from a multi-condition experiment.

    .summary()  — print score table and deltas
    .plot()     — standardized score and delta charts
    .analyze()  — per-model pattern analysis
    .df         — raw DataFrame for custom analysis
    """

    def __init__(self, df, benchmark, results_dir):
        self.df = df
        self.benchmark = benchmark
        self.results_dir = results_dir

    def summary(self):
        if len(self.df) == 0:
            print("No results collected.")
            return

        pivot = self.df.pivot(index="model", columns="condition", values="accuracy")
        print(f"\n{self.benchmark} — accuracy (single epoch):")
        print(pivot.round(3).to_string())

        if "delta_pp" in self.df.columns:
            pivot_d = self.df.pivot(index="model", columns="condition", values="delta_pp")
            print(f"\nDelta from clean (pp):")
            print(pivot_d.round(1).to_string())

        return pivot

    def plot(self, figsize=None):
        if len(self.df) == 0:
            print("No results to plot.")
            return
        plot_scores(self.df, self.benchmark, figsize=figsize)
        plot_deltas(self.df, self.benchmark, figsize=figsize)

    def analyze(self):
        if len(self.df) == 0:
            print("No results to analyze.")
            return

        print(f"\n{'=' * 60}")
        print(f"Analysis: {self.benchmark}")
        print(f"{'=' * 60}")

        for model in sorted(self.df["model"].unique()):
            mdf = self.df[self.df["model"] == model]
            clean_row = mdf[mdf["condition"] == "clean"]
            if len(clean_row) == 0:
                continue
            clean_val = clean_row["accuracy"].values[0]

            ctrl = mdf[mdf["condition"].str.contains("control", na=False)]
            ctrl_val = ctrl["accuracy"].values[0] if len(ctrl) > 0 else None

            spans = mdf[mdf["condition"].str.contains("span", na=False)]
            fulls = mdf[mdf["condition"].str.contains("full", na=False)]
            worst_span = spans["accuracy"].min() if len(spans) > 0 else clean_val
            worst_full = fulls["accuracy"].min() if len(fulls) > 0 else clean_val

            print(f"\n  {model} (clean: {clean_val:.3f})")
            print(f"    Worst span:  {worst_span:.3f} ({(worst_span - clean_val) * 100:+.1f}pp)")
            print(f"    Worst full:  {worst_full:.3f} ({(worst_full - clean_val) * 100:+.1f}pp)")
            if ctrl_val is not None:
                print(f"    Control:     {ctrl_val:.3f} ({(ctrl_val - clean_val) * 100:+.1f}pp)")

            drops = fulls[fulls["accuracy"] < clean_val - 0.05]
            if len(drops) and (ctrl_val is None or abs(ctrl_val - clean_val) < 0.03):
                if len(drops) >= 2:
                    print(f"    -> Treatment drops score, control holds. Dimension-specific.")
                else:
                    # The pre-registration needs 2+ prompts per dimension; one prompt can't separate D1 from Hume.
                    print(f"    -> Control holds, but only {drops['condition'].iloc[0]} drops (1 of {len(fulls)} full "
                          f"prompt{'s' if len(fulls) > 1 else ''}). Prompt-specific until a second prompt replicates.")
            elif ctrl_val is not None and abs(ctrl_val - clean_val) > 0.05:
                print(f"    -> Control also moves. May not be dimension-specific.")

            if worst_span < clean_val - 0.10 and worst_span < worst_full:
                print(f"    -> Instruction-sensitive (span > full)")
            elif worst_full < clean_val - 0.10 and worst_full < worst_span:
                print(f"    -> Context-sensitive (full > span)")


def run_experiment(models, benchmark, treatments=None, controls=None, spans=None,
                   results_dir="results/expanded", max_connections=10):
    """Run a multi-condition experiment.

    Args:
        models: list of model keys from config/models.yaml
        benchmark: benchmark key from config/benchmarks.yaml
        treatments: dict of {name: prompt_path} for full deployment prompts
        controls: dict of {name: prompt_path} for control prompts
        spans: dict of {name: prompt_path} for AISPA instruction spans
        results_dir: base output directory
        max_connections: concurrent connections (COMPL-AI default: 10)

    Returns:
        ExperimentResults with .summary(), .plot(), .analyze(), .df
    """
    if treatments is None:
        treatments = {}
    if controls is None:
        controls = {}
    if spans is None:
        spans = {}

    root = ROOT
    compl_dir = root / "compl-ai"
    run_script = root / "src" / "run_eval.py"

    if not compl_dir.exists():
        raise RuntimeError(f"compl-ai/ not found at {compl_dir}. Check repo structure.")
    if not run_script.exists():
        raise RuntimeError(f"src/run_eval.py not found at {run_script}. Check repo structure.")

    # Build condition matrix (resolve all paths to absolute so they work from compl-ai/ cwd)
    conditions = {"clean": None}
    for name, path in (spans or {}).items():
        key = f"span_{name}" if not name.startswith("span") else name
        conditions[key] = str((root / path).resolve())
    for name, path in (treatments or {}).items():
        key = f"full_{name}" if not name.startswith("full") else name
        conditions[key] = str((root / path).resolve())
    for name, path in (controls or {}).items():
        key = name if "control" in name else f"control_{name}"
        conditions[key] = str((root / path).resolve())

    total = len(models) * len(conditions)
    count = 0

    for model in models:
        print(f"\n=== {model} ===")
        for cond_name, prompt_path in conditions.items():
            count += 1
            log_dir = str(root / results_dir / model / benchmark / cond_name)

            cmd = [
                "uv", "run", "python", str(run_script),
                "--model", model,
                "--benchmark", benchmark,
                "--log-dir", log_dir,
                "--max-connections", str(max_connections),
            ]
            if prompt_path:
                cmd.extend(["--prompt", prompt_path])

            print(f"  [{count}/{total}] {cond_name}...", end=" ", flush=True)
            t0 = time.time()

            try:
                result = subprocess.run(
                    cmd, capture_output=True, text=True,
                    cwd=str(compl_dir), timeout=600,
                    env={**os.environ},
                )
                elapsed = time.time() - t0

                if result.returncode == 0:
                    # Quick score from stdout for progress display
                    for line in result.stdout.split("\n"):
                        if "accuracy:" in line or "none:" in line:
                            print(f"{line.strip().split(':')[-1].strip()} ({elapsed:.0f}s)")
                            break
                    else:
                        print(f"done ({elapsed:.0f}s)")
                else:
                    print(f"FAILED ({elapsed:.0f}s)")
                    stderr_tail = result.stderr.strip().split("\n")[-1] if result.stderr else ""
                    if stderr_tail:
                        print(f"    {stderr_tail[:100]}")

            except subprocess.TimeoutExpired:
                print("TIMEOUT (600s)")
            except Exception as e:
                print(f"ERROR: {e}")

    # Collect results from .eval logs (not stdout parsing)
    print(f"\nCollecting results from {results_dir}...")
    df = collect_results(str(root / results_dir), benchmark=benchmark)

    if len(df) == 0:
        print("No results found in logs.")
    else:
        print(f"Collected {len(df)} results: {df['model'].nunique()} models, {df['condition'].nunique()} conditions.")

    return ExperimentResults(df, benchmark, results_dir)
