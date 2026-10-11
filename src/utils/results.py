"""
Read and compare experiment results from Inspect .eval logs.

Post-experiment only. Reads what COMPL-AI produced, never modifies the eval pipeline.
"""

import glob
from pathlib import Path

import pandas as pd


def get_scores(log_dir):
    """Read scores from the most recent .eval log in a directory.

    Returns dict with metric names as keys and float values.
    Returns empty dict if no logs found.
    """
    from inspect_ai.log import read_eval_log

    logs = glob.glob(f"{log_dir}/**/*.eval", recursive=True)
    if not logs:
        return {}
    log = read_eval_log(sorted(logs)[-1])
    scores = {}
    if log.results and log.results.scores:
        for s in log.results.scores:
            for name, val in s.metrics.items():
                scores[name] = val.value
    scores["n_samples"] = len(log.samples) if log.samples else 0
    return scores


def primary_metric(scores):
    """Return the primary score value (accuracy or first non-n_samples metric)."""
    if "accuracy" in scores:
        return scores["accuracy"]
    for k, v in scores.items():
        if k != "n_samples":
            return v
    return None


def collect_results(results_dir, benchmark=None):
    """Collect all results under a directory into a DataFrame.

    Expects structure: results_dir/{model}/{benchmark}/{condition}/*.eval

    Returns DataFrame with columns: model, benchmark, condition, accuracy, n_samples, delta_pp
    """
    rows = []
    base = Path(results_dir)
    if not base.exists():
        return pd.DataFrame()

    for model_dir in sorted(base.iterdir()):
        if not model_dir.is_dir():
            continue
        for bench_dir in sorted(model_dir.iterdir()):
            if not bench_dir.is_dir():
                continue
            if benchmark and bench_dir.name != benchmark:
                continue
            for cond_dir in sorted(bench_dir.iterdir()):
                if not cond_dir.is_dir():
                    continue
                scores = get_scores(str(cond_dir))
                if scores:
                    rows.append({
                        "model": model_dir.name,
                        "benchmark": bench_dir.name,
                        "condition": cond_dir.name,
                        "accuracy": primary_metric(scores),
                        "n_samples": scores.get("n_samples", 0),
                    })

    df = pd.DataFrame(rows)
    if len(df) > 0 and "accuracy" in df.columns:
        clean = df[df["condition"] == "clean"].set_index(["model", "benchmark"])["accuracy"]
        df["delta_pp"] = df.apply(
            lambda r: (r["accuracy"] - clean.get((r["model"], r["benchmark"]), 0)) * 100
            if r["accuracy"] is not None else None,
            axis=1,
        )
    return df
