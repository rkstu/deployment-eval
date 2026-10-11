"""
Utilities for deployment-eval experiments.

Pre-experiment:  config.py    — load models, benchmarks, build eval kwargs
Orchestration:   experiment.py — run_experiment() across models × conditions
Post-experiment: results.py   — read .eval logs, extract scores
                 plotting.py  — standardized visualizations

Import what you need:
    from utils import load_models, load_benchmarks    # lightweight, no deps
    from utils import run_experiment                   # needs pandas, matplotlib
"""

from utils.config import load_models, load_benchmarks


def run_experiment(*args, **kwargs):
    """Lazy import to avoid pulling in pandas/matplotlib on lightweight imports."""
    from utils.experiment import run_experiment as _run
    return _run(*args, **kwargs)
