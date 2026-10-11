"""
Utilities for deployment-eval experiments.

Pre-experiment:  config.py    — load models, benchmarks, build eval kwargs
Orchestration:   experiment.py — run_experiment() across models × conditions
Post-experiment: results.py   — read .eval logs, extract scores
                 plotting.py  — standardized visualizations
"""

from utils.config import load_models, load_benchmarks
from utils.experiment import run_experiment
