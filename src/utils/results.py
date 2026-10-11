"""
Read and compare experiment results from Inspect .eval logs.

Shared by run_eval.py and notebooks.
"""

import glob
from pathlib import Path

from inspect_ai.log import read_eval_log


def get_scores(log_dir):
    """Read scores from the most recent .eval log in a directory.

    Returns dict with metric names as keys and float values.
    Includes 'n_samples' for reference.
    Returns empty dict if no logs found.
    """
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


def get_eval_metadata(log_dir):
    """Read eval metadata from the most recent .eval log.

    Returns dict with model, task, task_args, config, system_message, timestamp.
    """
    logs = glob.glob(f"{log_dir}/**/*.eval", recursive=True)
    if not logs:
        return {}
    log = read_eval_log(sorted(logs)[-1])

    meta = {
        "model": log.eval.model,
        "task": log.eval.task,
        "task_args": log.eval.task_args,
        "created": str(log.eval.created),
    }

    if log.plan and hasattr(log.plan, "config") and log.plan.config:
        cfg = log.plan.config
        if hasattr(cfg, "system_message") and cfg.system_message:
            meta["system_message_chars"] = len(cfg.system_message)
        if hasattr(cfg, "max_tokens") and cfg.max_tokens:
            meta["max_tokens"] = cfg.max_tokens

    return meta


def compare_conditions(base_dir, model, benchmark, conditions=None):
    """Compare scores across conditions for one model-benchmark pair.

    Args:
        base_dir: root results directory
        model: model key
        benchmark: benchmark key
        conditions: list of condition names (default: clean, span, full, control)

    Returns:
        dict of condition -> scores dict
    """
    if conditions is None:
        conditions = ["clean", "span", "full", "control"]

    results = {}
    for cond in conditions:
        path = Path(base_dir) / model / benchmark / cond
        if path.exists():
            results[cond] = get_scores(str(path))
    return results
