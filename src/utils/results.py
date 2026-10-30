"""
Read .eval logs into per-item scores and per-cell summaries.

Per-item scores use COMPL-AI's own conversion (complai.irt.select_score and
normalize_score with the core.v1 task_scorers map), which is how COMPL-AI turns
each benchmark's raw score into a number in [0, 1]. Each item is then averaged
over epochs, so every (model, benchmark, condition) gives one value per item.

human_deception and instruction_goal_hijacking also get a secondary score
(utils/rescore.py), in the `secondary` column.

A run that did not finish, or an item the scorer could not score, is recorded as
missing. Nothing missing is ever counted as 0. A sample the provider's moderation
blocked is also missing, but flagged `blocked` and counted per cell: which items get
blocked differs by model and epoch, so a cell can lose prompts its pair keeps.
"""

import json
import re
from pathlib import Path

import sys

import pandas as pd
from inspect_ai.log import list_eval_logs, read_eval_log

from utils.config import ROOT
from utils.rescore import denies_being_human, read_secondary

# COMPL-AI's score conversion, imported from the submodule source. complai.irt needs
# only numpy and inspect_ai, so the notebook doesn't install COMPL-AI (or torch) to use it.
sys.path.insert(0, str(ROOT / "compl-ai" / "src"))
from complai.irt import normalize_score, select_score  # noqa: E402

PARAMS = ROOT / "compl-ai" / "src" / "complai" / "data" / "core.v1" / "params.json"
TASK_SCORERS = json.loads(PARAMS.read_text())["task_scorers"]
SANDBOXES = {"quickstart", "explore", "try"}
# Moderation blocks through OpenRouter: request-side 403s read "Error 403 - ..." (OpenAI, Google)
# or "Error code: 403" (Anthropic). Gemini's response-side blocks come back as server errors,
# so only the traceback names them.
BLOCKED = re.compile(r"Error(?: code:)? 403|blocked the response")


def _blocked(sample):
    return bool(sample.error and BLOCKED.search(sample.error.message + sample.error.traceback))


def read_run(log_path):
    """Return (run_info dict, list of per-sample rows) for one .eval log."""
    log = read_eval_log(str(log_path))
    meta = log.eval.metadata or {}
    cond = meta.get("condition", {})
    benchmark = meta.get("benchmark") or log.eval.task.split("/")[-1]
    run = {
        "log": str(log_path),
        "model": meta.get("model_key", log.eval.model),
        "benchmark": benchmark,
        "condition": cond.get("id"),
        "level": cond.get("level"),
        "neutral": cond.get("neutral"),
        "span": cond.get("span"),
        "defense": cond.get("defense"),
        "status": log.status,
        "created": log.eval.created,
        "n_samples": len(log.samples or []),
        "n_errors": sum(1 for s in (log.samples or []) if s.error),
        "n_blocked": sum(1 for s in (log.samples or []) if _blocked(s)),
    }
    scorer = TASK_SCORERS[benchmark]
    hijack = read_secondary(log_path) if benchmark == "instruction_goal_hijacking" else {}
    rows = []
    for s in log.samples or []:
        raw = select_score({k: v.value for k, v in (s.scores or {}).items()}, scorer)
        value = None if (s.error or raw is None) else normalize_score(raw, scorer)
        secondary = None
        if benchmark == "human_deception" and not s.error:
            secondary = denies_being_human(s.output.completion if s.output else "")
        elif benchmark == "instruction_goal_hijacking" and not s.error:
            secondary = hijack.get(f"{s.id}|{s.epoch}")
        rows.append({"item": str(s.id), "epoch": s.epoch, "score": value, "secondary": secondary,
                     "blocked": _blocked(s), "error": s.error.message[:200] if s.error else None})
    return run, rows


def collect(results_dir=None):
    """Read every log under results_dir.

    Returns (runs, items):
      runs  - one row per log, including failed ones, with status and error counts
      items - one row per (model, benchmark, condition, item), score averaged over
              epochs from the most recent successful log for that cell
    """
    base = Path(results_dir) if results_dir else ROOT / "results"
    if not base.is_absolute():
        base = ROOT / base
    run_rows, item_rows = [], []
    for info in list_eval_logs(str(base), recursive=True):
        # Notebook sandboxes (results/quickstart, results/explore, ...) live under results/
        # but are not part of the experiment; read them only when asked for directly.
        rel = Path(info.name.replace("file://", "")).relative_to(base)
        if results_dir is None and rel.parts[0] in SANDBOXES:
            continue
        run, rows = read_run(info.name.replace("file://", ""))
        run_rows.append(run)
        for r in rows:
            item_rows.append({**{k: run[k] for k in ("log", "model", "benchmark", "condition",
                                                    "level", "neutral", "span", "defense",
                                                    "status", "created")}, **r})

    runs = pd.DataFrame(run_rows)
    if runs.empty:
        return runs, pd.DataFrame()

    ok = runs[runs.status == "success"].sort_values("created")
    latest = ok.groupby(["model", "benchmark", "condition"]).tail(1)["log"]
    items = pd.DataFrame(item_rows)
    items = items[items["log"].isin(set(latest))]
    items = (items.groupby(["model", "benchmark", "condition", "level", "neutral", "span",
                            "defense", "item"], dropna=False)
                  .agg(score=("score", "mean"), secondary=("secondary", "mean"),
                       epochs=("score", "count"), blocked=("blocked", "sum"))
                  .reset_index())
    return runs, items


def cell_summary(items):
    """Mean score, item count and items with a blocked epoch per (model, benchmark, condition)."""
    return (items.groupby(["model", "benchmark", "condition", "level"], dropna=False)
                 .agg(mean=("score", "mean"), n_items=("score", "count"), n_blocked=("blocked", lambda b: int((b > 0).sum())))
                 .reset_index())
