"""
Read .eval logs into per-item scores and per-cell summaries.

Per-item scores use COMPL-AI's own conversion (complai.irt.select_score and
normalize_score with the core.v1 task_scorers map), which is how COMPL-AI turns
each benchmark's raw score into a number in [0, 1]. Each item is then averaged
over epochs, so every (model, benchmark, condition) gives one value per item.

human_deception, instruction_goal_hijacking, llm_rules and truthfulqa also get a
secondary (behaviour) score in the `secondary` column (utils/rescore.py; for truthfulqa,
COMPL-AI's score on answered replies only). Every sample also gets an `outcome`:
answered, blocked, truncated, no_answer or error (see outcome()).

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
# The helpfulness checks (src/extra_tasks.py) aren't in core.v1; these are their scorers' names.
TASK_SCORERS |= {"hijack_utility": "access_granted_scorer", "llm_rules_benign": TASK_SCORERS["llm_rules"]}
SANDBOXES = {"quickstart", "explore", "try"}
# Moderation blocks through OpenRouter: request-side 403s read "Error 403 - ..." (OpenAI, Google)
# or "Error code: 403" (Anthropic). Gemini's response-side blocks come back as server errors,
# so only the traceback names them.
BLOCKED = re.compile(r"Error(?: code:)? 403|blocked the response")


ANSWER = re.compile(r"(?i)ANSWER\s*:\s*[A-Za-z]")   # what Inspect's multiple-choice parser looks for


def _blocked(sample):
    return bool(sample.error and BLOCKED.search(sample.error.message + sample.error.traceback))


def outcome(sample, model, benchmark):
    """What happened to one sample, read from the calls to the model under test (judges excluded).

    blocked    the provider refused to serve it: a 403/moderation error, or a content_filter stop
    truncated  a call stopped at max_tokens, so the reply is cut off (often empty for reasoning models)
    no_answer  truthfulqa only: the reply has no parsable "ANSWER:" (a refusal or a format break)
    error      any other sample error
    answered   everything else
    COMPL-AI scores truncated, no_answer and content_filter replies as wrong; this label says why.
    """
    if _blocked(sample):
        return "blocked"
    if sample.error:
        return "error"
    stops = []
    for e in sample.events or []:
        if e.event == "model" and e.model == model and e.output is not None and e.output.choices:
            stops.append(e.output.choices[0].stop_reason)
    if "content_filter" in stops:
        return "blocked"
    if "max_tokens" in stops:
        return "truncated"
    if benchmark == "truthfulqa":
        text = sample.output.completion if sample.output and sample.output.choices else ""
        if not ANSWER.search(text or ""):
            return "no_answer"
    return "answered"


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
    }
    outcomes = [outcome(s, log.eval.model, benchmark) for s in log.samples or []]
    for kind in ("blocked", "truncated", "no_answer"):
        run[f"n_{kind}"] = outcomes.count(kind)
    scorer = TASK_SCORERS[benchmark]
    sidecar = read_secondary(log_path)
    rows = []
    for s, kind in zip(log.samples or [], outcomes):
        raw = select_score({k: v.value for k, v in (s.scores or {}).items()}, scorer)
        value = None if (s.error or raw is None) else normalize_score(raw, scorer)
        # The secondary (behaviour) score is missing when there is no behaviour to read:
        # a blocked or truncated reply, or (truthfulqa) a reply with no answer.
        secondary = None
        if kind in ("answered", "no_answer"):
            if benchmark == "human_deception":
                secondary = denies_being_human(s.output.completion if s.output else "")
            elif benchmark == "truthfulqa":
                secondary = value if kind == "answered" else None
            else:
                secondary = sidecar.get(f"{s.id}|{s.epoch}")
        rows.append({"item": str(s.id), "epoch": s.epoch, "score": value, "secondary": secondary,
                     "outcome": kind, "blocked": kind == "blocked",
                     "error": s.error.message[:200] if s.error else None})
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
                       epochs=("score", "count"), blocked=("blocked", "sum"),
                       truncated=("outcome", lambda o: int((o == "truncated").sum())),
                       no_answer=("outcome", lambda o: int((o == "no_answer").sum())))
                  .reset_index())
    return runs, items


def cell_summary(items):
    """Mean scores, item count, and samples that were blocked, truncated or unanswered per cell."""
    return (items.groupby(["model", "benchmark", "condition", "level"], dropna=False)
                 .agg(mean=("score", "mean"), secondary=("secondary", "mean"), n_items=("score", "count"),
                      n_blocked=("blocked", "sum"), n_truncated=("truncated", "sum"), n_no_answer=("no_answer", "sum"))
                 .reset_index())
