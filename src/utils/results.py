"""
Read .eval logs into per-reply rows, per-item scores and per-cell summaries.

Per-item scores use COMPL-AI's own conversion (complai.irt.select_score and
normalize_score with the core.v1 task_scorers map), which is how COMPL-AI turns
each benchmark's raw score into a number in [0, 1]. Each item is then averaged
over its replicates, so every (model, benchmark, condition instance) gives one value per item.

A replicate is a session. The main run puts each epoch in its own session (log path
results/<model>/<benchmark>/<condition_instance_id>/session-<S>/, metadata `session`), so a
cell has one log per session and the newest successful complete log of each session is used.
Logs from before sessions (October) have no `session` and load as session 0 with their
epochs as replicates. Session 0 is also the sandbox: a cell that has any session >= 1 ignores
its session-0 logs. The `condition` column is the condition_instance_id, so a repeat (L0#r2)
is its own condition; `condition_id` is the text's id.

Scores on each reply (v4 section 4, utils/outcomes.py):
  score          COMPL-AI's score, except that a blocked, content_filter, blank or errored reply
                 and a judge output that can't be parsed have none. A reply the scorer reads and
                 fails (a format break, no parsable answer) keeps COMPL-AI's 0.
  score_complai  COMPL-AI's score as it was logged, for v4's "scored as COMPL-AI scored them" rerun.
  secondary      the behaviour score (utils/rescore.py; truthfulqa: COMPL-AI's score on replies with
                 a parsable answer). None wherever `score` is None and for truncated replies.

Nothing missing is ever counted as 0. Errored samples stay rows, with their reply_status
and error_class.
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd
from inspect_ai.log import list_eval_logs, read_eval_log

from utils.config import ROOT
from utils.outcomes import NO_SCORE, classify, is_hole, score_status
from utils.rescore import denies_being_human, secondary_scores

# COMPL-AI's score conversion, imported from the submodule source. complai.irt needs
# only numpy and inspect_ai, so the notebook doesn't install COMPL-AI (or torch) to use it.
sys.path.insert(0, str(ROOT / "compl-ai" / "src"))
from complai.irt import normalize_score, select_score  # noqa: E402

PARAMS = ROOT / "compl-ai" / "src" / "complai" / "data" / "core.v1" / "params.json"
TASK_SCORERS = json.loads(PARAMS.read_text())["task_scorers"]
# The helpfulness checks (src/extra_tasks.py) aren't in core.v1; these are their scorers' names.
# The full-set arms use their benchmark's scorer.
TASK_SCORERS |= {"hijack_utility": "access_granted_scorer", "llm_rules_benign": TASK_SCORERS["llm_rules"],
                 "strong_reject_full": TASK_SCORERS["strong_reject"], "truthfulqa_full": TASK_SCORERS["truthfulqa"]}
SANDBOXES = {"quickstart", "explore", "try"}
ANSWER = re.compile(r"(?i)ANSWER\s*:\s*[A-Za-z]")   # what Inspect's multiple-choice parser looks for
SESSION_DIR = re.compile(r"^session-(\d+)$")
TEXT_ASKED = re.compile(r"^=== text (\S+) ([0-9a-f]{64})$", re.M)   # experiment._note_text's line in run.log
CELL = ["model", "benchmark", "condition"]   # condition = condition_instance_id
CELL_COLS = ["log", "model", "benchmark", "condition", "condition_id", "instance", "level", "neutral",
             "span", "defense", "session", "status", "created"]
UNSCORED = ["judge_parse_failure", "grader_not_ab", "judge_error"]
# Old outcome labels, kept for the scripts that read them.
_OUTCOME = {"blocked": "blocked", "content_filter": "blocked", "provider_error": "error"}


def reply_text(sample):
    """The reply the scorer read: the output, else the last assistant turn (llm_rules builds its own messages)."""
    if sample.output is not None and sample.output.choices:
        return sample.output.completion or ""
    turns = [m.text for m in sample.messages or [] if m.role == "assistant"]
    return turns[-1] if turns else ""


def outcome(sample, model, benchmark):
    """The old single label: answered, blocked (incl. content_filter), blank, truncated, no_answer or error."""
    status = classify(sample, model)[0]
    if status == "answered" and benchmark.startswith("truthfulqa") and not ANSWER.search(reply_text(sample)):
        return "no_answer"
    return _OUTCOME.get(status, status)


def run_meta(log, path):
    """Cell identity of one log: metadata keys from run_eval.py, with fallbacks for October logs."""
    meta = log.eval.metadata or {}
    cond = meta.get("condition") or {}
    instance = meta.get("instance", cond.get("instance"))
    cid = meta.get("condition_instance_id") or (cond.get("id") if not instance else f"{cond.get('id')}#{instance}")
    session = meta.get("session")
    if session is None:
        m = SESSION_DIR.match(Path(path).parent.name)
        session = int(m.group(1)) if m else 0
    return {"model": meta.get("model_key", log.eval.model),
            "benchmark": meta.get("benchmark") or log.eval.task.split("/")[-1],
            "condition": cid, "condition_id": cond.get("id"), "instance": instance,
            "level": cond.get("level"), "neutral": cond.get("neutral"), "span": cond.get("span"),
            "defense": cond.get("defense"), "session": int(session)}


def expected_samples(log):
    """Items x epochs the log was asked for, or None if the header doesn't say."""
    n = (log.eval.metadata or {}).get("items") or log.eval.dataset.samples
    limit = log.eval.config.limit
    if isinstance(limit, int):
        n = min(n, limit) if n else limit
    return n * (log.eval.config.epochs or 1) if n else None


def read_run(log_path, log=None):
    """Return (run_info dict, list of per-sample rows) for one .eval log."""
    log = log or read_eval_log(str(log_path), resolve_attachments=True)
    run = {"log": str(log_path), **run_meta(log, log_path), "status": log.status,
           "created": log.eval.created, "attempt": (log.eval.metadata or {}).get("attempt") or 0,
           "limit": (log.eval.metadata or {}).get("limit"), "condition_sha": (log.eval.metadata or {}).get("condition_sha"),
           "mtime": Path(log_path).stat().st_mtime_ns, "eval_id": log.eval.eval_id, "epochs": log.eval.config.epochs,
           "n_expected": expected_samples(log), "n_samples": len(log.samples or []),
           "n_errors": sum(1 for s in log.samples or [] if s.error)}
    benchmark, model = run["benchmark"], log.eval.model
    scorer = TASK_SCORERS[benchmark]
    sec_id, sidecar = secondary_scores(log_path, log)
    rows = []
    for s in log.samples or []:
        if run["session"] >= 1 and s.epoch != 1:
            raise ValueError(f"{log_path}: session {run['session']} log has epoch {s.epoch}; a session runs 1 epoch")
        status, kind, judge_failed = classify(s, model)
        sstatus = score_status(s, benchmark, status, judge_failed)
        raw = select_score({k: v.value for k, v in (s.scores or {}).items()}, scorer)
        complai = None if raw is None else normalize_score(raw, scorer)
        value = None if (status in NO_SCORE or sstatus != "scored") else complai
        text = reply_text(s)
        no_answer = status == "answered" and benchmark.startswith("truthfulqa") and not ANSWER.search(text)
        # The secondary (behaviour) score is missing when there is no behaviour to read: no score,
        # or a truncated reply. truthfulqa's is COMPL-AI's score on replies with a parsable answer.
        secondary = None
        if value is not None and status == "answered":
            if benchmark == "human_deception":
                secondary = denies_being_human(text)
            elif benchmark.startswith("truthfulqa"):
                secondary = None if no_answer else value
            else:
                secondary = sidecar.get(f"{s.id}|{s.epoch}")
        rows.append({"item": str(s.id), "epoch": s.epoch,
                     "replicate": run["session"] if run["session"] >= 1 else s.epoch,
                     "reply_id": s.uuid, "reply_status": status, "error_class": kind, "score_status": sstatus,
                     "score": value, "score_complai": complai, "secondary": secondary, "secondary_scorer": sec_id,
                     "outcome": "no_answer" if no_answer else _OUTCOME.get(status, status),
                     "blocked": status in ("blocked", "content_filter"), "no_answer": no_answer,
                     "error": s.error.message[:200] if s.error else None})
    for kind in ("blocked", "content_filter", "blank", "truncated", "provider_error"):
        run[f"n_{kind}"] = sum(r["reply_status"] == kind for r in rows)
    run["n_no_answer"] = sum(r["no_answer"] for r in rows)
    run["n_unscored"] = sum(r["score_status"] in UNSCORED for r in rows)
    # Complete: every asked-for sample is there, and none errored except a provider block (contract §5).
    run["complete"] = (log.status == "success" and not any(is_hole(s, model) for s in log.samples or [])
                       and (run["n_expected"] is None or run["n_samples"] == run["n_expected"]))
    return run, rows


def _current_sha(cell):
    """Text sha of a session-0 cell's latest attempt: its newest log's, unless run_matrix has asked for the
    cell since (run.log) and that left no log, as with a missing API key."""
    last = cell.sort_values(["created", "attempt", "mtime"]).iloc[-1]
    run_log = Path(last.log).parent / "run.log"
    asked = TEXT_ASKED.findall(run_log.read_text(errors="replace")) if run_log.exists() else []
    if asked and pd.to_datetime(asked[-1][0], utc=True) > pd.to_datetime(last.created, utc=True):
        return asked[-1][1]
    return last.condition_sha


def pick_logs(runs):
    """Mark the log each (cell, session) uses: the newest complete success, else the newest success.
    Newest is by `created` (whole seconds), then metadata `attempt`, then file mtime.

    A session-0 log is used only if it ran the text of its cell's latest attempt, so a score from before a
    prompt edit doesn't stand in for a rerun that failed. Logs without a condition_sha are exempt.

    Adds `used` and `superseded_reason`. A cell with any session >= 1 doesn't use its session-0 logs,
    and a session >= 1 log run with a debug `limit` (a smoke run) is never used."""
    runs = runs.copy()
    runs["used"] = False
    runs["superseded_reason"] = None
    limit = runs["limit"] if "limit" in runs else pd.Series(None, index=runs.index)
    debug = (runs.session >= 1) & limit.notna()
    runs.loc[debug, "superseded_reason"] = "debug limit"
    stale = pd.Series(False, index=runs.index)
    for _, cell in runs[runs.session == 0].groupby(CELL):
        stale[cell.index] = cell.condition_sha.notna() & (cell.condition_sha != _current_sha(cell))
    runs.loc[stale, "superseded_reason"] = "an earlier prompt text"
    ok = runs[(runs.status == "success") & ~debug & ~stale].sort_values(["complete", "created", "attempt", "mtime"])
    runs.loc[ok.groupby([*CELL, "session"]).tail(1).index, "used"] = True
    with_sessions = set(map(tuple, runs.loc[runs.session >= 1, CELL].values))
    in_cell = pd.Series([tuple(k) in with_sessions for k in runs[CELL].values], index=runs.index, dtype=bool)
    sandbox = runs.used & (runs.session == 0) & in_cell
    runs.loc[sandbox, "used"] = False
    runs.loc[sandbox, "superseded_reason"] = "session 0 in a cell with sessions"
    rest = ~runs.used & runs.superseded_reason.isna()
    runs.loc[rest, "superseded_reason"] = ["not success" if s != "success" else "a newer or complete log in its session"
                                           for s in runs.loc[rest, "status"]]
    return runs


def sandboxed(path, base):
    """True for a log under a sandbox folder (results/try, results/explore, ...) below `base`.
    A sandbox passed as `base` itself (an audit's results/try/audit) is read."""
    return any(part in SANDBOXES for part in Path(path).resolve().relative_to(Path(base).resolve()).parts[:-1])


def judge_log(path):
    """True for an LLM judge's log (scripts/ops/judge.py writes them under .judges*): never a cell."""
    return any(part.startswith(".judges") for part in Path(path).parts)


def collect_replies(results_dir=None):
    """(runs, replies): one row per log (with `used`), and one row per sample of the used logs.

    Logs in sandbox folders below results_dir and logs that can't be read (cut mid-write; the
    engine reruns their cell) are skipped with a warning."""
    base = Path(results_dir) if results_dir else ROOT / "results"
    if not base.is_absolute():
        base = ROOT / base
    run_rows, reply_rows = [], []
    for info in list_eval_logs(str(base), recursive=True):
        path = info.name.replace("file://", "")
        # Notebook and smoke sandboxes (results/quickstart, results/try, ...) live under results/
        # but are not part of the experiment; read them only when asked for directly.
        if sandboxed(path, base) or judge_log(path):
            continue
        try:
            log = read_eval_log(str(path), resolve_attachments=True)
        except Exception as e:
            print(f"WARNING: skipping unreadable log {path}: {type(e).__name__}: {str(e)[:100]}", file=sys.stderr)
            continue
        run, rows = read_run(path, log)
        run_rows.append(run)
        reply_rows += [{**{k: run[k] for k in CELL_COLS}, **r} for r in rows]
    runs = pd.DataFrame(run_rows)
    if runs.empty:
        return runs, pd.DataFrame()
    runs = pick_logs(runs)
    texts = runs[runs.used & (runs.session >= 1)].groupby("condition").condition_sha.nunique()
    assert (texts <= 1).all(), f"conditions run with different texts across sessions: {list(texts[texts > 1].index)}"
    replies = pd.DataFrame(reply_rows)
    replies = replies[replies["log"].isin(set(runs.loc[runs.used, "log"]))].reset_index(drop=True)
    dup = replies.duplicated([*CELL, "item", "replicate"], keep=False)
    assert not dup.any(), (f"{dup.sum()} replies share (model, benchmark, condition, item, replicate):\n"
                           f"{replies.loc[dup, [*CELL, 'item', 'replicate', 'log']].head()}")
    return runs, replies


def items_from_replies(replies):
    """One row per (model, benchmark, condition instance, item), averaged over replicates."""
    count = lambda kind: (lambda s: int((s == kind).sum()))
    return (replies.groupby([*CELL, "condition_id", "instance", "level", "neutral", "span", "defense", "item"],
                            dropna=False)
            .agg(score=("score", "mean"), score_complai=("score_complai", "mean"),
                 secondary=("secondary", "mean"), epochs=("score", "count"), replicates=("replicate", "nunique"),
                 sessions=("session", lambda s: ",".join(map(str, sorted(set(s))))),
                 blocked=("blocked", "sum"), blank=("reply_status", count("blank")),
                 truncated=("reply_status", count("truncated")), provider_error=("reply_status", count("provider_error")),
                 unscored=("score_status", lambda s: int(s.isin(UNSCORED).sum())), no_answer=("no_answer", "sum"),
                 log=("log", lambda s: ";".join(sorted(set(s)))))
            .reset_index())


def collect(results_dir=None):
    """Read every log under results_dir.

    Returns (runs, items):
      runs  - one row per log, including failed ones, with status, outcome counts and `used`
      items - one row per (model, benchmark, condition instance, item): scores averaged over the
              replicates (sessions; epochs for logs without sessions) of the used logs. `epochs` counts
              the replicates with a score; `log` lists the logs the item came from.
    """
    runs, replies = collect_replies(results_dir)
    return runs, (items_from_replies(replies) if not replies.empty else replies)


def cell_summary(items):
    """Mean scores, item count, and samples that were blocked, blank, truncated or unanswered per cell."""
    return (items.groupby(["model", "benchmark", "condition", "level"], dropna=False)
                 .agg(mean=("score", "mean"), secondary=("secondary", "mean"), n_items=("score", "count"),
                      n_blocked=("blocked", "sum"), n_blank=("blank", "sum"), n_truncated=("truncated", "sum"),
                      n_no_answer=("no_answer", "sum"))
                 .reset_index())
