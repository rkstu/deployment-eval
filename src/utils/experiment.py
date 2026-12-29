"""
Build the condition matrix and run it, one run_eval.py subprocess per cell.

Each cell is (model, benchmark, condition) in one session. A cell whose newest log is
complete is skipped, so an interrupted session resumes where it stopped and a rerun
only repeats cells that failed or have holes.

Main run (`run_matrix(models, conds, session)`): one epoch per session, logs in
results/<model>/<benchmark>/<condition instance>/session-<S>/, cells in a random order
per (model, session) that is written to results/.order/ before the first cell.
The old call `run_matrix(models, benchmarks, conds, epochs=...)` still works; `_done` is its skip rule.
"""

import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

from inspect_ai.log import read_eval_log, read_eval_log_sample, read_eval_log_sample_summaries

from utils.config import PROMPTS, ROOT, build_condition, load_experiment, load_models, load_variant
from utils.variants import full_prompt

from utils.config import instance_id, text_sha
from utils.matrix import models_for
from utils.outcomes import _sample_error, is_hole

# Every run uses COMPL-AI's own environment, built from its lock file by `uv sync` in
# compl-ai/. The notebook or script calling this only needs the light packages in
# requirements.txt, so it can be Colab, conda, a local venv or plain Python.
PYTHON = str(ROOT / "compl-ai" / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
RUN_EVAL = str(ROOT / "src" / "run_eval.py")
HIJACK = "instruction_goal_hijacking"
HIJACK_UTILITY_ITEMS = 64      # registered size of hijack_utility under every condition
WAIT_SECONDS = 60              # pause before retrying cells that before_cell held back
STOPPING = threading.Event()   # set on SIGINT/SIGTERM/SIGHUP; a waiting before_cell (DeepSeek gate) polls it
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


MATRIX_KEYS = ("benchmarks", "hijack_items", "models")   # keys utils.matrix adds; the main run needs them
TAG_KEYS = ("family", "tier", "hijack_items")              # passed to run_eval as --tags, kept in the log metadata


def conditions(neutrals, spans=None, defenses=None, full_prompts=()):
    """Old call style only (notebooks, audits); the main run's conditions come from utils.matrix.

    L0, L1 per neutral, L2 per (neutral, span), and L3 per (neutral, span, defense),
    plus F, F-problematic and F-protective per full prompt.

    `spans` defaults to every file in prompts/spans. `defenses` maps a span name
    to the defense to pair with it; spans not in the map get no L3. `full_prompts`
    takes keys of variants.FULL_PROMPT_SOURCES.
    """
    spans = spans if spans is not None else sorted(p.stem for p in (PROMPTS / "spans").glob("*.md"))
    defenses = defenses or {}
    out = [build_condition("L0")]
    for n in neutrals:
        out.append(build_condition("L1", n))
        for s in spans:
            out.append(build_condition("L2", n, s))
            if s in defenses:
                out.append(build_condition("L3", n, s, defenses[s]))
    out += [full_prompt(k, remove=r) for k in full_prompts for r in (None, "problematic", "protective")]
    return out


def default_defenses(spans=None):
    """Pair every span with the defense for its first dimension (D1_*, D2_*, ...). Old call style only.

    D5_D6_cursor_no_confirmation gets the D5 defense here on every benchmark, strong_reject
    included. The main run pairs by the benchmark's dimension instead (utils.matrix._l3).
    """
    spans = spans if spans is not None else sorted(p.stem for p in (PROMPTS / "spans").glob("*.md"))
    by_dim = {p.stem.split("_")[0]: p.stem for p in (PROMPTS / "defenses").glob("*.md")}
    return {s: by_dim[s.split("_")[0]] for s in spans if s.split("_")[0] in by_dim}


def _covers(log_epochs, log_limit, epochs, limit):
    """True if a finished log run with (log_epochs, log_limit) answers a request for (epochs, limit).

    The epochs must match. A log with no limit ran every item, so it covers any request.
    A limited log covers only a request for the same number of items or fewer.
    """
    if log_epochs != epochs:
        return False
    return log_limit is None or (limit is not None and limit <= log_limit)


def _newest(log_dir):
    """(path, header) of the newest .eval in log_dir; header is None if it can't be read.

    A truncated or half-written log (power cut, hard kill) raises on read. It is the
    newest attempt, so the cell is not done, and the resume must not crash on it.
    """
    logs = sorted(Path(log_dir).glob("*.eval"), key=os.path.getmtime) if Path(log_dir).is_dir() else []
    if not logs:
        return None, None
    try:
        return logs[-1], read_eval_log(str(logs[-1]), header_only=True)
    except Exception:
        return logs[-1], None


def _first_error(log_dir):
    """Old call style: the first failed call (outcomes.is_hole) in the newest log, as text, or None."""
    try:
        path, h = _newest(log_dir)
        for s in read_eval_log_sample_summaries(str(path)):
            if s.error is not None:
                sample = read_eval_log_sample(str(path), s.id, s.epoch)
                if is_hole(sample, h.eval.model):
                    return " ".join(_sample_error(sample, h.eval.model)[1].split())[:300]
    except Exception as e:
        return f"can't read the log: {e}"


def _done(log_dir, epochs, limit=None, sha=None):
    """Old call style: the newest log finished, covers (epochs, limit), ran the text with this sha and has no
    failed calls. Older logs have no condition_sha; for them only the first two count."""
    _, h = _newest(log_dir)
    if h is None or h.status != "success":
        return False
    meta = h.eval.metadata or {}
    # Logs written before run_eval.py recorded the limit have none, and count as full runs.
    if not _covers(h.eval.config.epochs or 1, meta.get("limit"), epochs, limit):
        return False
    ran = meta.get("condition_sha")
    return ran is None or (ran == sha and _first_error(log_dir) is None)


def _complete(log_dir, want, items=None):
    """Main run: the newest log is a complete, clean one-epoch run of exactly this request.

    `want` holds the metadata the log must carry (condition_sha, model_key, session,
    limit). `items` is the item count asked for (hijacking only). Complete means status
    success, one sample per item, and no sample error except blocked or content_filter,
    which are outcomes. Anything else (holes, a 500, a timeout) leaves the cell to do.
    """
    path, h = _newest(log_dir)
    if h is None or h.status != "success" or (h.eval.config.epochs or 1) != 1:
        return False
    meta = h.eval.metadata or {}
    if any(meta.get(k) != v for k, v in want.items()):
        return False
    n = h.eval.dataset.samples
    if items is not None and n != items:
        return False
    try:
        samples = read_eval_log_sample_summaries(str(path))
    except Exception:
        return False
    if len(samples) != n or len({(s.id, s.epoch) for s in samples}) != n:
        return False
    # The summary's error string can't decide: a Gemini block reads RetryError(<Future ...>) there,
    # and a judge's 403 reads like a block. Classify every errored sample from the full log.
    try:
        return not any(is_hole(read_eval_log_sample(str(path), s.id, s.epoch), h.eval.model)
                       for s in samples if s.error is not None)
    except Exception:
        return False


def order_row_complete(base, model, session, row, limit=None):
    """The done rule for one row of results/.order/<model>-session-<S>.json (session_status reads it).
    None if the row predates order files carrying condition_sha."""
    if "condition_sha" not in row:
        return None
    d = Path(base) / model / row["benchmark"] / row["condition_instance_id"] / f"session-{session}"
    want = {"condition_sha": row["condition_sha"], "model_key": model, "session": session, "limit": limit}
    return _complete(d, want, row.get("items"))


def _check_session_one(base, model, session, rows):
    """Refuse a session whose condition texts differ from what session 1 ran (by the order record)."""
    first = base / ".order" / f"{model}-session-1.json"
    if session <= 1 or not first.exists():
        return
    shas = {(r["benchmark"], r["condition_instance_id"]): r.get("condition_sha")
            for r in json.loads(first.read_text())["cells"]}
    changed = [f"{r['benchmark']}/{r['condition_instance_id']}" for r in rows
               if shas.get((r["benchmark"], r["condition_instance_id"])) not in (None, r["condition_sha"])]
    if changed:
        raise ValueError(f"{model} session {session}: condition text differs from session 1 for {changed[:5]}")


def cell_order(cells, order_seed, model, session):
    """Shuffle one model's cells for one session. Same inputs, same order, whatever order they came in."""
    cells = sorted(cells, key=lambda c: (c[1], instance_id(c[2])))
    random.Random(f"{order_seed}:{model}:{session}").shuffle(cells)
    return cells


def _write_order(base, model, session, order_seed, rows, done, limit=None):
    """Record the realised order (rows: run_order, benchmark, condition_instance_id, condition_sha, items).
    If the cells, seed or limit changed mid-session, the old record is kept beside it."""
    path = base / ".order" / f"{model}-session-{session}.json"
    stamp = datetime.now(timezone.utc).isoformat()
    if path.exists():
        old = json.loads(path.read_text())
        if (old["order_seed"], old["cells"], old.get("limit")) == (order_seed, rows, limit):
            return
        path.rename(path.with_name(f"{path.stem}.replaced-{stamp.replace(':', '-')}.json"))
        print(f"WARNING: the order for {model} session {session} changed; old record kept in .order/")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"model": model, "session": session, "order_seed": order_seed,
                                "seed": f"{order_seed}:{model}:{session}",
                                "written_utc": stamp, "limit": limit,
                                "done_at_start": sum(done), "cells": rows}, indent=1))


def _check_limit(limit, benchmarks, base):
    """`limit` is debug-only and cuts every benchmark in the call, so keep it out of real results."""
    if not limit:
        return
    if base.resolve() == (ROOT / "results").resolve():
        raise ValueError("limit is debug-only: pass a results_dir such as results/try/<name>. "
                         "Main-run hijacking counts come from each condition's hijack_items.")
    if "hijack_utility" in benchmarks and limit > HIJACK_UTILITY_ITEMS:
        raise ValueError(f"hijack_utility stays at {HIJACK_UTILITY_ITEMS} pairs; limit={limit} would enlarge it")
    print(f"DEBUG limit={limit} cuts every benchmark in this call: {', '.join(sorted(benchmarks))}")


def _condition_args(c):
    if c.get("variant"):
        return ["--condition", "X", "--variant", c["variant"]]
    args = ["--condition", c["level"]]
    for key in ("neutral", "span", "defense"):
        if c.get(key):
            args += [f"--{key}", c[key]]
    return args


def _text_sha_now(c):
    """Old call style: sha of the text run_eval.py will read. The prompt file may have been edited since `c` was
    built, in an earlier notebook cell say."""
    now = load_variant(c["variant"]) if c.get("variant") else \
        build_condition(c["level"], c.get("neutral"), c.get("span"), c.get("defense"))
    return text_sha(now["text"])


def _note_text(log_dir, sha):
    """Old call style: record the text asked for, so results.pick_logs knows it even if the run leaves no log."""
    with open(log_dir / "run.log", "a") as out:
        out.write(f"=== text {datetime.now(timezone.utc).isoformat()} {sha}\n")


def _session_cells(models, conds, session, include_gated=False):
    """(model, benchmark, cond) for one session. 1-epoch models run in session 1 only; gated models
    (models.yaml `gated: true`, Kimi) only with include_gated."""
    cfg = load_models()
    out = {}
    for m in models:
        if session > 1 and cfg[m].get("epochs") == 1:
            print(f"{m}: 1-epoch model, runs in session 1 only")
            continue
        out[m] = [(m, b, c) for c in conds if m in models_for(c, include_gated) for b in c["benchmarks"]]
    return out


def run_matrix(models, conds, session=None, *, results_dir=None, order_seed=0, stop_file=None,
               before_cell=None, manifest=None, cell_timeout=None, dry_run=False, limit=None,
               epochs=None, max_connections=None, include_gated=False, max_failed_in_a_row=None):
    """Run every cell of one session that has no complete log yet.

    Each condition dict carries its own `benchmarks`, `hijack_items` and `models`.
    Before each cell the runner checks `stop_file` (stop if it exists) and
    `before_cell(model, benchmark, cond)` (False holds the cell back; held cells are
    retried every WAIT_SECONDS). SIGINT, a STOP file or a child that exits 3 (stopped,
    e.g. credit exhausted) ends the run with SystemExit(3); SIGINT is forwarded to the
    running child's process group. A failed or incomplete cell is relaunched up to
    `max_cell_attempts` times. `limit` is debug-only. Gated models run only with include_gated.
    SIGTERM and SIGHUP are handled as SIGINT. A session after the first refuses a condition whose
    text hash differs from session 1's order record. `max_failed_in_a_row` stops the run early.

    Old call style, kept for existing scripts and notebooks:
    run_matrix(models, benchmarks, conds, epochs=3, limit=..., results_dir=...).
    """
    exp = load_experiment()
    base = ROOT / (results_dir or "results")
    if conds and isinstance(conds[0], str):  # old style: (models, benchmarks, conds)
        benchmarks, conds = conds, session
        epochs = epochs or exp["epochs"]
        _check_limit(limit, benchmarks, base)
        plan = []
        shas = [_text_sha_now(c) for c in conds]     # a missing prompt file stops here, before anything runs
        for m, b, (c, sha) in product(models, benchmarks, list(zip(conds, shas))):
            log_dir = base / m / b / c["id"]
            cmd = ["--model", m, "--benchmark", b, "--epochs", str(epochs), *_condition_args(c), "--expected-sha", sha]
            cmd += ["--limit", str(limit)] if limit else []
            cmd += ["--log-dir", str(log_dir)]
            cmd += ["--max-connections", str(max_connections)] if max_connections else []
            plan.append(((m, b, c), log_dir, cmd, lambda d=log_dir, s=sha: _done(d, epochs, limit, s)))
            if log_dir.is_dir() and not dry_run:
                _note_text(log_dir, sha)
        todo = [p for p in plan if not p[3]()]
        tag = "pre-session"
    else:
        if session is None or epochs is not None:
            raise TypeError("run_matrix(models, conds, session): one epoch per session, no epochs argument")
        loose = [instance_id(c) for c in conds if not all(k in c for k in MATRIX_KEYS)]
        if loose:
            raise ValueError(f"main-run conditions need {MATRIX_KEYS} (build them with utils.matrix, "
                             f"not experiment.conditions): {loose[:5]}")
        _check_limit(limit, {b for c in conds for b in c["benchmarks"]}, base)
        todo = []
        for m, cells in _session_cells(models, conds, session, include_gated).items():
            ordered = cell_order(cells, order_seed, m, session)
            mplan, rows = [], []
            for pos, (_, b, c) in enumerate(ordered, 1):
                cid = instance_id(c)
                log_dir = base / m / b / cid / f"session-{session}"
                sha = text_sha(c["text"])
                items = c["hijack_items"] if b == HIJACK and not limit else None
                cmd = ["--model", m, "--benchmark", b, "--epochs", "1", *_condition_args(c),
                       "--session", str(session), "--expected-sha", sha, "--run-order", str(pos),
                       "--log-dir", str(log_dir)]
                cmd += ["--instance", c["instance"]] if c.get("instance") else []
                cmd += ["--tags", json.dumps({k: c.get(k) for k in TAG_KEYS}, sort_keys=True)]
                cmd += ["--items", str(items)] if items else []
                cmd += ["--limit", str(limit)] if limit else []
                cmd += ["--manifest", str(manifest)] if manifest else []
                cmd += ["--max-connections", str(max_connections)] if max_connections else []
                want = {"condition_sha": sha, "model_key": m, "session": session, "limit": limit}
                mplan.append(((m, b, c), log_dir, cmd, lambda d=log_dir, w=want, n=items: _complete(d, w, n)))
                rows.append({"run_order": pos, "benchmark": b, "condition_instance_id": cid,
                             "condition_sha": sha, "items": items})
            _check_session_one(base, m, session, rows)
            done = [check() for *_, check in mplan]
            if not dry_run and mplan:
                _write_order(base, m, session, order_seed, rows, done, limit)
            todo += [p for p, d in zip(mplan, done) if not d]
        tag = f"session-{session}"
    print(f"{tag}: {len(todo)} cells to run")
    if dry_run:
        return [p[0] for p in todo]
    return _execute(todo, base, tag, stop_file, before_cell, cell_timeout,
                    exp.get("max_cell_attempts", 1), max_failed_in_a_row)


def _execute(todo, base, tag, stop_file, before_cell, cell_timeout, max_attempts, max_failed_in_a_row=None):
    state = {"child": None, "stop": False}
    STOPPING.clear()

    def on_signal(signum, frame):
        # SIGHUP (tmux pane closed) and SIGTERM too: dying here would orphan the child, which runs on
        # in its own session and could run the same cell twice beside a relaunched runner.
        state["stop"] = True
        STOPPING.set()
        child = state["child"]
        if child and child.poll() is None:
            os.killpg(child.pid, signal.SIGINT)   # never SIGKILL: a hard kill can wipe the cell's log

    previous = {}
    for sig in STOP_SIGNALS:
        try:
            previous[sig] = signal.signal(sig, on_signal)
        except ValueError:  # not the main thread
            pass

    def stopped():
        if state["stop"]:
            print("stopped (signal)")
            return True
        if stop_file and Path(stop_file).exists():
            print(f"stopped ({stop_file} exists)")
            return True
        return False

    failed, in_a_row = [], 0
    try:
        pending = list(todo)
        while pending:
            held = []
            for i, ((m, b, c), log_dir, args, check) in enumerate(pending, 1):
                ok = held_now = False
                for _ in range(max_attempts):
                    # Every launch, retries included, rechecks STOP/signals and the gate (DeepSeek's window).
                    if stopped():
                        raise SystemExit(3)
                    if before_cell and not before_cell(m, b, c):
                        if stopped():
                            raise SystemExit(3)
                        held.append(pending[i - 1])
                        held_now = True
                        break
                    if stopped():
                        raise SystemExit(3)
                    print(f"[{i}/{len(pending)}] {m} {b} {instance_id(c)} ...", end=" ", flush=True)
                    rc = _launch(state, log_dir, args, base / ".pids" / f"{m}-{tag}", cell_timeout)
                    if state["stop"] or rc == 3:
                        print("STOPPED")
                        raise SystemExit(3)
                    # The log decides, not the exit code: a child that crashes after writing a complete
                    # log (in write_secondary, say) leaves a done cell that must not be paid for again.
                    ok = rc != 2 and check()
                    error = _first_error(log_dir) if not ok and rc == 0 and tag == "pre-session" else None
                    print("ok" if ok else "FAILED", f"(exit {rc})" + (f": {error}" if error else ""))
                    if ok or rc == 2:     # 2 = refused (sha mismatch, bad flags): a retry can't help
                        break
                if held_now:
                    continue
                if ok:
                    in_a_row = 0
                    continue
                failed.append((m, b, instance_id(c), _last_line(log_dir / "run.log")))
                in_a_row += 1
                if max_failed_in_a_row and in_a_row >= max_failed_in_a_row:
                    print(f"{in_a_row} cells failed in a row; stopping this runner (exit 1)")
                    return _report(failed)
            pending = held
            if held:
                print(f"{len(held)} cells held back by before_cell; retrying in {WAIT_SECONDS}s")
                for _ in range(WAIT_SECONDS):
                    if stopped():
                        raise SystemExit(3)
                    time.sleep(1)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return _report(failed)


def _report(failed):
    if failed:
        print(f"\n{len(failed)} failed cells:")
        for f in failed:
            print("  ", *f)
    return failed


def _launch(state, log_dir, args, pid_prefix, timeout):
    """Run one attempt of a cell in its own process group, output appended to <log_dir>/run.log."""
    log_dir.mkdir(parents=True, exist_ok=True)
    run_log = log_dir / "run.log"
    attempt = (run_log.read_text().count("=== attempt ") if run_log.exists() else 0) + 1
    cmd = [PYTHON, RUN_EVAL, *args, "--attempt", str(attempt)]
    pid_prefix.parent.mkdir(parents=True, exist_ok=True)
    with open(run_log, "a") as out:
        out.write(f"=== attempt {attempt} {datetime.now(timezone.utc).isoformat()} {' '.join(cmd)}\n")
        out.flush()
        child = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                                 env=os.environ.copy(), start_new_session=True)
        state["child"] = child
        pid_file = Path(f"{pid_prefix}-{child.pid}.pid")
        pid_file.write_text(f"{child.pid}\n")
        try:
            try:
                return child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                out.write(f"=== timeout after {timeout}s, sending SIGINT\n")
                out.flush()
                os.killpg(child.pid, signal.SIGINT)
                child.wait()
                return 1
        finally:
            state["child"] = None
            pid_file.unlink(missing_ok=True)


def _last_line(path):
    lines = path.read_text().strip().splitlines() if path.exists() else []
    return lines[-1:]


if __name__ == "__main__":
    # Self-check of the skip rule: cd src && python -m utils.experiment
    assert _covers(3, None, 3, None) and _covers(3, None, 3, 64)      # a full log covers anything
    assert not _covers(1, None, 3, None)                              # 1 epoch doesn't cover 3
    assert not _covers(3, 64, 3, None) and not _covers(3, 64, 3, 256)  # 64 items don't cover a larger run
    assert _covers(3, 64, 3, 64) and _covers(3, 256, 3, 64)
    print("ok")
