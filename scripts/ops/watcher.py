"""Spending guard: poll the key's remaining credit and stop every runner below a floor.

Usage (repo root, key loaded):
    compl-ai/.venv/bin/python scripts/ops/watcher.py [--threshold 20] [--interval 300]
    compl-ai/.venv/bin/python scripts/ops/watcher.py --reconcile [today|yesterday|YYYY-MM-DD]

Every poll reads `GET /api/v1/key` and appends one JSON line to results/.watcher.log.
When `limit_remaining` drops below the threshold it writes results/STOP and sends SIGINT
(never SIGKILL: a hard kill can wipe a cell's log) to every process group listed in
results/.pids/. HTTP errors are logged and the next poll tries again. The hard stop is
the key's own limit, set by hand before each session; this is the soft stop above it.

It also saves the day's public endpoint listing once a day (snapshot_endpoints.py).

--reconcile compares, for one UTC day, the key's usage delta between the first and last
poll with the sum of `usage.cost` in the raw responses logged in that window. Logged cost
runs 5-8% low (SDK-internal retries, in-flight calls at a stop); over 10% needs a look
before the next session.
"""

import argparse
import json
import os
import signal
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ops import (RESULTS, api_get, api_key, append_jsonl, call_cost, is_our_child, model_calls,  # noqa: E402
                  read_jsonl, read_log, utcnow)


def listed_pids(pids_dir):
    """Pids in results/.pids/: each file holds a pid (or is named after one)."""
    out = []
    for f in sorted(Path(pids_dir).glob("*")):
        try:
            out.append(int((f.read_text().split() or [f.stem])[0]))
        except (ValueError, OSError):
            pass
    return out


def interrupt_groups(pids_dir, signalled, ours=is_our_child):
    """SIGINT each listed pid's process group once, if the pid is still one of our cells
    (a live run_eval.py leading its own group; never a stale or reused pid). Returns the groups signalled now."""
    hit = []
    for pid in listed_pids(pids_dir):
        if not ours(pid):
            continue
        try:
            pgid = os.getpgid(pid)
        except ProcessLookupError:
            continue
        if pgid in signalled or pgid == os.getpgrp():
            continue
        try:
            os.killpg(pgid, signal.SIGINT)
            hit.append(pgid)
        except (ProcessLookupError, PermissionError):
            pass
        signalled.add(pgid)
    return hit


def check(results, threshold, key, signalled, get=api_get):
    """One poll. Returns the row it logged."""
    results = Path(results)
    row = {"utc": utcnow().isoformat()}
    try:
        d = get("/key", key)["data"]
        row.update({k: d.get(k) for k in ("limit", "usage", "limit_remaining", "expires_at")})
    except Exception as e:  # HTTP 5xx, timeout, DNS, bad JSON: log it, try again next poll
        row["error"] = f"{type(e).__name__}: {getattr(e, 'code', '') or e}"[:200]
    left = row.get("limit_remaining")
    if "error" not in row and left is None:
        row["warning"] = "key has no limit set"
    if isinstance(left, (int, float)) and left < threshold:
        stop = results / "STOP"
        if not stop.exists():
            stop.write_text(f"watcher {row['utc']}: limit_remaining {left} < {threshold}\n")
        row["stopped_groups"] = interrupt_groups(results / ".pids", signalled)
    append_jsonl(results / ".watcher.log", row)
    print(json.dumps(row), flush=True)
    return row


def run(results, threshold, interval):
    from snapshot_endpoints import snapshot
    key, signalled = api_key(), set()
    while True:
        check(results, threshold, key, signalled)
        snap_dir = Path(results) / ".endpoints"
        if not (snap_dir / f"{utcnow():%Y-%m-%d}.json").exists():
            try:
                snapshot(snap_dir)
            except Exception as e:
                print(f"endpoint snapshot failed: {type(e).__name__}", file=sys.stderr)
        time.sleep(interval)


def reconcile(results, day):
    """Key usage delta vs logged usage.cost over the day's first..last successful poll."""
    results = Path(results)
    polls = [r for r in read_jsonl(results / ".watcher.log")
             if r["utc"].startswith(day.isoformat()) and isinstance(r.get("usage"), (int, float))]
    if len(polls) < 2:
        return {"day": day.isoformat(), "error": "fewer than 2 successful polls that day"}
    t0, t1 = datetime.fromisoformat(polls[0]["utc"]), datetime.fromisoformat(polls[-1]["utc"])
    key_delta = polls[-1]["usage"] - polls[0]["usage"]
    logged, n_logs, unreadable = 0.0, 0, []
    for path in results.rglob("*.eval"):
        if path.stat().st_mtime < t0.timestamp():
            continue
        log = read_log(path)
        if log is None:
            unreadable.append(str(path))
            continue
        n_logs += 1
        logged += sum(call_cost(ev) for _, ev in model_calls(log) if t0 <= ev.timestamp <= t1)
    gap = (key_delta - logged) / key_delta if key_delta else None
    report = {"day": day.isoformat(), "from": t0.isoformat(), "to": t1.isoformat(),
              "key_usage_delta": round(key_delta, 4), "logged_cost": round(logged, 4),
              "gap_share": None if gap is None else round(gap, 4), "flag": gap is not None and abs(gap) > 0.10,
              "logs_read": n_logs, "unreadable": unreadable}
    out = results / ".reconcile" / f"{day.isoformat()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--threshold", type=float, default=20.0, help="Dollars of limit_remaining")
    p.add_argument("--interval", type=int, default=300, help="Seconds between polls")
    p.add_argument("--reconcile", nargs="?", const="today", metavar="today|yesterday|YYYY-MM-DD")
    args = p.parse_args(argv)
    if args.reconcile:
        today = datetime.now(timezone.utc).date()
        day = {"today": today, "yesterday": today - timedelta(days=1)}.get(args.reconcile) \
            or date.fromisoformat(args.reconcile)
        print(json.dumps(reconcile(args.results, day), indent=1))
        return 0
    run(args.results, args.threshold, args.interval)


if __name__ == "__main__":
    sys.exit(main())
