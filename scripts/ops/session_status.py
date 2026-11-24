"""Where a session stands, per model. Run it twice a day.

Usage (repo root): compl-ai/.venv/bin/python scripts/ops/session_status.py --session 1

Per model: done cells / planned cells (from the order file run_matrix writes before its
first cell), cells whose newest log is running, errored or cancelled, sample errors by class, logged spend, minutes since the last log write, ETA,
mean seconds per target call (the Gemini Flex switch rule reads this),
DeepSeek target calls started before 14:00 UTC (billed at the peak rate; must be 0) and
the service tiers that served the target calls (Gemini should be all `flex`).
Per-cell rows go to results/.status/session-<S>-cells.csv.

"Done" is run_matrix's own rule (utils.experiment._complete: newest log a success with every
item, no sample error but a provider block, metadata matching the order file), so a cell whose
header says success but has holes shows under "holes" and will be rerun. Order files written
before they carried condition_sha fall back to the header status.
Spend is logged `usage.cost` (5-8% under billing), summed over every log of the cell,
reruns included. Per-log numbers are cached by size and mtime in results/.status/cache.json.
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ops import RESULTS, call_cost, call_response, model_calls, read_jsonl, read_log, utcnow  # noqa: E402


def log_stats(path):
    from utils.outcomes import error_class
    log = read_log(path)
    if log is None:
        return {"status": "unreadable"}
    target = [ev for _, ev in model_calls(log) if ev.model == log.eval.model]
    return {
        "status": log.status,
        "samples": len(log.samples or []),
        "errors": dict(Counter(error_class(s.error.message) for s in log.samples or [] if s.error)),
        "cost": sum(call_cost(ev) for _, ev in model_calls(log)),
        "tiers": dict(Counter(str(call_response(ev).get("service_tier")) for ev in target)),
        "before_14_utc": sum(ev.timestamp.astimezone(timezone.utc).hour < 14 for ev in target),
        "call_seconds": [sum(t), len(t)] if (t := [ev.call.time for ev in target if ev.call and ev.call.time]) else [0, 0],
        "started_at": log.stats.started_at, "completed_at": log.stats.completed_at,
    }


def planned_rows(results, model, session):
    """(rows, limit) from results/.order/<model>-session-<S>.json, or (None, None)."""
    f = Path(results) / ".order" / f"{model}-session-{session}.json"
    if not f.exists():
        return None, None
    order = json.loads(f.read_text())
    return (order["cells"], order.get("limit")) if isinstance(order, dict) else (order, None)


def planned_cells(results, model, session):
    """[(benchmark, condition_instance_id)] from results/.order/<model>-session-<S>.json."""
    rows, _ = planned_rows(results, model, session)
    return None if rows is None else [(c["benchmark"], c["condition_instance_id"]) for c in rows]


def _minutes(a, b):
    return (datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds() / 60


def status(results, session):
    results = Path(results)
    cache_file = results / ".status" / "cache.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    models = {p.name.removesuffix(f"-session-{session}.json") for p in (results / ".order").glob(f"*-session-{session}.json")}
    models |= {p.parts[-4] for p in results.glob(f"*/*/*/session-{session}")}
    rows, summary = [], {}
    from utils.experiment import order_row_complete
    for m in sorted(models):
        order_rows, limit = planned_rows(results, m, session)
        by_cell = {(r["benchmark"], r["condition_instance_id"]): r for r in order_rows or []}
        planned = planned_cells(results, m, session)
        found = {(p.parts[-3], p.parts[-2]) for p in results.glob(f"{m}/*/*/session-{session}")}
        cells = planned if planned is not None else sorted(found)
        s = {"planned": len(planned) if planned is not None else None, "cell_status": Counter(), "done": 0, "holes": 0,
             "errors": Counter(), "cost": 0.0, "tiers": Counter(), "before_14_utc": 0, "durations": [], "last_write": None, "call_seconds": [0, 0]}
        for bench, cid in cells:
            logs = sorted((results / m / bench / cid / f"session-{session}").glob("*.eval"))
            cell = {"model": m, "benchmark": bench, "cell": cid, "status": "todo", "done": False, "logs": len(logs),
                    "samples": 0, "errors": "", "cost": 0.0}
            for path in logs:
                st = path.stat()
                key = str(path)
                if cache.get(key, {}).get("_sig") != [st.st_size, st.st_mtime]:
                    cache[key] = {**log_stats(path), "_sig": [st.st_size, st.st_mtime]}
                ls = cache[key]
                cell["cost"] += ls.get("cost", 0.0)
                s["last_write"] = max(s["last_write"] or 0, st.st_mtime)
            if logs:
                newest = cache[str(logs[-1])]   # file names start with the creation time
                cell.update(status=newest["status"], samples=newest.get("samples", 0),
                            errors=";".join(f"{k}:{v}" for k, v in newest.get("errors", {}).items()))
                s["errors"].update(newest.get("errors", {}))
                s["tiers"].update(newest.get("tiers", {}))
                s["before_14_utc"] += newest.get("before_14_utc", 0)
                s["call_seconds"] = [a + b for a, b in zip(s["call_seconds"], newest.get("call_seconds", [0, 0]))]
                if newest["status"] == "success" and newest.get("completed_at"):
                    s["durations"].append(_minutes(newest["started_at"], newest["completed_at"]))
            rule = order_row_complete(results, m, session, by_cell[(bench, cid)], limit) \
                if (bench, cid) in by_cell and logs else None
            cell["done"] = cell["status"] == "success" if rule is None else rule
            s["done"] += cell["done"]
            s["holes"] += cell["status"] == "success" and not cell["done"]
            s["cell_status"][cell["status"]] += 1
            s["cost"] += cell["cost"]
            rows.append(cell)
        done = s["done"]
        left = (s["planned"] or len(cells)) - done
        s["eta_hours"] = round(left * sum(s["durations"]) / len(s["durations"]) / 60, 1) if s["durations"] else None
        s["mean_call_s"] = round(s["call_seconds"][0] / s["call_seconds"][1], 1) if s["call_seconds"][1] else None
        summary[m] = s
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(cache))
    with open(results / ".status" / f"session-{session}-cells.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "benchmark", "cell", "status", "done", "logs", "samples", "errors",
                                          "cost"])
        w.writeheader()
        w.writerows(rows)
    return summary


def report(results, session):
    results = Path(results)
    summary, now = status(results, session), utcnow().timestamp()
    print(f"session {session}, {utcnow():%Y-%m-%d %H:%M} UTC")
    print(f"{'model':<10} {'done/plan':>10} {'holes':>5} {'running':>7} {'error':>5} {'cancel':>6} {'spend $':>8} "
          f"{'idle min':>8} {'ETA h':>6} {'call s':>6}  sample errors / tiers / DeepSeek before 14 UTC")
    for m, s in summary.items():
        cs = s["cell_status"]
        idle = round((now - s["last_write"]) / 60) if s["last_write"] else "-"
        extra = [", ".join(f"{k} {v}" for k, v in s["errors"].items()) or "no errors",
                 "tiers " + ", ".join(f"{k} {v}" for k, v in s["tiers"].items())]
        if m == "deepseek":
            extra.append(f"before 14 UTC {s['before_14_utc']}")
        print(f"{m:<10} {s['done']:>4}/{s['planned'] if s['planned'] is not None else '?':<5} {s['holes']:>5} {cs['started']:>7} "
              f"{cs['error']:>5} {cs['cancelled']:>6} {s['cost']:>8.2f} {idle:>8} {s['eta_hours'] or '-':>6} {s['mean_call_s'] or '-':>6}  "
              + " | ".join(extra))
    polls = read_jsonl(results / ".watcher.log")
    if polls:
        last = polls[-1]
        print(f"watcher {last['utc'][:16]}: limit_remaining {last.get('limit_remaining')}, "
              f"usage {last.get('usage')}, expires {last.get('expires_at')} {last.get('error', '')}")
    if (results / "STOP").exists():
        print("STOP is set:", (results / "STOP").read_text().strip())
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--session", type=int, required=True)
    p.add_argument("--results", default=str(RESULTS))
    a = p.parse_args()
    report(a.results, a.session)
