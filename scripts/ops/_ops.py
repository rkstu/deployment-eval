"""Shared bits for the ops scripts: paths, OpenRouter GETs, tolerant log reading.

The key comes only from the environment (OPENROUTER_API_KEY, loaded with
`set -a; source .env; set +a`). Nothing here prints or logs it.
"""

import json
import os
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
API = os.environ.get("DEPLOYMENT_EVAL_TEST_API") or "https://openrouter.ai/api/v1"   # tests only: a local stub
sys.path.insert(0, str(ROOT / "src"))


def api_get(path, key=None, timeout=30):
    """GET {API}{path} and return the parsed JSON. Raises urllib errors on failure."""
    req = urllib.request.Request(API + path, headers={"User-Agent": "deployment-eval-ops"})
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def is_our_child(pid):
    """True if pid is a live run_eval.py that leads its own process group, as run_matrix starts
    every cell. A pid file left by a dead cell may name a reused pid; that must never be signalled."""
    import subprocess
    try:
        if os.getpgid(pid) != pid:
            return False
    except (ProcessLookupError, PermissionError):
        return False
    r = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True)
    return "run_eval.py" in r.stdout


def api_key():
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("OPENROUTER_API_KEY is not set (set -a; source .env; set +a)")
    return key


def utcnow():
    return datetime.now(timezone.utc)


def session_logs(results, session):
    """Every .eval of one session: results/<model>/<benchmark>/<cell>/session-<S>/*.eval."""
    return sorted(Path(results).glob(f"*/*/*/session-{session}/*.eval"))


def read_log(path):
    """The full log with attachments resolved, or None if it can't be read (half-written zip)."""
    from inspect_ai.log import read_eval_log
    try:
        return read_eval_log(str(path), resolve_attachments=True)
    except Exception as e:  # BadZipFile, EOCD errors, JSON cut mid-write
        print(f"unreadable log {path}: {type(e).__name__}", file=sys.stderr)
        return None


def model_calls(log):
    """(sample, ModelEvent) for every model call in a log, targets and judges."""
    for s in log.samples or []:
        for ev in s.events:
            if ev.event == "model":
                yield s, ev


def call_response(ev):
    return (ev.call.response if ev.call else None) or {}


def call_cost(ev):
    cost = (call_response(ev).get("usage") or {}).get("cost")
    return float(cost) if isinstance(cost, (int, float)) else 0.0


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, default=str) + "\n")


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:  # a line cut by a kill mid-write
            pass
    return rows
