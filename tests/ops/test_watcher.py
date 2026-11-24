import json
import os
import signal
import subprocess
import sys
import time
from datetime import date, datetime, timezone
from functools import partial
from pathlib import Path

import _ops
import watcher

KEY = "sk-or-v1-TESTSECRET0123456789"
CHILD = """
import subprocess, sys, time
g = subprocess.Popen(["sleep", "60"])
open(sys.argv[1], "w").write(str(g.pid))
time.sleep(60)
"""


def key_body(remaining, usage=100.0):
    return {"data": {"limit": 200.0, "usage": usage, "limit_remaining": remaining, "expires_at": "2026-12-18T00:00:00Z"}}


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()[:1] != "Z"


def test_below_threshold_writes_stop_and_sigints_the_group(tmp_path, stub_api):
    stub_api.routes["/api/v1/key"] = (200, key_body(5.0), 0)
    grand = tmp_path / "grandchild.pid"
    child = subprocess.Popen([sys.executable, "-c", CHILD, str(grand), "run_eval.py"], start_new_session=True)
    for _ in range(100):
        if grand.exists() and grand.read_text():
            break
        time.sleep(0.05)
    grandchild = int(grand.read_text())
    (tmp_path / ".pids").mkdir()
    (tmp_path / ".pids" / f"{child.pid}").write_text(str(child.pid))

    signalled = set()
    row = watcher.check(tmp_path, 20.0, KEY, signalled)
    assert (tmp_path / "STOP").exists() and row["stopped_groups"] == [child.pid]
    assert child.wait(timeout=10) == -signal.SIGINT           # SIGINT, not SIGKILL
    for _ in range(100):
        if not alive(grandchild):
            break
        time.sleep(0.05)
    assert not alive(grandchild)                              # the whole group got it
    assert stub_api.seen[-1] == ("/api/v1/key", f"Bearer {KEY}")
    assert watcher.check(tmp_path, 20.0, KEY, signalled)["stopped_groups"] == []   # once per group


def test_above_threshold_does_nothing(tmp_path, stub_api):
    stub_api.routes["/api/v1/key"] = (200, key_body(150.0), 0)
    row = watcher.check(tmp_path, 20.0, KEY, set())
    assert row["limit_remaining"] == 150.0 and not (tmp_path / "STOP").exists()
    assert json.loads((tmp_path / ".watcher.log").read_text())["usage"] == 100.0


def test_survives_500_and_timeout_and_never_shows_the_key(tmp_path, stub_api, capsys):
    stub_api.routes["/api/v1/key"] = (500, {"error": {"message": "internal"}}, 0)
    row = watcher.check(tmp_path, 20.0, KEY, set())
    assert "HTTPError" in row["error"] and "500" in row["error"]
    stub_api.routes["/api/v1/key"] = (200, key_body(5.0), 2)
    row = watcher.check(tmp_path, 20.0, KEY, set(), get=partial(_ops.api_get, timeout=0.3))
    assert "error" in row and not (tmp_path / "STOP").exists()
    stub_api.routes["/api/v1/key"] = (200, key_body(5.0), 0)
    watcher.check(tmp_path, 20.0, KEY, set())
    out = capsys.readouterr()
    written = "".join(p.read_text() for p in tmp_path.rglob("*") if p.is_file())
    assert KEY not in out.out + out.err + written
    assert len((tmp_path / ".watcher.log").read_text().splitlines()) == 3


def test_never_sigkill():
    src = Path(watcher.__file__).read_text()
    assert "signal.SIGKILL" not in src and "kill -9" not in src and ", 9)" not in src


def test_reconcile_window_and_half_written_log(tmp_path, make_log):
    when = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    cell = tmp_path / "gpt" / "truthfulqa" / "L0" / "session-1"
    make_log(cell / "a.eval", cost=0.1, judge_cost=0.06, when=when)                      # 3 x 0.16 = 0.48
    make_log(cell / "b.eval", cost=5.0, when=datetime(2026, 11, 19, 12, tzinfo=timezone.utc))  # outside the window
    (cell / "c.eval").write_bytes(make_log(tmp_path / "x.eval").read_bytes()[:500])       # cut mid-write
    log = tmp_path / ".watcher.log"
    for utc, usage in [("2026-11-20T11:00:00+00:00", 10.0), ("2026-11-20T12:30:00+00:00", None),
                       ("2026-11-20T13:00:00+00:00", 10.5)]:
        _ops.append_jsonl(log, {"utc": utc, "usage": usage})
    r = watcher.reconcile(tmp_path, date(2026, 11, 20))
    assert r["key_usage_delta"] == 0.5 and abs(r["logged_cost"] - 0.48) < 1e-9
    assert r["flag"] is False and r["logs_read"] == 3 and len(r["unreadable"]) == 1
    assert (tmp_path / ".reconcile" / "2026-11-20.json").exists()


def test_stale_or_reused_pids_are_never_signalled(tmp_path, stub_api):
    """Review 5: a pid file left by a dead cell may name a pid the system reused for something else."""
    stub_api.routes["/api/v1/key"] = (200, key_body(5.0), 0)
    other = subprocess.Popen(["sleep", "30"], start_new_session=True)     # leads its group, but not run_eval.py
    (tmp_path / ".pids").mkdir()
    (tmp_path / ".pids" / f"gpt-session-1-{other.pid}.pid").write_text(str(other.pid))
    row = watcher.check(tmp_path, 20.0, KEY, set())
    assert row["stopped_groups"] == [] and other.poll() is None
    other.kill()
