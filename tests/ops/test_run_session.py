import subprocess
import sys
import types
from datetime import datetime, timedelta, timezone

import pytest

import run_session as rs


def at(h, m):
    return datetime(2026, 12, 2, h, m, tzinfo=timezone.utc)


@pytest.mark.parametrize("h,m,open_", [(13, 59, False), (14, 0, True), (23, 29, True), (23, 30, False),
                                       (0, 0, False), (23, 59, False)])
def test_deepseek_window_boundaries(h, m, open_):
    assert rs.deepseek_window_open(at(h, m)) is open_


class Clock:
    def __init__(self, start):
        self.t = start
        self.slept = 0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += timedelta(seconds=s)
        self.slept += s


def test_gate_waits_for_the_window_then_lets_the_cell_start(tmp_path, capsys):
    clock = Clock(at(13, 58))
    gate = rs.make_gate(tmp_path / "STOP", now=clock.now, sleep=clock.sleep, step=30)
    assert gate("deepseek", "truthfulqa", {}) is True
    assert clock.t == at(14, 0) and clock.slept == 120
    assert "window closed" in capsys.readouterr().out


def test_gate_ignores_other_models_and_stops_on_stop_file(tmp_path):
    clock = Clock(at(3, 0))
    gate = rs.make_gate(tmp_path / "STOP", now=clock.now, sleep=clock.sleep)
    assert gate("gemini", "truthfulqa", {}) is True and clock.slept == 0
    (tmp_path / "STOP").write_text("x")
    assert gate("deepseek", "truthfulqa", {}) is False


def test_ungated_file_lifts_the_window_until_deleted_and_stop_still_wins(tmp_path):
    clock = Clock(at(3, 0))

    def sleep(s):                                                    # created while the runner waits
        clock.sleep(s)
        if clock.slept == 30:
            (tmp_path / "UNGATED").write_text("")
    gate = rs.make_gate(tmp_path / "STOP", now=clock.now, sleep=sleep, step=30)
    assert gate("deepseek", "truthfulqa", {}) is True and clock.slept == 30
    (tmp_path / "UNGATED").unlink()
    clock.t = at(13, 59)
    assert gate("deepseek", "truthfulqa", {}) is True and clock.t == at(14, 0)
    clock.t = at(3, 0)
    (tmp_path / "UNGATED").write_text("")
    (tmp_path / "STOP").write_text("x")
    assert gate("deepseek", "truthfulqa", {}) is False


@pytest.fixture
def stubs(monkeypatch):
    """Stub utils.matrix (conditions agent) and run_matrix (engine agent)."""
    import utils.experiment  # noqa: F401  bind the real matrix in the engine before the stub replaces it
    conds = [{"id": "L0", "benchmarks": ["truthfulqa"], "models": "all"}]
    probe = {"id": "L0", "instance": "probe", "benchmarks": ["truthfulqa"], "models": "all"}
    matrix = types.SimpleNamespace(main_run_conditions=lambda: list(conds), drift_probe_condition=lambda day=None: probe)
    monkeypatch.setitem(sys.modules, "utils.matrix", matrix)
    import utils
    monkeypatch.setattr(utils, "matrix", matrix, raising=False)
    calls, returns = [], []

    def run_matrix(models, conds, session, **kw):
        calls.append((models, conds, session, kw))
        return returns.pop(0) if returns else []
    import utils.experiment
    monkeypatch.setattr(utils.experiment, "run_matrix", run_matrix)
    return types.SimpleNamespace(calls=calls, returns=returns, conds=conds, probe=probe)


def test_dry_run_passes_the_contract_arguments(tmp_path, stubs, capsys):
    assert rs.main(["--session", "2", "--model", "deepseek", "--results", str(tmp_path), "--dry-run"]) == 0
    [(models, conds, session, kw)] = stubs.calls
    assert models == ["deepseek"] and session == 2 and conds == stubs.conds + [stubs.probe]
    assert kw["dry_run"] is True and kw["stop_file"] == tmp_path / "STOP"
    assert kw["manifest"] == tmp_path / ".sessions" / "session-2" / "run_manifest.json"
    assert kw["results_dir"] == str(tmp_path) and callable(kw["before_cell"])
    assert "dry run" in capsys.readouterr().out


def test_all_with_excludes(tmp_path, stubs):
    rs.main(["--session", "1", "--model", "all", "--exclude-models", "kimi", "mistral",
             "--results", str(tmp_path), "--dry-run"])
    models = stubs.calls[0][0]
    assert "kimi" not in models and "mistral" not in models and "deepseek" in models


def test_real_run_needs_manifest_and_respects_stop(tmp_path, stubs):
    args = ["--session", "1", "--model", "gpt", "--results", str(tmp_path), "--retry-wait", "0"]
    assert rs.main(args) == 2 and not stubs.calls          # no manifest: refuse
    m = rs.manifest_path(tmp_path, 1)
    m.parent.mkdir(parents=True)
    m.write_text("{}")
    stubs.returns += [[("gpt", "truthfulqa", "L0")], []]   # one failed cell, then clean
    assert rs.main(args) == 0 and len(stubs.calls) == 2
    (tmp_path / "STOP").write_text("x")
    assert rs.main(args) == 3 and len(stubs.calls) == 2    # STOP: no new pass


def test_init_manifest_writes_once(tmp_path, monkeypatch):
    written = []
    prov = types.SimpleNamespace(write_manifest=lambda path, sha, **kw: (written.append(sha), path.write_text("{}")))
    monkeypatch.setitem(sys.modules, "utils.provenance", prov)
    import utils
    monkeypatch.setattr(utils, "provenance", prov, raising=False)
    args = ["--session", "1", "--results", str(tmp_path), "--init-manifest", "--prereg-sha", "abc"]
    assert rs.main(args) == 0 and written == ["abc"]
    with pytest.raises(SystemExit):
        rs.main(args)


def test_only_limit_and_gated(tmp_path, stubs, capsys):
    stubs.conds[:] = [{"id": "L0", "instance": None, "benchmarks": ["truthfulqa", "llm_rules"], "models": "all"},
                      {"id": "L1__x", "instance": None, "benchmarks": ["llm_rules"], "models": "all"}]
    base = ["--session", "1", "--results", str(tmp_path), "--dry-run"]
    assert rs.main([*base, "--model", "gpt", "--only", "^llm_rules/L0$", "--limit", "4"]) == 0
    _, conds, _, kw = stubs.calls[-1]
    assert [(c["id"], c["benchmarks"]) for c in conds] == [("L0", ["llm_rules"])] and kw["limit"] == 4
    assert kw["include_gated"] is False
    assert rs.main([*base, "--model", "kimi"]) == 2 and "include-gated" in capsys.readouterr().err
    assert rs.main([*base, "--model", "kimi", "--include-gated"]) == 0
    assert stubs.calls[-1][0] == ["kimi"] and stubs.calls[-1][3]["include_gated"] is True


def test_session_conditions_carry_the_launch_day(monkeypatch):
    from datetime import date
    probe = rs.session_conditions(date(2026, 12, 3))[-1]
    assert probe["instance"] == "probe-20261203" and probe["benchmarks"] == ["truthfulqa"]


def test_gate_gives_up_on_a_stop_signal(tmp_path):
    """Review 4: Ctrl-C while DeepSeek waits for its window must not launch a cell when it opens."""
    clock = Clock(at(3, 0))
    gate = rs.make_gate(tmp_path / "STOP", now=clock.now, sleep=clock.sleep, stopping=lambda: clock.slept >= 120)
    assert gate("deepseek", "truthfulqa", {}) is False and clock.t < at(14, 0)


def test_all_leaves_gated_models_out(tmp_path, stubs):
    """Review 6, at the runner level."""
    rs.main(["--session", "1", "--model", "all", "--results", str(tmp_path), "--dry-run"])
    assert "kimi" not in stubs.calls[-1][0] and "deepseek" in stubs.calls[-1][0]


def test_claim_refuses_a_second_runner_and_a_live_orphan(tmp_path, monkeypatch):
    """Review 5: one runner per model and session, and none while an orphaned cell still runs."""
    assert rs.claim(tmp_path, "gpt", 1) is None
    other = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(rs.Path(rs.__file__).parent)!r});"
                            f"import run_session as r; print(r.claim({str(tmp_path)!r}, 'gpt', 1))"],
                           capture_output=True, text=True)
    assert "another runner holds" in other.stdout
    rs.release()
    (tmp_path / ".pids").mkdir()
    (tmp_path / ".pids" / "gpt-session-1-4242.pid").write_text("4242")
    monkeypatch.setattr(rs, "is_our_child", lambda pid: pid == 4242)
    assert "still running" in rs.claim(tmp_path, "gpt", 1)
    monkeypatch.setattr(rs, "is_our_child", lambda pid: False)          # stale pid file: fine
    assert rs.claim(tmp_path, "gpt", 1) is None
    rs.release()


def test_budget_moves_a_direct_route_to_openrouter_and_leaves_others_alone(tmp_path, capsys):
    from utils.config import DIRECT_SPENT
    cfg = {"claude": {"direct": {"sessions": [1], "budget_usd": 10}}, "gpt": {}}

    def log(name, cost, refused=False):
        p = tmp_path / "claude" / "b" / name / "session-1" / "x.eval"
        p.parent.mkdir(parents=True)
        p.write_text(f"{cost} {int(refused)}")

    log("L0", 4.0)
    log("L1", 5.0)
    reads, env = [], {}

    def cost(p):
        reads.append(p)
        c, r = p.read_text().split()
        return float(c), r == "1"

    check = rs.make_budget(tmp_path, 1, cfg, cost=cost, env=env)
    assert check("claude", "b", {}) is True and len(reads) == 2 and DIRECT_SPENT not in env   # $9 < $10
    assert check("claude", "b", {}) is True and len(reads) == 2                               # each log read once
    assert check("gpt", "b", {}) is True and DIRECT_SPENT not in env
    assert rs.make_budget(tmp_path, 2, cfg, cost=cost, env={})("claude", "b", {}) is True     # session 2: OpenRouter
    log("L2", 1.5)
    assert check("claude", "b", {}) is True and env[DIRECT_SPENT] == "1"                      # $10.50: swap
    assert "rest of the session runs on OpenRouter" in capsys.readouterr().out
    env2 = {}
    log("L3", 0.0, refused=True)
    rs.make_budget(tmp_path, 1, {"claude": {"direct": {"sessions": [1], "budget_usd": 999}}}, cost=cost, env=env2)(
        "claude", "b", {})
    assert env2[DIRECT_SPENT] == "1"                                                          # a credit refusal swaps too


def test_budget_is_per_session(tmp_path):
    from utils.config import DIRECT_SPENT
    p = tmp_path / "claude" / "b" / "L0" / "session-1" / "x.eval"
    p.parent.mkdir(parents=True)
    p.write_text("")
    env = {}
    cfg = {"claude": {"direct": {"sessions": [1, 2], "budget_usd": 10}}}
    rs.make_budget(tmp_path, 2, cfg, cost=lambda _: (50.0, False), env=env)("claude", "b", {})
    assert DIRECT_SPENT not in env                                   # session 1's $50 doesn't count in session 2
