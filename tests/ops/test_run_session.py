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
    prov = types.SimpleNamespace(write_manifest=lambda path, sha: (written.append(sha), path.write_text("{}")))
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
