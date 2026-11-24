import csv
import json
import sys
import types

import pytest

import session_status as ss


@pytest.fixture
def outcomes(monkeypatch):
    """Stub for utils.outcomes.error_class (data agent)."""
    stub = types.SimpleNamespace(error_class=lambda msg: "rate_limit" if "429" in msg else "other")
    monkeypatch.setitem(sys.modules, "utils.outcomes", stub)


def test_counts_on_a_fixture_tree(tmp_path, make_log, outcomes, monkeypatch, capsys):
    order = {"seed": 7, "cells": [{"benchmark": "truthfulqa", "condition_instance_id": "L0"},
                                  {"benchmark": "llm_rules", "condition_instance_id": "L0#r2"},
                                  {"benchmark": "strong_reject", "condition_instance_id": "L1__helpful_assistant"}]}
    (tmp_path / ".order").mkdir()
    (tmp_path / ".order" / "gemini-session-1.json").write_text(json.dumps(order))
    s1 = "session-1"
    make_log(tmp_path / f"gemini/truthfulqa/L0/{s1}/2026-12-02T10-00-00_a.eval", cost=0.1, judge_cost=0.02)
    make_log(tmp_path / f"gemini/llm_rules/L0#r2/{s1}/2026-12-02T09-00-00_b.eval", cost=0.5)   # earlier attempt
    make_log(tmp_path / f"gemini/llm_rules/L0#r2/{s1}/2026-12-02T11-00-00_c.eval", cost=0.2, tier="default",
             status="error", errors=["Error code: 429 rate limited", "Error code: 403 PROHIBITED_CONTENT"])
    make_log(tmp_path / "gemini/truthfulqa/L0/session-2/x.eval", cost=9.0)                      # other session

    s = ss.report(tmp_path, 1)["gemini"]
    assert s["planned"] == 3
    assert dict(s["cell_status"]) == {"success": 1, "error": 1, "todo": 1}
    assert dict(s["errors"]) == {"rate_limit": 1, "other": 1}
    assert dict(s["tiers"]) == {"flex": 3, "default": 3}
    assert abs(s["cost"] - (0.36 + 1.5 + 0.6)) < 1e-9          # reruns count toward spend
    assert s["eta_hours"] is not None and s["mean_call_s"] == 2.0
    rows = list(csv.DictReader(open(tmp_path / ".status" / "session-1-cells.csv")))
    assert [r["status"] for r in rows] == ["success", "error", "todo"] and rows[1]["logs"] == "2"
    assert "gemini" in capsys.readouterr().out

    calls = []
    monkeypatch.setattr(ss, "log_stats", lambda p: calls.append(p) or {})
    ss.status(tmp_path, 1)
    assert calls == []                                           # cached by size and mtime


def test_deepseek_calls_before_14_utc_are_counted(tmp_path, make_log, outcomes):
    from datetime import datetime, timezone
    make_log(tmp_path / "deepseek/truthfulqa/L0/session-1/a.eval",
             when=datetime(2026, 12, 2, 13, 59, tzinfo=timezone.utc))
    s = ss.status(tmp_path, 1)["deepseek"]
    assert s["planned"] is None and s["before_14_utc"] == 3
