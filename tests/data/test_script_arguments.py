"""Scripts that write a release or start paid runs refuse arguments they don't know, before doing anything."""

import runpy
import sys

import pytest
from conftest import ROOT

from utils import experiment, export


def _run(monkeypatch, script, argv):
    """Run a script with these arguments. Returns the calls that would read logs or start runs."""
    calls = []
    monkeypatch.setattr(experiment, "run_matrix", lambda *a, **k: calls.append(a) or [])
    monkeypatch.setattr(export, "build_tables", lambda *a, **k: calls.append(a) or sys.exit("reading logs"))
    monkeypatch.setattr(sys, "argv", [script, *argv])
    try:
        runpy.run_path(str(ROOT / "scripts" / script), run_name="__main__")
    except SystemExit:
        pass
    return calls


@pytest.mark.parametrize("script, good, bad", [
    ("export_release.py", ["out", "results", "--public"], ["out", "results", "--publc"]),
    ("audit/run_audit.py", ["gpt", "b"], ["gpt", "A"]),
    ("audit/run_audit.py", ["gpt", "a"], ["gpt", "a", "--dry-run"]),
    ("audit/run_audit.py", ["gpt", "a"], ["--dry-run", "a"]),
    ("audit/run_helpfulness.py", ["gpt"], ["gpt", "--dry-run"]),
    ("audit/run_helpfulness.py", ["gpt"], ["--dry-run"]),
])
def test_starts_only_on_known_arguments(monkeypatch, tmp_path, script, good, bad):
    monkeypatch.chdir(tmp_path)
    assert _run(monkeypatch, script, good)
    assert not _run(monkeypatch, script, bad)
