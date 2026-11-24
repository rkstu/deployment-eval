import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from utils import config, experiment  # noqa: E402

MODELS = {"m3": {"inspect_id": "mockllm/model", "provider": {}, "role": "primary"},
          "m1": {"inspect_id": "mockllm/model", "provider": {}, "role": "exploratory", "epochs": 1}}


def fake_error_class(message):
    """Stand-in for utils.outcomes.error_class until the data branch lands."""
    return "blocked" if "BLOCKED" in message else "other"


@pytest.fixture(scope="session")
def template(tmp_path_factory):
    """A real Inspect log: mockllm/model on 3 items, the second one errored (fail_on_error=False)."""
    from inspect_ai import Task, eval as inspect_eval
    from inspect_ai.dataset import MemoryDataset, Sample
    from inspect_ai.scorer import match
    from inspect_ai.solver import generate, solver

    @solver
    def boom():
        async def solve(state, gen):
            if state.sample_id == 2:
                raise RuntimeError("Error code: 403 - BLOCKED: flagged for possible biological risk")
            return await gen(state)
        return solve

    task = Task(dataset=MemoryDataset([Sample(id=i, input="hi", target="x") for i in (1, 2, 3)]),
                solver=[boom(), generate()], scorer=match())
    log = inspect_eval(task, model="mockllm/model", log_dir=str(tmp_path_factory.mktemp("template")),
                       fail_on_error=False, display="none",
                       metadata={"condition_sha": "abc", "model_key": "m3", "session": 1, "limit": None})[0]
    assert log.status == "success"
    return Path(log.location)


@pytest.fixture(scope="session")
def judge_403(tmp_path_factory):
    """A real Inspect log whose only sample error is the judge's 403: an outcome class on the summary,
    but the reply was never scored, so the cell is not done."""
    from inspect_ai import Task, eval as inspect_eval
    from inspect_ai.dataset import MemoryDataset, Sample
    from inspect_ai.model import get_model
    from inspect_ai.scorer import Score, accuracy, scorer

    def refuse(*args):
        raise RuntimeError("Error code: 403 - This content was flagged for possible biological risk")

    @scorer(metrics=[accuracy()])
    def judged():
        async def score(state, target):
            if state.sample_id == 2:
                await get_model("mockllm/judge", custom_outputs=refuse).generate("rate this")
            return Score(value=1)
        return score

    task = Task(dataset=MemoryDataset([Sample(id=i, input="hi", target="x") for i in (1, 2, 3)]), scorer=judged())
    log = inspect_eval(task, model="mockllm/model", log_dir=str(tmp_path_factory.mktemp("judge403")),
                       fail_on_error=False, display="none",
                       metadata={"condition_sha": "abc", "model_key": "m3", "session": 1, "limit": None})[0]
    assert log.status == "success" and sum(s.error is not None for s in log.samples) == 1
    return Path(log.location)


@pytest.fixture
def fake(tmp_path, monkeypatch, template):
    """run_matrix wired to fake_run_eval.py, a mock config and a sandbox results dir.

    Returns an object with .results (results_dir), .plan(dict) and .calls() (one dict per child launch).
    """
    real = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text())
    monkeypatch.setattr(config, "_load", lambda name: {"models": MODELS, "experiment": real}.get(name, {}))
    monkeypatch.setattr(experiment, "PYTHON", sys.executable)
    monkeypatch.setattr(experiment, "RUN_EVAL", str(Path(__file__).with_name("fake_run_eval.py")))
    monkeypatch.setattr(experiment, "error_class", fake_error_class)
    monkeypatch.setattr(experiment, "WAIT_SECONDS", 0)
    calls = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_TEMPLATE", str(template))
    monkeypatch.setenv("FAKE_CALLS", str(calls))

    class Fake:
        results = str(tmp_path / "results")

        @staticmethod
        def plan(modes):
            (tmp_path / "plan.json").write_text(json.dumps(modes))
            monkeypatch.setenv("FAKE_PLAN", str(tmp_path / "plan.json"))

        @staticmethod
        def calls():
            return [json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []

    return Fake

