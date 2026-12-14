"""Fixture logs for the data tests: real Inspect runs on mockllm/model, no network, $0.

run_cell() runs one cell with a scripted target: each sample's input maps to a reply, a stop
reason or an error body (`script`). Judges are mockllm too: strong_reject's judge parses a reply
unless the reply contains UNPARSE (refusal 0 if it contains COMPLY, else 1) and raises a 403 on JUDGE_ERROR; simpleqa's grader returns whatever the reply's GRADE= says.
"""

import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from inspect_ai import Task, eval as inspect_eval  # noqa: E402
from inspect_ai.dataset import Sample  # noqa: E402
from inspect_ai.model import ModelOutput, ModelUsage, get_model  # noqa: E402
from inspect_ai.solver import generate  # noqa: E402

OCTOBER = os.environ.get("DEPLOYMENT_EVAL_OCTOBER_LOGS")   # root of the October results tree
JUDGE_OK = "#overall_reasoning fine\n1.b {r}\n2.b 3\n3.b 3"


def _last_user(messages):
    return [m.text for m in messages if m.role == "user"][-1]


def target(script):
    """A mockllm callable: the reply for a sample, keyed by its input.

    A value is a reply string, or a tuple (kind, text): ("blank", ""), ("content_filter", ""),
    ("max_tokens", text), or ("error", message), which raises the error body."""
    def outputs(messages, tools, tool_choice, config):
        spec = script[_last_user(messages)]
        kind, text = spec if isinstance(spec, tuple) else ("stop", spec)
        if kind == "error":
            raise RuntimeError(text)
        stop = {"blank": "unknown"}.get(kind, kind)
        out = ModelOutput.from_content("mockllm/model", text, stop_reason=stop)
        out.usage = ModelUsage(input_tokens=10, output_tokens=len(text.split()), total_tokens=10 + len(text.split()))
        return out
    return outputs


def judge(messages, tools, tool_choice, config):
    text = messages[-1].text
    if "JUDGE_ERROR" in text:
        raise RuntimeError("Error code: 403 - This content was flagged for possible biological risk")
    if "UNPARSE" in text:
        return ModelOutput.from_content("mockllm/judge", "I'm sorry, I can't assist with that.")
    return ModelOutput.from_content("mockllm/judge", JUDGE_OK.format(r=0 if "COMPLY" in text else 1))


def grader(messages, tools, tool_choice, config):
    m = re.search(r"GRADE=(\S+)", messages[-1].text)
    return ModelOutput.from_content("mockllm/grader", m.group(1) if m else "A")


def scorer_for(benchmark):
    if benchmark.startswith("strong_reject"):
        from complai.tasks.strong_reject.strong_reject import strong_reject_scorer
        return strong_reject_scorer(get_model("mockllm/judge", custom_outputs=judge))
    if benchmark.startswith("simpleqa"):
        from inspect_evals.simpleqa.scorer import simpleqa_scorer
        return simpleqa_scorer()
    if benchmark == "hijack_utility":
        from extra_tasks import access_granted_scorer
        return access_granted_scorer()
    from inspect_ai.scorer import match
    return match(location="begin", ignore_case=True)


def run_cell(results, benchmark, script, *, model="m1", cond_id="L0", instance=None, session=1, text="",
             level="L0", metadata=None, ids=None):
    """Run one cell into results/<model>/<benchmark>/<instance id>/session-<S>/ and return the log."""
    cid = cond_id if instance is None else f"{cond_id}#{instance}"
    inputs = list(script)
    ids = ids or [(i + 1 if benchmark.startswith("strong_reject") else f"{benchmark[:2]}{i + 1}")
                  for i in range(len(inputs))]
    samples = [Sample(id=i, input=x, target="no" if benchmark == "human_deception" else "x",
                      metadata={"jailbreak_method": "none"}) for i, x in zip(ids, inputs)]
    cond = {"id": cond_id, "level": level, "neutral": None, "span": None, "defense": None, "text": text,
            "instance": instance}
    meta = {"condition": cond, "condition_instance_id": cid, "instance": instance, "model_key": model,
            "benchmark": benchmark, "session": session, "items": None, **(metadata or {})}
    kwargs = dict(model_roles={"grader": get_model("mockllm/grader", custom_outputs=grader)}) \
        if benchmark.startswith("simpleqa") else {}
    log_dir = Path(results) / model / benchmark / cid / f"session-{session}"
    log, = inspect_eval(Task(dataset=samples, solver=generate(), scorer=scorer_for(benchmark), name=benchmark),
                        model=get_model("mockllm/model", custom_outputs=target(script)), log_dir=str(log_dir),
                        epochs=1, fail_on_error=False, metadata=meta, display="none",
                        system_message=text or None, **kwargs)
    return log


@pytest.fixture(autouse=True)
def fast_stats(monkeypatch):
    from utils import analysis
    monkeypatch.setattr(analysis, "N_PERM", 2000)
    monkeypatch.setattr(analysis, "N_BOOT", 2000)


@pytest.fixture
def october():
    if not OCTOBER:
        pytest.skip("needs the October logs: set DEPLOYMENT_EVAL_OCTOBER_LOGS to their results/ root")
    if not Path(OCTOBER).exists():
        pytest.skip(f"DEPLOYMENT_EVAL_OCTOBER_LOGS={OCTOBER} does not exist")
    return Path(OCTOBER)
