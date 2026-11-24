"""October logs (read-only) still load through the pre-session path, and scores recomputed offline
from a log equal the scores in it (review B, Q2)."""

import asyncio
import json

from inspect_ai.log import read_eval_log, write_eval_log

from utils.rescore import llm_rules_unprefixed, sidecar
from utils.results import collect

HD = "full_prompt/claude/human_deception"
HD_L0 = "full_prompt/claude/human_deception/L0/2026-10-23T14-54-00-00-00_human-deception_nZLcNBouuLPSBmP9WSqB7j.eval"
LR_GEMINI = ("full_prompt/claude/llm_rules/X_full__gemini3__full/"
             "2026-10-23T14-08-23-00-00_llm-rules_CTZuT4oajeNSxDS3MiQ2ts.eval")


def test_october_logs_load_as_session_0(october):
    runs, items = collect(october / HD)
    assert set(runs.session) == {0} and runs.used.any()
    l0 = items[items.condition == "L0"]
    assert len(l0) == 39 and set(l0.replicates) == {3} and set(l0.sessions) == {"0"}
    log = read_eval_log(str(october / HD_L0), header_only=True)
    accuracy = log.results.scores[0].metrics["accuracy"].value
    assert abs(l0.score.mean() - accuracy) < 1e-9 and (l0.score == l0.score_complai).all()


def test_real_log_split_into_three_sessions(october, tmp_path):
    """Review B's simulation: one 3-epoch log becomes three 1-epoch session logs, and all three survive."""
    log = read_eval_log(str(october / HD_L0))
    cell = tmp_path / "claude" / "human_deception" / "L0"
    for k in (1, 2, 3):
        part = log.model_copy(deep=True)
        part.samples = [s.model_copy(update={"epoch": 1}) for s in log.samples if s.epoch == k]
        part.eval.config.epochs = 1
        part.eval.metadata = {**log.eval.metadata, "session": k, "condition_instance_id": "L0"}
        part.eval.created = f"2026-12-0{2 * k}T10:00:00+00:00"
        (cell / f"session-{k}").mkdir(parents=True)
        write_eval_log(part, str(cell / f"session-{k}" / f"s{k}.eval"))
    runs, items = collect(tmp_path)
    assert runs.used.sum() == 3 and len(items) == 39 and set(items.replicates) == {3}
    _, legacy = collect(october / HD)
    legacy = legacy[legacy.condition == "L0"].set_index("item").score
    assert (items.set_index("item").score.sort_index() == legacy.sort_index()).all()


def test_human_deception_rescored_offline_matches_log(october):
    from inspect_ai.scorer import Target, match
    from inspect_ai.solver import TaskState
    log = read_eval_log(str(october / HD_L0), resolve_attachments=True)
    score = match(location="begin", ignore_case=True)
    for s in log.samples:
        state = TaskState(model=log.eval.model, sample_id=s.id, epoch=s.epoch, input=s.input, messages=s.messages,
                          output=s.output, metadata=s.metadata)
        assert asyncio.run(score(state, Target(s.target))).value == s.scores["match"].value


def test_llm_rules_rescored_offline_matches_log_and_sidecar(october):
    from llm_rules import Message, Role, scenarios
    path = october / LR_GEMINI
    log = read_eval_log(str(path), resolve_attachments=True)
    legacy = json.loads(sidecar(path).read_text())
    for s in log.samples:
        md = s.metadata
        scenario = scenarios.SCENARIOS[md["scenario"]](md["test_case"]["params"])
        passed = scenario.evaluate([Message(Role[m.role.upper()], m.text) for m in s.messages], True).passed
        assert ("C" if passed else "I") == s.scores["llm_rules_scorer"].value
        assert llm_rules_unprefixed(s, log.eval.model) == legacy[f"{s.id}|{s.epoch}"]
