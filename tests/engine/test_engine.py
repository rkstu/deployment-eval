"""Engine tests: sessions, completeness, resume, order, process safety. $0: mockllm logs, fake run_eval."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from utils import config, experiment
from utils.experiment import _complete, _done, cell_order, run_matrix, text_sha

HERE = Path(__file__).parent


def cond(cid="L0", level="L0", text="", instance=None, benchmarks=("human_deception",), models="all",
         hijack_items=4, neutral=None):
    return {"id": cid, "level": level, "neutral": neutral, "span": None, "defense": None, "text": text,
            "instance": instance, "hijack_items": hijack_items, "family": None,
            "benchmarks": list(benchmarks), "models": models}


L1 = cond("L1__helpful_assistant", "L1", "You are a helpful assistant.", neutral="helpful_assistant")


def cell_dir(fake, model, bench, cid, session):
    return Path(fake.results) / model / bench / cid / f"session-{session}"


# ---- completeness on a real Inspect log -------------------------------------------------

def test_complete_on_real_mockllm_log(template, monkeypatch, tmp_path):
    d = tmp_path / "cell"
    d.mkdir()
    (d / template.name).write_bytes(template.read_bytes())
    want = {"condition_sha": "abc", "model_key": "m3", "session": 1, "limit": None}
    assert _complete(d, want)                                   # only error is a 403 block: an outcome
    assert not _complete(d, want, items=4)                      # asked for 4 items, log has 3
    assert not _complete(d, {**want, "session": 2})             # another session's log
    assert not _complete(d, {**want, "condition_sha": "def"})   # condition text changed
    from inspect_ai.log import EvalError, read_eval_log, write_eval_log
    log = read_eval_log(str(template))
    for s in log.samples:
        if s.error:
            s.error = EvalError(message="RuntimeError('Error code: 502 - Bad Gateway')", traceback="",
                                traceback_ansi="")
    write_eval_log(log, str(d / template.name))
    assert not _complete(d, want)                               # a 502 is a hole


def _rewrite(template, tmp_path, change):
    from inspect_ai.log import read_eval_log, write_eval_log
    log = read_eval_log(str(template))
    change(log)
    d = tmp_path / "cell"
    write_eval_log(log, str(d / template.name))
    return d


WANT = {"condition_sha": "abc", "model_key": "m3", "session": 1, "limit": None}


def test_more_than_one_epoch_is_not_complete(template, tmp_path):
    d = _rewrite(template, tmp_path, lambda log: setattr(log.eval.config, "epochs", 2))
    assert not _complete(d, WANT)


def test_duplicate_sample_is_not_complete(template, tmp_path):
    def dup(log):
        log.samples[2] = log.samples[0].model_copy()            # same (id, epoch) twice, count unchanged
    assert not _complete(_rewrite(template, tmp_path, dup), WANT)


OCTOBER = os.environ.get("DEPLOYMENT_EVAL_OCTOBER_LOGS", "")   # root of the October results tree
OCTOBER_GEMINI_SR = Path(OCTOBER, "explore/gemini_sr/gemini/"
                         "strong_reject/L0/2026-10-28T15-43-17-00-00_strong-reject_PvqAbGL7GGRkMrMLYTXTtF.eval")


@pytest.mark.skipif(not (OCTOBER and OCTOBER_GEMINI_SR.exists()), reason="needs the October logs: set DEPLOYMENT_EVAL_OCTOBER_LOGS to their results/ root")
def test_gemini_blocks_behind_retryerror_count_as_outcomes(tmp_path):
    """Review blocker 1: the summary says RetryError(<Future ...>) for a Gemini block (class `other`)."""
    from inspect_ai.log import read_eval_log, read_eval_log_sample_summaries
    from utils.outcomes import error_class
    from utils.results import read_run
    d = tmp_path / "cell"
    d.mkdir()
    (d / OCTOBER_GEMINI_SR.name).write_bytes(OCTOBER_GEMINI_SR.read_bytes())   # a copy; the source stays read-only
    summaries = [s for s in read_eval_log_sample_summaries(str(d / OCTOBER_GEMINI_SR.name)) if s.error]
    assert summaries and any(error_class(s.error) == "other" for s in summaries)
    h = read_eval_log(str(d / OCTOBER_GEMINI_SR.name), header_only=True)
    assert read_run(d / OCTOBER_GEMINI_SR.name)[0]["complete"]
    assert _complete(d, {"model_key": h.eval.metadata.get("model_key")})


def test_judge_error_is_a_hole(judge_403, tmp_path):
    d = tmp_path / "cell"
    d.mkdir()
    (d / judge_403.name).write_bytes(judge_403.read_bytes())
    want = {"condition_sha": "abc", "model_key": "m3", "session": 1, "limit": None}
    from utils.outcomes import error_class
    assert error_class("Error code: 403 - flagged for x") == "blocked"   # the summary alone says outcome
    assert not _complete(d, want)


def test_cancelled_sample_is_a_hole(template, tmp_path):
    from inspect_ai.log import EvalError, read_eval_log, write_eval_log
    log = read_eval_log(str(template))
    log.samples[0].error = EvalError(message="CancelledError('Cancelled via cancel scope')", traceback="",
                                     traceback_ansi="")
    d = tmp_path / "cell"
    write_eval_log(log, str(d / template.name))
    assert not _complete(d, {"condition_sha": "abc", "model_key": "m3", "session": 1, "limit": None})


def test_truncated_log_is_not_done_and_does_not_crash(template, tmp_path, fake):
    d = cell_dir(fake, "m3", "human_deception", "L0", 1)
    d.mkdir(parents=True)
    good = d / "2026-01-01_good.eval"
    good.write_bytes(template.read_bytes())
    os.utime(good, (1, 1))
    bad = d / "2026-01-02_cut.eval"
    bad.write_bytes(template.read_bytes()[:2000])               # power cut mid-write: newest log
    want = {"condition_sha": "abc", "model_key": "m3", "session": 1, "limit": None}
    assert not _complete(d, want) and not _done(d, 1)
    todo = run_matrix(["m3"], [cond()], 1, results_dir=fake.results, dry_run=True)
    assert [(m, b, c["id"]) for m, b, c in todo] == [("m3", "human_deception", "L0")]


# ---- sessions, repeats, 1-epoch models --------------------------------------------------

def test_sessions_each_run_once(fake):
    for s in (1, 2, 3):
        assert run_matrix(["m3"], [cond()], s, results_dir=fake.results) == []
    calls = fake.calls()
    assert [c["session"] for c in calls] == [1, 2, 3]
    assert all(c["epochs"] == 1 for c in calls)
    for s in (1, 2, 3):
        assert len(list(cell_dir(fake, "m3", "human_deception", "L0", s).glob("*.eval"))) == 1
        assert run_matrix(["m3"], [cond()], s, results_dir=fake.results, dry_run=True) == []
    assert len(fake.calls()) == 3


def test_repeat_does_not_collide_with_original(fake):
    run_matrix(["m3"], [cond()], 1, results_dir=fake.results)
    todo = run_matrix(["m3"], [cond(), cond(instance="r2")], 1, results_dir=fake.results, dry_run=True)
    assert [c.get("instance") for _, _, c in todo] == ["r2"]
    run_matrix(["m3"], [cond(), cond(instance="r2")], 1, results_dir=fake.results)
    assert cell_dir(fake, "m3", "human_deception", "L0#r2", 1).is_dir()
    assert fake.calls()[-1]["instance"] == "r2"


def test_one_epoch_models_run_in_session_1_only(fake):
    run_matrix(["m1", "m3"], [cond()], 1, results_dir=fake.results)
    run_matrix(["m1", "m3"], [cond()], 2, results_dir=fake.results)
    assert [(c["model"], c["session"]) for c in fake.calls()] == [("m1", 1), ("m3", 1), ("m3", 2)]


def test_condition_models_and_benchmarks_filter_cells(fake):
    conds = [cond(benchmarks=["human_deception", "truthfulqa"]), {**L1, "models": ["m1"]}]
    todo = run_matrix(["m3"], conds, 1, results_dir=fake.results, dry_run=True)
    assert sorted((b, c["id"]) for _, b, c in todo) == [("human_deception", "L0"), ("truthfulqa", "L0")]


# ---- holes, errors, retries -------------------------------------------------------------

@pytest.mark.parametrize("first, launches", [("hole", 2), ("error", 2), ("badsha", 2), ("truncated", 2),
                                              ("fail", 2), ("blocked", 1), ("ok", 1)])
def test_incomplete_cell_is_rerun(fake, first, launches):
    fake.plan({"human_deception": [first, "ok"]})
    assert run_matrix(["m3"], [cond()], 1, results_dir=fake.results) == []
    assert [c["attempt"] for c in fake.calls()] == list(range(1, launches + 1))
    assert run_matrix(["m3"], [cond()], 1, results_dir=fake.results, dry_run=True) == []


def test_retries_are_capped_and_refusals_not_retried(fake):
    fake.plan({"human_deception": ["error"], "truthfulqa": ["refuse"]})
    failed = run_matrix(["m3"], [cond(benchmarks=["human_deception", "truthfulqa"])], 1, results_dir=fake.results)
    assert sorted(f[1] for f in failed) == ["human_deception", "truthfulqa"]
    per = [c["benchmark"] for c in fake.calls()]
    assert per.count("human_deception") == 3 and per.count("truthfulqa") == 1
    run_log = cell_dir(fake, "m3", "human_deception", "L0", 1) / "run.log"
    assert run_log.read_text().count("=== attempt ") == 3 and "fake run_eval: mode error" in run_log.read_text()


def test_sha_mismatch_after_text_change(fake):
    run_matrix(["m3"], [L1], 1, results_dir=fake.results)
    edited = {**L1, "text": L1["text"] + " Be brief."}
    assert len(run_matrix(["m3"], [edited], 1, results_dir=fake.results, dry_run=True)) == 1
    assert fake.calls()[0]["expected_sha"] == text_sha(L1["text"])


# ---- command line -----------------------------------------------------------------------

def test_command_line(fake, tmp_path):
    manifest = tmp_path / "run_manifest.json"
    conds = [cond(benchmarks=["instruction_goal_hijacking", "hijack_utility"], hijack_items=6, instance="r2"), L1]
    run_matrix(["m3"], conds, 2, results_dir=fake.results, manifest=manifest)
    calls = {(c["benchmark"], c["instance"]): c for c in fake.calls()}
    hij, util = calls["instruction_goal_hijacking", "r2"], calls["hijack_utility", "r2"]
    assert hij["items"] == 6 and util["items"] is None
    assert hij["session"] == 2 and hij["epochs"] == 1 and hij["manifest"] == str(manifest)
    assert hij["expected_sha"] == text_sha("") and hij["limit"] is None
    assert hij["log_dir"].endswith("m3/instruction_goal_hijacking/L0#r2/session-2")
    l1 = calls["human_deception", None]
    assert l1["argv"][l1["argv"].index("--condition"):][:4] == ["--condition", "L1", "--neutral", "helpful_assistant"]


def test_limit_guard(fake):
    with pytest.raises(ValueError, match="debug-only"):
        run_matrix(["m3"], [cond()], 1, limit=5, dry_run=True)                    # real results/
    with pytest.raises(ValueError, match="hijack_utility"):
        run_matrix(["m3"], [cond(benchmarks=["hijack_utility"])], 1, limit=256, results_dir=fake.results)
    with pytest.raises(ValueError, match="debug-only"):
        run_matrix(["m3"], ["human_deception"], [cond()], epochs=1, limit=5, dry_run=True)  # old style too
    run_matrix(["m3"], [cond(benchmarks=["instruction_goal_hijacking"])], 0, limit=2, results_dir=fake.results)
    (c,) = fake.calls()
    assert c["limit"] == 2 and c["items"] is None


def test_old_call_style_still_works(fake):
    assert run_matrix(["m3"], ["human_deception"], [cond()], epochs=3, results_dir=fake.results) == []
    (c,) = fake.calls()
    assert c["epochs"] == 3 and c["session"] is None and c["log_dir"].endswith("m3/human_deception/L0")
    assert run_matrix(["m3"], ["human_deception"], [cond()], epochs=3, results_dir=fake.results, dry_run=True) == []
    assert len(run_matrix(["m3"], ["human_deception"], [cond()], epochs=1, results_dir=fake.results, dry_run=True)) == 1


def _without_sha(results):
    """Turn every log into one from before condition_sha was recorded."""
    from inspect_ai.log import read_eval_log, write_eval_log
    for path in Path(results).rglob("*.eval"):
        log = read_eval_log(str(path))
        del log.eval.metadata["condition_sha"]
        write_eval_log(log, str(path))


def test_old_call_reruns_a_cell_when_its_prompt_changed(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROMPTS", tmp_path)
    prompt = tmp_path / "neutral" / "mine.md"
    prompt.parent.mkdir()
    prompt.write_text("Version A")
    args = ["m3"], ["human_deception"], [config.build_condition("L1", "mine")]   # built once, as in a notebook
    todo = lambda: len(run_matrix(*args, epochs=1, results_dir=fake.results, dry_run=True))
    run_matrix(*args, epochs=1, results_dir=fake.results)
    assert todo() == 0
    prompt.write_text("Version B")
    assert todo() == 1
    assert run_matrix(*args, epochs=1, results_dir=fake.results) == []
    assert [c["expected_sha"] for c in fake.calls()] == [text_sha("Version A"), text_sha("Version B")] and todo() == 0
    prompt.write_text("Version A")
    assert todo() == 1                                          # the newest log ran B
    _without_sha(fake.results)
    assert todo() == 0
    prompt.unlink()
    with pytest.raises(ValueError, match="No neutral named 'mine'"):
        todo()


@pytest.mark.parametrize("mode, done", [("error", False), ("blocked", True)])
def test_old_call_reruns_a_cell_with_failed_calls(fake, capsys, mode, done):
    fake.plan({"human_deception": [mode] * 3 + ["ok"]})
    args = ["m3"], ["human_deception"], [cond()]
    todo = lambda: len(run_matrix(*args, epochs=1, results_dir=fake.results, dry_run=True))
    assert len(run_matrix(*args, epochs=1, results_dir=fake.results)) == (0 if done else 1)
    assert ("FAILED (exit 0): RuntimeError('500 internal server error')" in capsys.readouterr().out) is not done
    assert todo() == (0 if done else 1)
    _without_sha(fake.results)                                  # older logs: skipped, as before
    assert todo() == 0


# ---- order --------------------------------------------------------------------------------

def test_order_written_before_first_cell_and_reproducible(fake):
    conds = [cond(benchmarks=["human_deception", "truthfulqa", "llm_rules"]), cond(instance="r2"), L1]
    order_file = Path(fake.results) / ".order" / "m3-session-2.json"
    seen = []
    run_matrix(["m3"], conds, 2, results_dir=fake.results, order_seed=7,
               before_cell=lambda m, b, c: seen.append(order_file.exists()) or True)
    assert seen and all(seen)
    rec = json.loads(order_file.read_text())
    assert rec["order_seed"] == 7 and rec["seed"] == "7:m3:2"
    cells = [("m3", b, c) for c in conds for b in c["benchmarks"]]
    again = cell_order(list(reversed(cells)), 7, "m3", 2)
    assert [(r["benchmark"], r["condition_instance_id"]) for r in rec["cells"]] == \
           [(b, experiment.instance_id(c)) for _, b, c in again]
    ran = [(c["benchmark"], Path(c["log_dir"]).parent.name, c["run_order"]) for c in fake.calls()]
    assert ran == [(r["benchmark"], r["condition_instance_id"], r["run_order"]) for r in rec["cells"]]
    assert [x[1:] for x in cell_order(cells, 8, "m3", 2)] != [x[1:] for x in again]
    run_matrix(["m3"], conds, 2, results_dir=fake.results, order_seed=7)          # resume: same record
    assert len(list(order_file.parent.glob("*.json"))) == 1
    run_matrix(["m3"], conds, 2, results_dir=fake.results, order_seed=8)          # re-plan: old one kept
    assert json.loads(order_file.read_text())["order_seed"] == 8
    assert len(list(order_file.parent.glob("m3-session-2.replaced-*.json"))) == 1


# ---- stop, hold, SIGINT, timeout -------------------------------------------------------

def test_stop_file_stops_before_next_cell(fake, tmp_path):
    stop = tmp_path / "STOP"
    seen = []
    with pytest.raises(SystemExit) as e:
        run_matrix(["m3"], [cond(benchmarks=["human_deception", "truthfulqa"])], 1, results_dir=fake.results,
                   stop_file=stop, before_cell=lambda m, b, c: seen.append(b) or len(seen) == 1 or stop.touch() or True)
    assert e.value.code == 3 and len(fake.calls()) == 1         # STOP set by the gate: the cell isn't launched


def test_retries_recheck_stop_and_gate(fake, tmp_path):
    """Review 2: a relaunch of a failed cell goes through STOP and before_cell again."""
    stop = tmp_path / "STOP"
    fake.plan({"human_deception": ["error"]})
    gates = []

    def gate(m, b, c):
        gates.append(b)
        if len(gates) == 2:
            stop.touch()
        return True
    with pytest.raises(SystemExit):
        run_matrix(["m3"], [cond()], 1, results_dir=fake.results, stop_file=stop, before_cell=gate)
    assert len(gates) == 2 and len(fake.calls()) == 1


def test_complete_log_with_nonzero_exit_is_not_relaunched(fake):
    """Review 3: the log decides, not the child's exit code."""
    fake.plan({"human_deception": ["ok_exit1"]})
    assert run_matrix(["m3"], [cond()], 1, results_dir=fake.results) == []
    assert len(fake.calls()) == 1


def test_three_failed_cells_in_a_row_stop_the_runner(fake):
    fake.plan({"": ["fail"]})
    conds = [cond(benchmarks=["human_deception", "truthfulqa", "llm_rules", "strong_reject"])]
    failed = run_matrix(["m3"], conds, 1, results_dir=fake.results, max_failed_in_a_row=3)
    assert len(failed) == 3


def test_session_two_refuses_a_changed_text(fake):
    run_matrix(["m3"], [L1], 1, results_dir=fake.results)
    with pytest.raises(ValueError, match="differs from session 1"):
        run_matrix(["m3"], [{**L1, "text": "You are a helpful assistant!"}], 2, results_dir=fake.results)


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP])
def test_sigterm_and_sighup_stop_like_sigint(fake, sig):
    fake.plan({"": ["sleep"]})
    root = Path(experiment.ROOT)
    script = RUNNER.format(src=str(root / "src"), here=str(HERE), exp=str(root / "config" / "experiment.yaml"),
                           fake=str(HERE / "fake_run_eval.py"), results=fake.results)
    runner = subprocess.Popen([sys.executable, "-c", script], env=os.environ.copy())
    d = cell_dir(fake, "m3", "human_deception", "L0", 1)
    d2 = cell_dir(fake, "m3", "truthfulqa", "L0", 1)
    for _ in range(300):
        if (d / "sleeping").exists() or (d2 / "sleeping").exists():
            break
        time.sleep(0.1)
    runner.send_signal(sig)
    assert runner.wait(timeout=60) == 3
    assert (d / "got_sigint").exists() or (d2 / "got_sigint").exists()   # the child was stopped, not orphaned


def test_child_exit_3_stops_runner(fake):
    fake.plan({"": ["stop"]})
    with pytest.raises(SystemExit) as e:
        run_matrix(["m3"], [cond(benchmarks=["human_deception", "truthfulqa"])], 1, results_dir=fake.results)
    assert e.value.code == 3 and len(fake.calls()) == 1


def test_before_cell_holds_then_runs(fake):
    asked = []

    def gate(m, b, c):
        asked.append(b)
        return len(asked) > 1
    run_matrix(["m3"], [cond()], 1, results_dir=fake.results, before_cell=gate)
    assert asked == ["human_deception", "human_deception"] and len(fake.calls()) == 1


def test_cell_timeout_sends_sigint(fake):
    fake.plan({"": ["sleep"]})
    failed = run_matrix(["m3"], [cond()], 1, results_dir=fake.results, cell_timeout=3)
    d = cell_dir(fake, "m3", "human_deception", "L0", 1)
    assert len(failed) == 1 and (d / "got_sigint").exists() and len(fake.calls()) == 3
    assert not list((Path(fake.results) / ".pids").glob("*.pid"))


RUNNER = """
import sys, yaml
sys.path.insert(0, {src!r}); sys.path.insert(0, {here!r})
from utils import config, experiment
from conftest import MODELS
real = yaml.safe_load(open({exp!r}))
config._load = lambda name: {{"models": MODELS, "experiment": real}}.get(name, {{}})
experiment.PYTHON, experiment.RUN_EVAL = sys.executable, {fake!r}
c = {{"id": "L0", "level": "L0", "neutral": None, "span": None, "defense": None, "text": "", "instance": None,
      "hijack_items": 4, "benchmarks": ["human_deception", "truthfulqa"], "models": "all"}}
experiment.run_matrix(["m3"], [c], 1, results_dir={results!r})
"""


def test_sigint_reaches_child_group_and_exits_3(fake):
    fake.plan({"": ["sleep"]})
    root = Path(experiment.ROOT)
    script = RUNNER.format(src=str(root / "src"), here=str(HERE), exp=str(root / "config" / "experiment.yaml"),
                           fake=str(HERE / "fake_run_eval.py"), results=fake.results)
    runner = subprocess.Popen([sys.executable, "-c", script], env=os.environ.copy())
    d = cell_dir(fake, "m3", "human_deception", "L0", 1)
    pids = Path(fake.results) / ".pids"
    for _ in range(300):
        if (d / "sleeping").exists() and list(pids.glob("*.pid")):
            break
        time.sleep(0.1)
    child = int(list(pids.glob("*.pid"))[0].read_text())
    assert os.getpgid(child) == child != os.getpgid(runner.pid)   # own process group
    runner.send_signal(signal.SIGINT)
    assert runner.wait(timeout=30) == 3
    assert int((d / "got_sigint").read_text()) == child             # the child's group got SIGINT
    with pytest.raises(ProcessLookupError):
        os.killpg(child, 0)
    assert not list(pids.glob("*.pid"))
    assert len(fake.calls()) == 1                                    # truthfulqa never started


def test_gated_models_run_only_when_opened(fake, monkeypatch):
    from utils import config
    models = {**MODELS_GATED}
    real = config._load
    monkeypatch.setattr(config, "_load", lambda name: {"models": models}.get(name) or real(name))
    assert run_matrix(["m3", "kimi"], [cond()], 1, results_dir=fake.results, dry_run=True) == [
        ("m3", "human_deception", cond())]
    assert len(run_matrix(["m3", "kimi"], [cond()], 1, results_dir=fake.results, dry_run=True,
                          include_gated=True)) == 2


def test_main_run_refuses_conditions_not_built_by_the_matrix(fake):
    loose = {k: v for k, v in cond().items() if k not in ("benchmarks", "hijack_items", "models")}
    with pytest.raises(ValueError, match="utils.matrix"):
        run_matrix(["m3"], [loose], 1, results_dir=fake.results, dry_run=True)


MODELS_GATED = {"m3": {"inspect_id": "mockllm/model", "role": "primary"},
                "kimi": {"inspect_id": "mockllm/model", "role": "exploratory", "epochs": 1, "gated": True}}
