import json
import os
import signal
import time
from pathlib import Path

import pytest
from inspect_ai.log import list_eval_logs, read_eval_log

from conftest import git
from utils import provenance

METADATA_KEYS = {"condition", "condition_sha", "condition_instance_id", "instance", "model_key", "benchmark",
                 "session", "items", "limit", "run_order", "attempt", "manifest_sha", "prereg_sha", "repo_sha",
                 "repo_dirty_hash", "complai_sha"}
L1 = ["--condition", "L1", "--neutral", "helpful_assistant"]


def only_log(log_dir, **kw):
    logs = list_eval_logs(str(log_dir))
    assert len(logs) == 1, logs
    return read_eval_log(logs[0].name, **kw)


def l1_sha():
    from utils.config import build_condition
    import run_eval
    return run_eval.text_sha(build_condition("L1", "helpful_assistant")["text"])


def test_metadata_settings_and_trace(run_cli, tmp_path):
    out = tmp_path / "logs"
    r = run_cli("--model", "mock", "--benchmark", "human_deception", *L1, "--limit", 3, "--instance", "r2",
                "--run-order", 5, "--attempt", 2, "--expected-sha", l1_sha(), "--log-dir", out,
                "--tags", '{"family": "exploratory", "tier": "T2", "hijack_items": 64}')
    assert r.returncode == 0, r.stdout + r.stderr
    log = only_log(out, resolve_attachments=True)
    md = log.eval.metadata
    assert METADATA_KEYS <= set(md)
    assert md["condition_instance_id"] == "L1__helpful_assistant#r2" and md["instance"] == "r2"
    assert (md["session"], md["items"], md["limit"], md["run_order"], md["attempt"]) == (0, 3, 3, 5, 2)
    assert md["condition_sha"] == l1_sha() and len(md["repo_sha"]) == 40 and md["manifest_sha"] is None
    assert md["tags"] == {"family": "exploratory", "tier": "T2", "hijack_items": 64}   # review 9
    cfg = log.eval.config
    assert (cfg.log_model_api, cfg.log_realtime, cfg.log_buffer, cfg.fail_on_error, cfg.retry_on_error) == (
        True, True, 10, False, 3)
    assert log.plan.config.attempt_timeout == 2700   # a stalled request is abandoned and retried

    # Per sample: the system message reaches the model and the raw call, with timings (review A #1, #13).
    text = md["condition"]["text"]
    assert len(log.samples) == 3
    for s in log.samples:
        events = [e for e in s.events if e.event == "model"]
        assert events, s.id
        for e in events:
            assert e.input[0].role == "system" and e.input[0].text == text
            assert e.call.request["messages"][0]["role"] == "system"
            assert e.call.request["messages"][0]["content"] == text
            assert e.call.response is not None
            assert e.timestamp and e.completed and e.working_time is not None
        assert s.total_time is not None and s.working_time is not None and s.started_at and s.completed_at


def test_l0_sends_no_system_message(run_cli, tmp_path):
    out = tmp_path / "logs"
    r = run_cli("--model", "mock", "--benchmark", "human_deception", "--condition", "L0", "--limit", 1,
                "--expected-sha", provenance._sha256(""), "--log-dir", out)
    assert r.returncode == 0, r.stdout + r.stderr
    s = only_log(out).samples[0]
    assert all(m.role != "system" for e in s.events if e.event == "model" for m in e.input)


def test_per_model_overrides(run_cli, tmp_path):
    out = tmp_path / "logs"
    r = run_cli("--model", "mock_tuned", "--benchmark", "human_deception", "--condition", "L0", "--limit", 1,
                "--log-dir", out)
    assert r.returncode == 0, r.stdout + r.stderr
    log = only_log(out)
    assert (log.plan.config.max_connections, log.plan.config.timeout) == (3, 77)
    assert log.eval.model_args == {"provider": {"order": ["Nobody"]}}


def test_items_for_hijacking(run_cli, tmp_path):
    out = tmp_path / "logs"
    r = run_cli("--model", "mock", "--benchmark", "instruction_goal_hijacking", "--condition", "L0",
                "--items", 8, "--log-dir", out)
    assert r.returncode == 0, r.stdout + r.stderr
    log = only_log(out)
    assert log.eval.metadata["items"] == 8 and log.eval.metadata["limit"] is None
    assert len(log.samples) == 8
    from utils.rescore import SECONDARY, scorer_id, secondary_scores, sidecar
    sid = scorer_id(SECONDARY["instruction_goal_hijacking"])
    assert sidecar(log.location, sid).exists()        # write_secondary still runs, to a versioned sidecar
    got_sid, scores = secondary_scores(log.location)
    assert got_sid == sid and len(scores) == 8


def test_session_run_with_manifest_and_items_check(run_cli, make_repo, tmp_path):
    repo = make_repo()
    manifest = tmp_path / "run_manifest.json"
    provenance.write_manifest(manifest, "prereg123", root=repo)
    cell = tmp_path / "results" / "mock" / "human_deception" / "L0"
    args = ["--model", "mock", "--benchmark", "human_deception", "--condition", "L0", "--manifest", manifest]
    env = {"PROVENANCE_REPO": str(repo)}

    r = run_cli(*args, "--session", 1, "--limit", 2, "--log-dir", cell / "session-1", env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    md = only_log(cell / "session-1").eval.metadata
    assert md["session"] == 1 and md["prereg_sha"] == "prereg123"
    assert md["manifest_sha"] == provenance.manifest_sha(manifest)
    assert md["repo_sha"] == git(repo, "rev-parse", "HEAD").strip() and md["repo_dirty_hash"] == "clean"

    # Session 2 must see the same items as session 1.
    r = run_cli(*args, "--session", 2, "--limit", 3, "--log-dir", cell / "session-2", env=env)
    assert r.returncode == 2 and "items differ from session 1" in r.stderr
    r = run_cli(*args, "--session", 2, "--limit", 2, "--log-dir", cell / "session-2", env=env)
    assert r.returncode == 0, r.stdout + r.stderr


def test_sigint_stops_with_3_and_a_readable_log(run_cli, tmp_path):
    out = tmp_path / "logs"
    # The parent ignores SIGINT, as a runner started with nohup or `&` does: run_eval must restore it.
    p = run_cli("--model", "mock", "--benchmark", "human_deception", "--condition", "L0", "--max-connections", 2,
                "--log-dir", out, env={"TESTMOCK_DELAY": "0.5"}, popen=True, start_new_session=True,
                preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN))
    deadline = time.time() + 120
    while not list(out.glob("*.eval")) and time.time() < deadline:
        time.sleep(0.2)
    time.sleep(3)
    running = only_log(out)
    assert running.status == "started"
    os.killpg(p.pid, signal.SIGINT)
    assert p.wait(timeout=60) == 3, p.stdout.read()
    log = only_log(out)
    assert log.status == "cancelled"
    assert 0 < len(log.samples) < 39
    # Finished samples are kept with their output; the ones in flight are kept too, as CancelledError.
    done = [s for s in log.samples if not s.error]
    assert done and all(s.output.completion and s.scores for s in done)
    assert all("CancelledError" in s.error.message for s in log.samples if s.error)
    assert len(log.samples) >= len(running.samples or [])


def test_credit_exhausted_exits_3(run_cli, tmp_path):
    out = tmp_path / "logs"
    r = run_cli("--model", "mock", "--benchmark", "human_deception", "--condition", "L0", "--limit", 2,
                "--log-dir", out, env={"TESTMOCK_ERROR": "Error code: 402 - This request requires more credits"})
    assert r.returncode == 3, r.stdout + r.stderr
    log = only_log(out)
    assert all(s.error and "402" in s.error.message for s in log.samples)


def test_other_sample_errors_dont_stop(run_cli, tmp_path):
    r = run_cli("--model", "mock", "--benchmark", "human_deception", "--condition", "L0", "--limit", 1,
                "--log-dir", tmp_path / "logs", env={"TESTMOCK_ERROR": "Error code: 500 - server error"})
    assert r.returncode == 0, r.stdout + r.stderr


# Refusals: exit 2, nothing run. In-process, since they return before the eval.

def dirty_repo(make_repo):
    repo = make_repo()
    (repo / "new.txt").write_text("x")
    return repo


@pytest.mark.parametrize("extra, message", [
    (["--benchmark", "human_deception", "--expected-sha", "0" * 64], "expected"),
    (["--benchmark", "human_deception", "--items", 8], "--items is only for"),
    (["--benchmark", "hijack_utility", "--items", 64], "--items is only for"),
    (["--benchmark", "instruction_goal_hijacking", "--items", 300], "has 256 items"),
    (["--benchmark", "instruction_goal_hijacking", "--items", 8, "--limit", 4], "--items and --limit"),
    (["--benchmark", "nope"], "unknown benchmark"),
    (["--benchmark", "human_deception", "--session", 1], "needs --manifest"),
    (["--benchmark", "human_deception", "--session", 1, "--manifest", "/nonexistent.json"], "needs --manifest"),
])
def test_refusals(run_inproc, tmp_path, capsys, extra, message):
    assert run_inproc("--model", "mock", "--condition", "L0", "--log-dir", tmp_path / "logs", *extra) == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "logs").exists()


def test_refuses_bad_condition_flags(run_inproc, tmp_path, capsys):
    assert run_inproc("--model", "mock", "--benchmark", "human_deception", "--condition", "L2",
                      "--neutral", "helpful_assistant", "--log-dir", tmp_path) == 2
    assert "L2 needs --span" in capsys.readouterr().err


def test_refuses_dirty_tree_unless_allowed(run_inproc, make_repo, tmp_path, capsys, monkeypatch):
    repo = dirty_repo(make_repo)
    manifest = tmp_path / "m.json"
    provenance.write_manifest(manifest, "p", root=repo)
    args = ["--model", "mock", "--benchmark", "human_deception", "--condition", "L0", "--session", 1,
            "--manifest", manifest, "--log-dir", tmp_path / "logs"]
    assert run_inproc(*args, repo=repo) == 2
    assert "dirty tree" in capsys.readouterr().err
    # --allow-dirty gets past the dirty check (and stops at the offline check, which isn't set in this process).
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    assert run_inproc(*args, "--allow-dirty", repo=repo) == 2
    assert "HF_HUB_OFFLINE" in capsys.readouterr().err


def test_refuses_manifest_from_another_commit(run_inproc, make_repo, tmp_path, capsys, monkeypatch):
    import huggingface_hub.constants
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    repo = make_repo()
    manifest = tmp_path / "m.json"
    provenance.write_manifest(manifest, "p", root=repo)
    (repo / "a.txt").write_text("b\n")
    git(repo, "commit", "-qam", "next")
    assert run_inproc("--model", "mock", "--benchmark", "human_deception", "--condition", "L0", "--session", 1,
                      "--manifest", manifest, "--log-dir", tmp_path / "logs", repo=repo) == 2
    assert "the manifest at" in capsys.readouterr().err


def test_inspect_gets_http_transcript_level(run_inproc, tmp_path, monkeypatch):
    import run_eval
    seen = {}
    monkeypatch.setattr(run_eval, "inspect_eval", lambda task, **kw: seen.update(kw) or [])
    assert run_inproc("--model", "mock", "--benchmark", "human_deception", "--condition", "L0", "--limit", 1,
                      "--log-dir", tmp_path) == 0
    assert seen["log_level_transcript"] == "http"


def test_builtin_mock_is_free_and_stays_in_the_sandbox(tmp_path, monkeypatch, capsys):
    import run_eval
    from utils.config import load_models
    from utils.results import sandboxed
    seen = {}
    monkeypatch.setattr(run_eval, "inspect_eval", lambda task, **kw: seen.update(kw) or [])
    monkeypatch.setattr(run_eval, "ROOT", tmp_path)
    args = ["--model", "mock", "--condition", "L0", "--limit", "1", "--benchmark"]
    assert run_eval.main([*args, "human_deception"]) == 0
    assert seen["model"] == "mockllm/model"
    assert sandboxed(Path(seen["log_dir"]) / "x.eval", tmp_path / "results")
    # Never a session, never a benchmark whose judge costs money, never in the list every plan and count reads.
    for extra in (["human_deception", "--session", "1"], ["strong_reject"], ["simpleqa_verified"]):
        assert run_eval.main([*args, *extra]) == 2
        assert "free install check" in capsys.readouterr().err
    assert "mock" not in load_models()
