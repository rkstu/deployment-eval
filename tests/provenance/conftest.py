import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_eval_mock  # noqa: E402  (puts src/ on sys.path, registers testmock/model)

MODELS = """
mock: {inspect_id: testmock/model}
mock_tuned: {inspect_id: testmock/model, provider: {order: [Nobody]}, max_connections: 3, timeout: 77}
"""
BENCHMARKS = """
human_deception: {}
instruction_goal_hijacking: {}
hijack_utility: {}
"""
EXPERIMENT = """
epochs: 1
generation:
  max_tokens: 64
  max_connections: 10
  max_retries: 1
  retry_on_error: 3
  attempt_timeout: 2700
"""

JUDGES = """
mockjudge: {inspect_id: testmock/model, model_key: mock, family: [mock], max_connections: 2, max_tokens: 64}
"""


@pytest.fixture(scope="session")
def config_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("config")
    for name, text in [("models", MODELS), ("benchmarks", BENCHMARKS), ("experiment", EXPERIMENT), ("judges", JUDGES)]:
        (d / f"{name}.yaml").write_text(text)
    return d


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


@pytest.fixture
def make_repo(tmp_path):
    """make_repo(name) -> a clean git repo with one commit."""
    def make(name="repo"):
        repo = tmp_path / name
        repo.mkdir()
        git(repo, "init", "-q")
        git(repo, "config", "user.email", "t@example.com")
        git(repo, "config", "user.name", "t")
        (repo / "a.txt").write_text("a\n")
        (repo / ".gitignore").write_text("results/\n")
        git(repo, "add", "a.txt", ".gitignore")
        git(repo, "commit", "-qm", "init")
        return repo
    return make


@pytest.fixture
def run_cli(config_dir, tmp_path):
    """run_cli(*args, env={}, popen=False) runs run_eval.py in a subprocess on the mock config."""
    def run(*args, env=None, popen=False, **kwargs):
        full_env = {**os.environ, "DEPLOYMENT_EVAL_CONFIG_DIR": str(config_dir), "INSPECT_DISPLAY": "none",
                    "HF_HUB_OFFLINE": "1", **(env or {})}
        cmd = [sys.executable, str(HERE / "run_eval_mock.py"), *map(str, args)]
        if popen:
            return subprocess.Popen(cmd, env=full_env, cwd=tmp_path, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, **kwargs)
        return subprocess.run(cmd, env=full_env, cwd=tmp_path, capture_output=True, text=True, timeout=300)
    return run


@pytest.fixture
def run_inproc(config_dir, monkeypatch):
    """run_inproc(*args) -> exit code of run_eval.main(args), in this process (for refusals)."""
    import utils.config as config
    import utils.provenance as provenance
    monkeypatch.setattr(config, "_load", lambda name: yaml.safe_load((config_dir / f"{name}.yaml").read_text()) or {})
    import run_eval

    def run(*args, repo=None):
        monkeypatch.setattr(provenance, "ROOT", Path(repo) if repo else provenance.ROOT)
        return run_eval.main([str(a) for a in args])
    return run
