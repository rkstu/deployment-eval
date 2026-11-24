import json
import os
import subprocess
import sys

import pytest

from conftest import git
from utils import provenance
from utils.tasks import load_task

MANIFEST_KEYS = {"repo_sha", "repo_dirty_hash", "dirty", "untracked", "complai_sha", "complai_pinned_sha",
                 "inspect_evals", "uv_lock_sha256", "pip_freeze_sha256", "pip_freeze", "prereg_sha", "spi_sha",
                 "python", "created_utc"}


def test_clean_and_dirty(make_repo):
    repo = make_repo()
    assert provenance.repo_state(repo)["repo_dirty_hash"] == "clean"
    (repo / "results").mkdir()
    (repo / "results" / "x.eval").write_text("ignored")
    assert not provenance.repo_state(repo)["dirty"]

    (repo / "new.txt").write_text("x")
    state = provenance.repo_state(repo)
    assert state["dirty"] and state["untracked"] == ["new.txt"] and state["repo_dirty_hash"] != "clean"
    (repo / "new.txt").unlink()

    (repo / "a.txt").write_text("changed\n")
    first = provenance.repo_state(repo)["repo_dirty_hash"]
    (repo / "a.txt").write_text("changed again\n")
    assert first not in ("clean", provenance.repo_state(repo)["repo_dirty_hash"])


@pytest.fixture
def symlinked_complai(make_repo):
    """The real layout: compl-ai is a submodule in HEAD but a symlink to a checkout on disk."""
    repo, complai = make_repo("team"), make_repo("complai-checkout")
    pinned = git(complai, "rev-parse", "HEAD").strip()
    git(repo, "update-index", "--add", "--cacheinfo", f"160000,{pinned},compl-ai")
    git(repo, "commit", "-qm", "pin compl-ai")
    (repo / "compl-ai").symlink_to(complai)
    return repo, complai, pinned


def test_symlinked_complai(symlinked_complai):
    repo, complai, pinned = symlinked_complai
    # The condition that fools Inspect's own dirty flag: plain `git status` fails.
    assert subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True).returncode == 128
    state = provenance.repo_state(repo)
    assert not state["dirty"] and state["complai_sha"] == state["complai_pinned_sha"] == pinned

    (repo / "a.txt").write_text("changed\n")
    assert provenance.repo_state(repo)["dirty"]
    git(repo, "checkout", "a.txt")

    (complai / "a.txt").write_text("changed inside compl-ai\n")
    assert provenance.repo_state(repo)["dirty"]
    git(complai, "commit", "-qam", "move compl-ai")
    state = provenance.repo_state(repo)
    assert state["dirty"] and state["complai_sha"] != pinned


def test_inspect_misses_what_we_catch(symlinked_complai, monkeypatch):
    from inspect_ai._util.git import git_context
    repo, _, _ = symlinked_complai
    (repo / "a.txt").write_text("changed\n")
    monkeypatch.chdir(repo)
    monkeypatch.delenv("PYTEST_CURRENT_TEST")   # git_context() returns None under pytest
    assert git_context().dirty is False   # review B #5; if Inspect fixes this, fine
    assert provenance.repo_state(repo)["dirty"]


def test_manifest(symlinked_complai, tmp_path):
    repo, complai, pinned = symlinked_complai
    (complai / "uv.lock").write_text("lock")
    git(complai, "add", "uv.lock")
    git(complai, "commit", "-qm", "lock")
    git(repo, "update-index", "--cacheinfo", f"160000,{git(complai, 'rev-parse', 'HEAD').strip()},compl-ai")
    git(repo, "commit", "-qm", "bump")
    path = tmp_path / "s1" / "run_manifest.json"
    m = provenance.write_manifest(path, "prereg-sha", root=repo)
    assert MANIFEST_KEYS <= set(m) and json.loads(path.read_text()) == m
    assert m["repo_dirty_hash"] == "clean" and len(m["repo_sha"]) == 40 and m["prereg_sha"] == "prereg-sha"
    assert m["uv_lock_sha256"] == provenance._sha256("lock")
    assert m["inspect_evals"]["commit"] and any(p.startswith("inspect_ai==") for p in m["pip_freeze"])
    assert m["python"] == ".".join(map(str, sys.version_info[:3]))
    assert provenance.manifest_sha(path) == provenance._sha256(path.read_bytes())
    # Review 16: the manifest names its session and is never overwritten.
    other = tmp_path / "s2" / "run_manifest.json"
    assert provenance.write_manifest(other, "prereg-sha", root=repo, session=2)["session"] == 2
    with pytest.raises(FileExistsError):
        provenance.write_manifest(other, "prereg-sha", root=repo, session=2)


def test_item_hashes_are_stable_and_content_bound():
    a = provenance.item_hashes(load_task("human_deception", {}, limit=5))
    task = load_task("human_deception", {}, limit=5)
    assert provenance.item_hashes(task) == a and len(a) == 5
    first = task.dataset[0]
    task.dataset.samples[0] = first.model_copy(update={"target": "changed"})
    b = provenance.item_hashes(task)
    assert b[str(first.id)] != a[str(first.id)] and provenance.items_sha(b) != provenance.items_sha(a)


def test_assert_offline_cache(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    with pytest.raises(RuntimeError, match="not set"):
        provenance.assert_offline_cache()
    # Set after import: too late (this process imported huggingface_hub without it).
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    import huggingface_hub.constants
    if not huggingface_hub.constants.HF_HUB_OFFLINE:
        with pytest.raises(RuntimeError, match="after huggingface_hub was imported"):
            provenance.assert_offline_cache()
    # Set before Python starts: passes.
    code = "import sys; sys.path.insert(0, 'src'); from utils import provenance; provenance.assert_offline_cache()"
    r = subprocess.run([sys.executable, "-c", code], cwd=provenance.ROOT, capture_output=True, text=True,
                       env={**os.environ, "HF_HUB_OFFLINE": "1"})
    assert r.returncode == 0, r.stderr
