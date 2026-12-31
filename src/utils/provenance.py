"""
What code, data and environment produced a run.

Inspect records the repo's short SHA and a `dirty` flag, but the flag reads False even on a
dirty tree here: it ignores `git status`'s exit code, and `git status` fails (exit 128)
because compl-ai is a symlink where git expects a submodule. So we check the tree ourselves,
leaving compl-ai out of the parent repo's diff and checking it on its own.

Each session writes one run_manifest.json (write_manifest); every eval in the session
records its sha256 (manifest_sha) in its metadata.

Offline datasets. human_deception and tensor_trust (hijacking, hijack_utility) come from the
Hugging Face hub with no revision pin (inspect_evals pins truthfulqa and simpleqa_verified), so a
session should run with HF_HUB_OFFLINE=1 once the cache is warm. Warm it once per machine, with the
network on:

    cd src && ../compl-ai/.venv/bin/python -c "from utils.tasks import load_task; \
        from utils.config import load_benchmarks; \
        [load_task(b, a) for b, a in load_benchmarks().items()]"

(simpleqa_verified also needs OPENROUTER_API_KEY set to build its grader; the dataset is
cached before that fails.) Then export HF_HUB_OFFLINE=1 in the shell that starts the session.
It has to be in the environment when Python starts, because `datasets` and `huggingface_hub`
read it at import, and run_eval.py imports them before main() runs.
"""

import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from utils.config import ROOT

SPI_REPO = Path.home() / "claude-workspace" / "scratch" / "spi" / "repo"


def _git(root, *args):
    r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {root}: {r.stderr.strip()}")
    return r.stdout


def _sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode("utf-8")).hexdigest()


def _file_sha(path):
    path = Path(path)
    return _sha256(path.read_bytes()) if path.exists() else None


def repo_state(root=None):
    """Full SHA and dirtiness of the team repo and of its compl-ai checkout.

    Dirty means any of: a tracked change against HEAD (outside compl-ai), an untracked file
    that isn't ignored, compl-ai checked out at a commit other than the one HEAD pins, or a
    change inside compl-ai. `repo_dirty_hash` is "clean" or the sha256 of all of that.
    """
    root = Path(root or ROOT)
    diff = _git(root, "diff", "HEAD", "--", ".", ":(exclude)compl-ai")
    untracked = _git(root, "ls-files", "--others", "--exclude-standard").splitlines()
    complai = root / "compl-ai"
    complai_sha = complai_status = pinned = None
    if (complai / ".git").exists():
        complai_sha = _git(complai, "rev-parse", "HEAD").strip()
        complai_status = _git(complai, "status", "--porcelain")
        tree = _git(root, "ls-tree", "HEAD", "compl-ai").split()
        pinned = tree[2] if tree else None
    complai_moved = bool(pinned and complai_sha != pinned)
    dirty = bool(diff or untracked or complai_status or complai_moved)
    blob = json.dumps([diff, untracked, complai_status, complai_sha if complai_moved else None])
    return {
        "repo_sha": _git(root, "rev-parse", "HEAD").strip(),
        "dirty": dirty,
        "repo_dirty_hash": _sha256(blob) if dirty else "clean",
        "untracked": untracked,
        "complai_sha": complai_sha,
        "complai_pinned_sha": pinned,
    }


def _inspect_evals():
    try:
        dist = metadata.distribution("inspect_evals")
    except metadata.PackageNotFoundError:
        return {"version": None, "commit": None}
    url = json.loads(dist.read_text("direct_url.json") or "{}")
    return {"version": dist.version, "commit": url.get("vcs_info", {}).get("commit_id")}


def _freeze():
    """`pip freeze`-style lines for the running environment, sorted (no subprocess, no pip needed)."""
    return sorted({f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()}, key=str.lower)


def write_manifest(path, prereg_sha, root=None, session=None):
    """Write the session's run_manifest.json and return it as a dict. Never overwrites one."""
    if Path(path).exists():
        raise FileExistsError(f"{path} exists; a session's manifest is written once")
    root = Path(root or ROOT)
    state = repo_state(root)
    freeze = _freeze()
    spi = _git(SPI_REPO, "rev-parse", "HEAD").strip() if (SPI_REPO / ".git").exists() else None
    manifest = {
        **state,
        "inspect_evals": _inspect_evals(),
        "uv_lock_sha256": _file_sha(root / "compl-ai" / "uv.lock"),
        "pip_freeze_sha256": _sha256("\n".join(freeze)),
        "pip_freeze": freeze,
        "prereg_sha": prereg_sha,
        "session": session,
        "spi_sha": spi,
        "python": platform.python_version(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def manifest_sha(path):
    return _file_sha(path)


def assert_offline_cache():
    """Raise unless Hugging Face is in offline mode for this process.

    HF_HUB_OFFLINE must already be "1" in the environment: the libraries read it at import
    (see the module docstring), so setting it here would be too late to take effect.
    """
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise RuntimeError("HF_HUB_OFFLINE=1 is not set. Warm the cache once (utils/provenance.py), "
                           "then export HF_HUB_OFFLINE=1 before starting the session.")
    import huggingface_hub.constants
    if not huggingface_hub.constants.HF_HUB_OFFLINE:
        raise RuntimeError("HF_HUB_OFFLINE was set after huggingface_hub was imported, so it has no effect.")


def item_hashes(task):
    """{sample id: sha256 of the item as the model and scorer see it (input, target, choices, metadata)}."""
    def dump(sample):
        inp = sample.input if isinstance(sample.input, str) else [m.model_dump(exclude={"id"}) for m in sample.input]
        return json.dumps([inp, sample.target, sample.choices, sample.metadata], sort_keys=True, default=str)
    return {str(s.id): _sha256(dump(s)) for s in task.dataset}


def items_sha(hashes):
    """One sha256 over an item_hashes() dict, for the eval metadata."""
    return _sha256(json.dumps(hashes, sort_keys=True))
