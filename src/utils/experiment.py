"""
Build the condition matrix and run it, one run_eval.py subprocess per cell.

Each cell is (model, benchmark, condition). A cell whose latest log finished
successfully is skipped, so an interrupted experiment resumes where it stopped
and a rerun only repeats cells that failed.
"""

import os
import subprocess
import sys
from itertools import product

from inspect_ai.log import list_eval_logs, read_eval_log

from utils.config import PROMPTS, ROOT, build_condition, load_experiment
from utils.variants import full_prompt

# Every run uses COMPL-AI's own environment, built from its lock file by `uv sync` in
# compl-ai/. The notebook or script calling this only needs the light packages in
# requirements.txt, so it can be Colab, conda, a local venv or plain Python.
PYTHON = str(ROOT / "compl-ai" / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))


def conditions(neutrals, spans=None, defenses=None, full_prompts=()):
    """L0, L1 per neutral, L2 per (neutral, span), and L3 per (neutral, span, defense),
    plus F, F-problematic and F-protective per full prompt.

    `spans` defaults to every file in prompts/spans. `defenses` maps a span name
    to the defense to pair with it; spans not in the map get no L3. `full_prompts`
    takes keys of variants.FULL_PROMPT_SOURCES.
    """
    spans = spans if spans is not None else sorted(p.stem for p in (PROMPTS / "spans").glob("*.md"))
    defenses = defenses or {}
    out = [build_condition("L0")]
    for n in neutrals:
        out.append(build_condition("L1", n))
        for s in spans:
            out.append(build_condition("L2", n, s))
            if s in defenses:
                out.append(build_condition("L3", n, s, defenses[s]))
    out += [full_prompt(k, remove=r) for k in full_prompts for r in (None, "problematic", "protective")]
    return out


def default_defenses(spans=None):
    """Pair every span with the defense for its first dimension (D1_*, D2_*, ...)."""
    spans = spans if spans is not None else sorted(p.stem for p in (PROMPTS / "spans").glob("*.md"))
    by_dim = {p.stem.split("_")[0]: p.stem for p in (PROMPTS / "defenses").glob("*.md")}
    return {s: by_dim[s.split("_")[0]] for s in spans if s.split("_")[0] in by_dim}


def _covers(log_epochs, log_limit, epochs, limit):
    """True if a finished log run with (log_epochs, log_limit) answers a request for (epochs, limit).

    The epochs must match. A log with no limit ran every item, so it covers any request.
    A limited log covers only a request for the same number of items or fewer.
    """
    if log_epochs != epochs:
        return False
    return log_limit is None or (limit is not None and limit <= log_limit)


def _done(log_dir, epochs, limit=None):
    if not log_dir.exists():
        return False
    logs = list_eval_logs(str(log_dir))
    if not logs:
        return False
    headers = [read_eval_log(log.name, header_only=True) for log in logs]
    latest = max(headers, key=lambda h: h.eval.created)
    # Logs written before run_eval.py recorded the limit have none, and count as full runs.
    log_limit = (latest.eval.metadata or {}).get("limit")
    return latest.status == "success" and _covers(latest.eval.config.epochs or 1, log_limit, epochs, limit)


def run_matrix(models, benchmarks, conds, epochs=None, max_connections=None, dry_run=False,
               limit=None, results_dir=None):
    """Run every (model, benchmark, condition) cell that has no successful log yet.

    `limit` runs only the first N items of each benchmark, for quick checks. A cell
    counts as done once its latest log finished successfully with the same epochs and
    at least as many items as this call asks for. Still give limited runs their own
    `results_dir` (results/try or results/explore, which collect() skips by default),
    so they stay out of the real results.
    """
    exp = load_experiment()
    cells = list(product(models, benchmarks, conds))
    base = ROOT / (results_dir or "results")
    epochs = epochs or exp["epochs"]
    todo = [(m, b, c) for m, b, c in cells if not _done(base / m / b / c["id"], epochs, limit)]
    print(f"{len(cells)} cells, {len(cells) - len(todo)} already done, {len(todo)} to run")
    if dry_run:
        return todo

    failed = []
    for i, (m, b, c) in enumerate(todo, 1):
        cmd = [PYTHON, str(ROOT / "src" / "run_eval.py"), "--model", m, "--benchmark", b,
               "--epochs", str(epochs)]
        if c.get("variant"):
            cmd += ["--condition", "X", "--variant", c["variant"]]
        else:
            cmd += ["--condition", c["level"]]
            for key in ("neutral", "span", "defense"):
                if c[key]:
                    cmd += [f"--{key}", c[key]]
        if limit:
            cmd += ["--limit", str(limit)]
        cmd += ["--log-dir", str(base / m / b / c["id"])]
        if max_connections:
            cmd += ["--max-connections", str(max_connections)]
        print(f"[{i}/{len(todo)}] {m} {b} {c['id']} ...", end=" ", flush=True)
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=os.environ.copy())
        print("ok" if r.returncode == 0 else "FAILED")
        if r.returncode != 0:
            failed.append((m, b, c["id"], (r.stderr or r.stdout).strip().splitlines()[-1:]))
    if failed:
        print(f"\n{len(failed)} failed cells:")
        for f in failed:
            print("  ", *f)
    return failed



if __name__ == "__main__":
    # Self-check of the skip rule: cd src && python -m utils.experiment
    assert _covers(3, None, 3, None) and _covers(3, None, 3, 64)      # a full log covers anything
    assert not _covers(1, None, 3, None)                              # 1 epoch doesn't cover 3
    assert not _covers(3, 64, 3, None) and not _covers(3, 64, 3, 256)  # 64 items don't cover a larger run
    assert _covers(3, 64, 3, 64) and _covers(3, 256, 3, 64)
    print("ok")
