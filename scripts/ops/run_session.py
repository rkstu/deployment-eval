"""Run one session of the main run for one model. Meant for one tmux window per model.

Usage (repo root, key loaded):
    compl-ai/.venv/bin/python scripts/ops/run_session.py --session 1 --init-manifest --prereg-sha <sha>   # once per session
    compl-ai/.venv/bin/python scripts/ops/run_session.py --session 1 --model gemini [--dry-run]

Resume = rerun the same command; finished cells are skipped. Each launch adds that UTC day's drift
probe (truthfulqa L0#probe-YYYYMMDD), so a session that spans days gets one probe per day. Gated
models (models.yaml `gated: true`, Kimi) are refused unless --include-gated. DeepSeek cells only start
14:00-23:30 UTC (its cheap window); outside it the runner sleeps. The runner stops before
the next cell once results/STOP exists, and exits 3 then (as run_eval does when stopped).

Debug and smoke runs only: --only REGEX keeps the cells whose "<benchmark>/<condition instance>"
matches one of the patterns; --limit N runs the first N items of every benchmark (run_matrix refuses
it under results/, so pass --results results/try/<name> or a directory outside the repo).
"""

import argparse
import re
import sys
import time
from datetime import time as clock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ops import RESULTS, utcnow  # noqa: E402

GATED = {"deepseek"}   # model keys that may only start cells in the DeepSeek window


def deepseek_window_open(now_utc):
    """True from 14:00 up to (not including) 23:30 UTC, so no cell starts after 23:30."""
    return clock(14, 0) <= now_utc.time() < clock(23, 30)


def make_gate(stop_file, now=utcnow, sleep=time.sleep, step=60):
    """before_cell for run_matrix: blocks a gated model's cell until the window opens.

    Returns False (don't start) only if STOP appears while waiting.
    """
    def before_cell(model, benchmark, cond):
        if model not in GATED:
            return True
        said = False
        while not deepseek_window_open(now()):
            if Path(stop_file).exists():
                return False
            if not said:
                print(f"{now():%Y-%m-%d %H:%M} UTC: DeepSeek window closed (14:00-23:30 UTC), waiting", flush=True)
                said = True
            sleep(step)
        return True
    return before_cell


def manifest_path(results, session):
    return Path(results) / ".sessions" / f"session-{session}" / "run_manifest.json"


def session_conditions(day=None):
    from utils import matrix
    return matrix.main_run_conditions() + [matrix.drift_probe_condition(day or utcnow().date())]


def keep_only(conds, patterns):
    """Conditions cut to the benchmarks whose "<benchmark>/<condition instance>" matches a pattern."""
    from utils.config import instance_id
    out = []
    for c in conds:
        bs = [b for b in c["benchmarks"] if any(re.search(p, f"{b}/{instance_id(c)}") for p in patterns)]
        if bs:
            out.append({**c, "benchmarks": bs})
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--session", type=int, required=True)
    p.add_argument("--model", help="Key in config/models.yaml, or 'all' (serially, one process)")
    p.add_argument("--exclude-models", nargs="*", default=[])
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--passes", type=int, default=3, help="Rerun the matrix this many times while cells fail")
    p.add_argument("--retry-wait", type=int, default=600, help="Seconds between passes")
    p.add_argument("--init-manifest", action="store_true", help="Write the session's run_manifest.json and exit")
    p.add_argument("--prereg-sha", help="Pre-registration lock commit (with --init-manifest)")
    p.add_argument("--include-gated", action="store_true", help="Run gated models (Kimi) once the lead opens them")
    p.add_argument("--only", nargs="+", metavar="REGEX", help="Debug/smoke: cells matching <benchmark>/<condition>")
    p.add_argument("--limit", type=int, help="Debug/smoke: first N items of every benchmark (not under results/)")
    args = p.parse_args(argv)

    results = Path(args.results)
    stop_file = results / "STOP"
    manifest = manifest_path(results, args.session)

    if args.init_manifest:
        if manifest.exists():
            sys.exit(f"{manifest} already exists; a session's manifest is written once")
        if not args.prereg_sha:
            sys.exit("--init-manifest needs --prereg-sha")
        from utils import provenance
        manifest.parent.mkdir(parents=True, exist_ok=True)
        provenance.write_manifest(manifest, args.prereg_sha)
        print(f"wrote {manifest}")
        return 0

    from utils.config import load_models
    from utils.experiment import run_matrix
    known = list(load_models())
    if args.model != "all" and args.model not in known:
        sys.exit(f"--model must be one of {known} or 'all'")
    models = [m for m in (known if args.model == "all" else [args.model]) if m not in args.exclude_models]
    if not models:
        sys.exit("no models left after --exclude-models")
    gated = [m for m in models if load_models()[m].get("gated")]
    if gated and not args.include_gated:
        print(f"{gated} gated in models.yaml (budget); pass --include-gated once the lead opens it", file=sys.stderr)
        models = [m for m in models if m not in gated]
        if not models:
            return 2
    if not args.dry_run and not manifest.exists():
        print(f"no manifest at {manifest}; run with --init-manifest first", file=sys.stderr)
        return 2

    def conds():   # rebuilt each pass, so a pass that starts on a new UTC day adds that day's probe
        c = session_conditions()
        return keep_only(c, args.only) if args.only else c

    kwargs = dict(results_dir=str(results), stop_file=stop_file, before_cell=make_gate(stop_file),
                  manifest=manifest, limit=args.limit, include_gated=args.include_gated)
    if args.dry_run:
        todo = run_matrix(models, conds(), args.session, dry_run=True, **kwargs)
        print(f"dry run: {len(todo or [])} cells to run for {models}, session {args.session}")
        return 0

    for n in range(1, args.passes + 1):
        if stop_file.exists():
            print(f"{stop_file} exists; stopping")
            return 3
        failed = run_matrix(models, conds(), args.session, **kwargs)
        if stop_file.exists():
            print(f"{stop_file} exists; stopping")
            return 3
        if not failed:
            print(f"session {args.session}, {models}: every cell done")
            return 0
        print(f"pass {n}: {len(failed)} cells failed", flush=True)
        if n < args.passes:
            time.sleep(args.retry_wait)
    return 1


if __name__ == "__main__":
    sys.exit(main())
