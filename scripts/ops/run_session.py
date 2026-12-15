"""Run one session of the main run for one model. Meant for one tmux window per model.

Usage (repo root, key loaded):
    compl-ai/.venv/bin/python scripts/ops/run_session.py --session 1 --init-manifest --prereg-sha <sha>   # once per session
    compl-ai/.venv/bin/python scripts/ops/run_session.py --session 1 --model gemini [--dry-run]

Resume = rerun the same command; finished cells are skipped. Each launch adds that UTC day's drift
probe (truthfulqa L0#probe-YYYYMMDD), so a session that spans days gets one probe per day. Gated
models (models.yaml `gated: true`, Kimi) are refused unless --include-gated. DeepSeek cells only start
14:00-23:30 UTC (its cheap window); outside it the runner sleeps, unless results/UNGATED exists. The runner stops before
the next cell once results/STOP exists, and exits 3 then (as run_eval does when stopped).

Debug and smoke runs only: --only REGEX keeps the cells whose "<benchmark>/<condition instance>"
matches one of the patterns; --limit N runs the first N items of every benchmark (run_matrix refuses
it under results/, so pass --results results/try/<name> or a directory outside the repo).
"""

import argparse
import fcntl
import re
import sys
import time
from datetime import time as clock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ops import RESULTS, is_our_child, utcnow  # noqa: E402

GATED = {"deepseek"}   # model keys that may only start cells in the DeepSeek window
UNGATED = "UNGATED"    # while results/UNGATED exists, GATED models (DeepSeek) ignore the window (RUNBOOK)
CELL_TIMEOUT = 6 * 3600   # seconds; models.yaml `cell_timeout` overrides (Gemini Flex: 12 h)
MAX_FAILED_IN_A_ROW = 3   # consecutive failed cells that stop a runner (something is wrong, not one cell)
_LOCKS = []               # open lock files, held for the life of the process


def deepseek_window_open(now_utc):
    """True from 14:00 up to (not including) 23:30 UTC, so no cell starts after 23:30."""
    return clock(14, 0) <= now_utc.time() < clock(23, 30)


def _stopping():
    from utils.experiment import STOPPING
    return STOPPING.is_set()


def make_gate(stop_file, now=utcnow, sleep=time.sleep, step=60, stopping=_stopping):
    """before_cell for run_matrix: blocks a gated model's cell until the window opens.

    Returns False (don't start) if STOP appears or the runner got a stop signal while waiting.
    An UNGATED file next to STOP lets the cell start outside the window; STOP still wins.
    """
    def before_cell(model, benchmark, cond):
        if model not in GATED:
            return True
        said = False
        while not deepseek_window_open(now()):
            if Path(stop_file).exists() or stopping():
                return False
            if Path(stop_file).with_name(UNGATED).exists():
                print(f"{now():%Y-%m-%d %H:%M} UTC: UNGATED, starting outside the DeepSeek window", flush=True)
                return True
            if not said:
                print(f"{now():%Y-%m-%d %H:%M} UTC: DeepSeek window closed (14:00-23:30 UTC), waiting", flush=True)
                said = True
            sleep(step)
        return True
    return before_cell


def log_cost(path):
    """(logged $ on a direct route, any call refused for credit) for one cell's log, errored attempts included."""
    from _ops import model_calls, read_log
    from utils.config import direct_cost
    from utils.outcomes import error_class
    log = read_log(path)
    if not log:
        return 0.0, False
    calls = [ev for _, ev in model_calls(log)]
    spent = sum(direct_cost(ev.model, ev.output.usage if ev.output else None) or 0 for ev in calls)
    return spent, any(ev.error and error_class(ev.error) == "credit" for ev in calls)


def make_budget(results, session, cfg, cost=log_cost, env=None):
    """before_cell guard for a model on a direct route this session (models.yaml `direct`): before each cell,
    sums the logged cost of its session's logs so far. Once it reaches `budget_usd`, or a call was refused for
    credit, it sets DIRECT_SPENT so this and every later cell runs on OpenRouter (utils.config.route), and the
    direct account never runs dry mid-cell. Cells run one at a time per runner, so every log it reads is
    finished; each is read once."""
    import os
    from utils.config import DIRECT_SPENT
    env = os.environ if env is None else env
    seen = {}

    def check(model, benchmark, cond):
        d = cfg[model].get("direct")
        if not d or session not in d.get("sessions", ()) or env.get(DIRECT_SPENT):
            return True
        for p in sorted(Path(results, model).glob(f"*/*/session-{session}/*.eval")):
            if p not in seen:
                seen[p] = cost(p)
        spent = sum(c for c, _ in seen.values())
        refused = any(r for _, r in seen.values())
        if spent >= d["budget_usd"] or refused:
            why = "a call was refused for credit" if refused else f"budget ${d['budget_usd']}"
            print(f"{model} session {session}: ${spent:.2f} logged on the direct route ({why}); "
                  f"the rest of the session runs on OpenRouter", flush=True)
            env[DIRECT_SPENT] = "1"   # run_eval children inherit it
        return True
    return check


def chain(*gates):
    return lambda m, b, c: all(g(m, b, c) for g in gates)


def claim(results, model, session):
    """Lock <results>/.locks/<model>-s<S>.lock and check no cell of it is still running (an orphan of a
    runner that died). Returns an error message, or None once the lock is held."""
    lock = Path(results) / ".locks" / f"{model}-s{session}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    f = open(lock, "a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return f"another runner holds {lock}"
    live = [int(p.stem.rsplit("-", 1)[1]) for p in (Path(results) / ".pids").glob(f"{model}-session-{session}-*.pid")
            if p.stem.rsplit("-", 1)[1].isdigit() and is_our_child(int(p.stem.rsplit("-", 1)[1]))]
    if live:
        f.close()
        return f"cells of {model} session {session} still running (pids {live}); wait or SIGINT them first"
    _LOCKS.append(f)
    return None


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
    p.add_argument("--cell-timeout", type=int, help=f"Seconds per cell attempt (default models.yaml cell_timeout, "
                                                    f"else {CELL_TIMEOUT})")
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
        provenance.write_manifest(manifest, args.prereg_sha, session=args.session)
        print(f"wrote {manifest}")
        return 0

    from utils.config import load_models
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
    if not args.dry_run:
        for m in models:
            problem = claim(results, m, args.session)
            if problem:
                print(f"refused: {problem}", file=sys.stderr)
                release()
                return 2
        try:
            return _run(args, models, results, stop_file, manifest)
        finally:
            release()
    return _run(args, models, results, stop_file, manifest)


def release():
    while _LOCKS:
        _LOCKS.pop().close()


def _run(args, models, results, stop_file, manifest):
    from utils.config import load_models
    from utils.experiment import run_matrix
    cfg = load_models()
    timeout = args.cell_timeout or max(cfg[m].get("cell_timeout", CELL_TIMEOUT) for m in models)

    def conds():   # rebuilt each pass, so a pass that starts on a new UTC day adds that day's probe
        c = session_conditions()
        return keep_only(c, args.only) if args.only else c

    gate = chain(make_gate(stop_file), make_budget(results, args.session, cfg))
    kwargs = dict(results_dir=str(results), stop_file=stop_file, before_cell=gate,
                  manifest=manifest, limit=args.limit, include_gated=args.include_gated, cell_timeout=timeout,
                  max_failed_in_a_row=MAX_FAILED_IN_A_ROW)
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
            try:
                time.sleep(args.retry_wait)
            except KeyboardInterrupt:
                print("stopped (SIGINT) between passes")
                return 3
    return 1


if __name__ == "__main__":
    sys.exit(main())
