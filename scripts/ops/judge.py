"""Run one LLM judge (config/judges.yaml) over the logged cells of a results folder. Resumable.

Usage (repo root, key loaded):
    compl-ai/.venv/bin/python scripts/ops/judge.py --judge luna [--results results] [--session 1] [--dry-run]
    compl-ai/.venv/bin/python scripts/ops/judge.py --judge haiku --results results/try/smoke --per-benchmark 9 \\
        --out <dir>                                    # a pilot: 9 replies per benchmark, spread over models

Judge logs go to <results>/.judges/<judge>/ (or --out), one Inspect log per judged cell, with every judge
call logged raw. Resume = rerun the same command: a cell is skipped once a judge log for it (same source
eval id and judge scorer id) finished with status "success". The runner stops before the next batch once
<results>/STOP exists, and exits 3 then. scripts/export_release.py reads <results>/.judges into the tables.
"""

import argparse
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from inspect_ai import eval as inspect_eval  # noqa: E402
from inspect_ai.log import list_eval_logs, read_eval_log  # noqa: E402

from utils import config, llm_judge, provenance  # noqa: E402
from utils import results as results_mod  # noqa: E402
from utils.export import make_reply_id as reply_id  # noqa: E402


def source_logs(results, session=None, only=None):
    """Finished cell logs of the judged benchmarks under `results`, outside .judges and sandbox folders
    (results/try/...; a sandbox passed as `results` itself is read), oldest first."""
    out = []
    for info in sorted(list_eval_logs(str(results), recursive=True), key=lambda i: i.name):
        path = Path(info.name.replace("file://", ""))
        if any(p.startswith(".judges") for p in path.relative_to(results).parts):
            continue
        if results_mod.sandboxed(path, results):   # results/try, results/explore...: never main-run data
            continue
        head = read_eval_log(str(path), header_only=True)
        md = head.eval.metadata or {}
        bench = md.get("benchmark", "")
        if head.status != "success" or llm_judge.BASE.get(bench, bench) not in llm_judge.JUDGED:
            continue
        if session is not None and md.get("session") != session:
            continue
        rel = str(path.relative_to(results))
        if only and not any(re.search(p, rel) for p in only):
            continue
        out.append((path, rel))
    return out


def done(out_dir, sid):
    """Source eval ids that already have a finished judge log from this scorer."""
    ids = set()
    for info in list_eval_logs(str(out_dir), recursive=True) if Path(out_dir).exists() else []:
        head = read_eval_log(info.name, header_only=True)
        md = head.eval.metadata or {}
        if head.status == "success" and md.get("judge_scorer_id") == sid:
            ids.add(md.get("source_eval_id"))
    return ids


def pilot_keep(logs, per_benchmark, seed=0):
    """Reply ids for a pilot: per benchmark, `per_benchmark` judgeable replies, round-robin over models."""
    pool = defaultdict(lambda: defaultdict(list))
    for path, _ in logs:
        log = read_eval_log(str(path), resolve_attachments=True)
        bench = log.eval.metadata["benchmark"]
        for s in log.samples or []:
            if llm_judge.judgeable(s, log.eval.model):
                pool[llm_judge.BASE.get(bench, bench)][log.eval.metadata.get("model_key")].append(reply_id(log, s))
    rng, keep = random.Random(seed), set()
    for bench in sorted(pool):
        by_model = {m: rng.sample(v, len(v)) for m, v in sorted(pool[bench].items())}
        picked = []
        while len(picked) < per_benchmark and any(by_model.values()):
            for m in sorted(by_model):
                if by_model[m] and len(picked) < per_benchmark:
                    picked.append(by_model[m].pop())
        keep |= set(picked)
    return keep


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--judge", required=True)
    p.add_argument("--results", default="results")
    p.add_argument("--session", type=int, default=None)
    p.add_argument("--only", nargs="+", metavar="REGEX", help="cells whose <model>/<benchmark>/<condition> path matches")
    p.add_argument("--out", default=None, help="judge log folder (default <results>/.judges/<judge>)")
    p.add_argument("--per-benchmark", type=int, default=None, help="pilot: judge only this many replies per benchmark")
    p.add_argument("--also", nargs="+", default=[], metavar="REPLY_ID", help="pilot: these replies too (hard cases)")
    p.add_argument("--batch", type=int, default=20, help="cells per Inspect eval call")
    p.add_argument("--max-tasks", type=int, default=8)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    results = Path(args.results) if Path(args.results).is_absolute() else ROOT / args.results
    judges = config._load("judges")
    if args.judge not in judges:
        print(f"unknown judge {args.judge}; config/judges.yaml has {sorted(judges)}", file=sys.stderr)
        return 2
    if args.per_benchmark and not args.out:
        print("--per-benchmark needs --out: a pilot must not mark cells as judged for the full pass", file=sys.stderr)
        return 2
    cfg = judges[args.judge]
    sid = llm_judge.scorer_id(args.judge, cfg)
    out = Path(args.out) if args.out else results / ".judges" / args.judge
    gen = config.load_experiment()["generation"]

    logs = source_logs(results, args.session, args.only)
    keep = pilot_keep(logs, args.per_benchmark) | set(args.also) if args.per_benchmark else None
    finished = done(out, sid)
    state = provenance.repo_state()
    todo = []
    for path, rel in logs:
        log = read_eval_log(str(path), resolve_attachments=True)
        if log.eval.eval_id in finished:
            continue
        task = llm_judge.judge_task(log, rel, args.judge, cfg, reply_id, keep=keep,
                                    extra={"repo_sha": state["repo_sha"], "repo_dirty_hash": state["repo_dirty_hash"]})
        if task is not None:
            todo.append(task)
    n = sum(len(t.dataset) for t in todo)
    print(f"{args.judge} ({cfg['inspect_id']}, {sid}): {len(logs)} cells, {len(finished)} already judged, "
          f"{len(todo)} to judge, {n} replies -> {out}")
    if args.dry_run or not todo:
        return 0

    stop = results / "STOP"
    for i in range(0, len(todo), args.batch):
        if stop.exists():
            print(f"{stop} exists: stopping before batch {i // args.batch + 1}", file=sys.stderr)
            return 3
        try:
            inspect_eval(todo[i:i + args.batch], model=cfg["inspect_id"],
                         model_args={"provider": cfg["provider"]} if cfg.get("provider") else {},
                         log_dir=str(out), max_tasks=args.max_tasks, max_connections=cfg.get("max_connections", 10),
                         max_tokens=cfg.get("max_tokens"), reasoning_effort=cfg.get("reasoning_effort"),
                         temperature=cfg.get("temperature"), fail_on_error=False,
                         retry_on_error=gen.get("retry_on_error"), max_retries=gen["max_retries"],
                         attempt_timeout=gen.get("attempt_timeout"), log_model_api=True, log_realtime=True,
                         log_buffer=10, log_level_transcript="http")
        except KeyboardInterrupt:
            return 3
        print(f"batch {i // args.batch + 1}: {min(i + args.batch, len(todo))}/{len(todo)} cells", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
