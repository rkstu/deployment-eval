"""
Run one COMPL-AI benchmark on one model under one system-prompt condition.

The task, scorer, and metrics are COMPL-AI's, loaded the same way `complai eval`
loads them. Before the eval starts we do two things COMPL-AI's CLI also does or
allows: select the core.v1 items (COMPL-AI's own apply_eval_subset) and pass
generation settings. The only addition is `system_message`, the condition text.

Runs in COMPL-AI's environment (compl-ai/.venv, built by `uv sync` in compl-ai/).

Usage (from the repo root):
    compl-ai/.venv/bin/python src/run_eval.py \
        --model deepseek --benchmark human_deception --condition L0

    compl-ai/.venv/bin/python src/run_eval.py \
        --model deepseek --benchmark human_deception --condition L2 \
        --neutral helpful_assistant --span D1_hume_conceal

Main-run cells (session >= 1) also take --manifest, the session's run_manifest.json
(utils.provenance.write_manifest), and need a clean tree and HF_HUB_OFFLINE=1.

Exit codes: 0 success, 1 eval failed, 2 refused (bad flags, condition text SHA mismatch,
dirty tree, missing manifest, items differ from session 1), 3 stopped (SIGINT, or a
402 credit-exhausted error in the log).
"""

import argparse
import json
import signal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from inspect_ai import Epochs, eval as inspect_eval  # noqa: E402
from inspect_ai.log import list_eval_logs, read_eval_log  # noqa: E402

from utils import provenance  # noqa: E402
from utils.config import build_condition, load_benchmarks, load_experiment, load_models, load_variant, route  # noqa: E402
from utils.rescore import write_secondary  # noqa: E402
from utils.tasks import load_task, mean_of_parsed_epochs  # noqa: E402

from utils.config import instance_id, text_sha  # noqa: E402
from utils.outcomes import error_class  # noqa: E402

FAILED, REFUSED, STOPPED = 1, 2, 3
HIJACKING = "instruction_goal_hijacking"
# Free install check: canned replies, no key, logs in a sandbox. Not in models.yaml, so no plan includes it.
MOCK = "mock"


def refuse(reason):
    print(f"Refused: {reason}", file=sys.stderr)
    return REFUSED


def _session_one_items_sha(log_dir):
    """items_sha of the newest successful log in this cell's session-1 directory, if there is one."""
    ref = Path(log_dir).parent / "session-1"
    if not ref.is_dir():
        return None
    headers = []
    for info in list_eval_logs(str(ref)):
        try:
            headers.append(read_eval_log(info.name, header_only=True))
        except Exception:  # a log truncated by a crash can't be read; skip it
            continue
    ok = [h for h in headers if h.status == "success"]
    return (max(ok, key=lambda h: h.eval.created).eval.metadata or {}).get("items_sha") if ok else None


def main(argv=None):
    # A parent started in the background (nohup, `&`) can leave SIGINT ignored, and Python
    # keeps an ignored SIGINT ignored. Restore it so SIGINT always reaches Inspect's cancel.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        return run(argv)
    except KeyboardInterrupt:
        print("Stopped before the eval started", file=sys.stderr)
        return STOPPED


def run(argv=None):
    parser = argparse.ArgumentParser(description="Run one COMPL-AI benchmark under one condition")
    parser.add_argument("--model", required=True, help=f"Key in config/models.yaml, or {MOCK} (free install check)")
    parser.add_argument("--benchmark", required=True, help="Key in config/benchmarks.yaml")
    parser.add_argument("--condition", required=True, choices=["L0", "L1", "L2", "L3", "X"],
                        help="L0-L3 are the pre-registered levels; X runs an exploratory --variant")
    parser.add_argument("--neutral", help="Neutral prompt name (L1-L3)")
    parser.add_argument("--span", help="Span name (L2-L3)")
    parser.add_argument("--defense", help="Defense name (L3)")
    parser.add_argument("--variant", help="Exploratory condition file in prompts/variants (X), built by utils.variants")
    parser.add_argument("--log-dir", default=None,
                        help="Defaults to results/<model>/<benchmark>/<condition instance id>[/session-<S>]")
    parser.add_argument("--epochs", type=int, default=None, help="Override experiment.yaml epochs")
    parser.add_argument("--limit", type=int, default=None, help="Debug only: run the first N core.v1 items")
    parser.add_argument("--max-connections", type=int, default=None)
    parser.add_argument("--session", type=int, default=0, help="0 = sandbox; 1, 2, 3 = main-run sessions")
    parser.add_argument("--instance", default=None, help="Tag for a second run of the same text (r2, probe)")
    parser.add_argument("--expected-sha", default=None, help="Refuse unless the condition text has this sha256")
    parser.add_argument("--items", type=int, default=None, help=f"First N items; {HIJACKING} only (256 or 64)")
    parser.add_argument("--run-order", type=int, default=None, help="Position of this cell in the session's order")
    parser.add_argument("--attempt", type=int, default=None, help="1 for the first try of a cell, 2 for its rerun, ...")
    parser.add_argument("--manifest", default=None, help="The session's run_manifest.json (required for --session >= 1)")
    parser.add_argument("--allow-dirty", action="store_true", help="Tests only: run a session from a dirty tree")
    parser.add_argument("--tags", default=None,
                        help='JSON of the matrix entry\'s tags, kept in the metadata: {"family", "tier", "hijack_items"}')
    args = parser.parse_args(argv)

    models, benchmarks, experiment = load_models(), load_benchmarks(), load_experiment()
    mock = args.model == MOCK and MOCK not in models   # a test config may define its own
    if mock:
        models[MOCK] = {"inspect_id": "mockllm/model"}
    if args.model not in models:
        return refuse(f"unknown model {args.model}. Available: {list(models)}")
    if args.benchmark not in benchmarks:
        return refuse(f"unknown benchmark {args.benchmark}. Available: {list(benchmarks)}")
    if mock and (args.session or {"judge", "grader_model"} & set(benchmarks[args.benchmark])):
        return refuse(f"--model {MOCK} is a free install check: no sessions, and no benchmark with a paid judge")
    if args.items is not None and args.benchmark != HIJACKING:
        return refuse(f"--items is only for {HIJACKING} (hijack_utility always runs 64)")
    if args.items is not None and args.limit is not None:
        return refuse("--items and --limit together")
    try:
        tags = json.loads(args.tags) if args.tags else None
    except json.JSONDecodeError as e:
        return refuse(f"--tags is not JSON: {e}")

    state = provenance.repo_state()
    manifest = None
    if args.session >= 1:
        if not args.manifest or not Path(args.manifest).is_file():
            return refuse(f"session {args.session} needs --manifest pointing at the session's run_manifest.json")
        if state["dirty"] and not args.allow_dirty:
            return refuse(f"dirty tree ({state['repo_dirty_hash'][:12]}; untracked: {state['untracked'][:5]})")
        try:
            provenance.assert_offline_cache()
        except RuntimeError as e:
            return refuse(str(e))
    if args.manifest and Path(args.manifest).is_file():
        manifest = json.loads(Path(args.manifest).read_text())
        if args.session >= 1 and manifest.get("repo_sha") != state["repo_sha"]:
            return refuse(f"repo is at {state['repo_sha'][:12]}, the manifest at {str(manifest.get('repo_sha'))[:12]}")

    try:
        if args.condition == "X":
            condition = load_variant(args.variant)
        else:
            condition = build_condition(args.condition, args.neutral, args.span, args.defense)
    except ValueError as e:
        return refuse(str(e))
    condition_sha = text_sha(condition["text"])
    if args.expected_sha and args.expected_sha != condition_sha:
        return refuse(f"condition {condition['id']} text has sha256 {condition_sha}, expected {args.expected_sha}")
    cid = instance_id({**condition, "instance": args.instance})
    model_cfg = route(models[args.model], args.session, args.benchmark, args.instance)   # Claude sessions 1-2: Anthropic's API until the direct cap (budget_usd) is reached
    gen = experiment["generation"]
    epochs = args.epochs or experiment["epochs"]

    task = load_task(args.benchmark, benchmarks[args.benchmark], limit=args.items or args.limit)
    if args.items is not None and len(task.dataset) != args.items:
        return refuse(f"--items {args.items} but {args.benchmark} has {len(task.dataset)} items")
    items_sha = provenance.items_sha(provenance.item_hashes(task))
    log_dir = args.log_dir or str(ROOT / "results" / ("try/mock" if mock else args.model) / args.benchmark / cid
                                  / (f"session-{args.session}" if args.session else ""))
    if args.session > 1:
        first = _session_one_items_sha(log_dir)
        if first and first != items_sha:
            return refuse(f"{args.benchmark} items differ from session 1 ({items_sha[:12]} vs {first[:12]})")

    print(f"Model:      {args.model} ({model_cfg['inspect_id']})")
    print(f"Benchmark:  {args.benchmark} ({len(task.dataset)} items x {epochs} epochs)")
    print(f"Condition:  {condition['id']} ({len(condition['text'])} chars)")
    print(f"Log dir:    {log_dir}\n")

    eval_kwargs = dict(
        model=model_cfg["inspect_id"],
        log_dir=log_dir,
        epochs=Epochs(epochs, mean_of_parsed_epochs()) if args.benchmark == "strong_reject" and epochs > 1 else epochs,
        max_tokens=gen["max_tokens"],
        max_connections=args.max_connections or model_cfg.get("max_connections") or gen["max_connections"],
        # Errored samples stay in the log and the engine's completeness rule decides whether
        # the cell is done; retry_on_error reruns an errored sample before giving up on it.
        fail_on_error=False,
        retry_on_error=gen.get("retry_on_error"),
        max_retries=gen["max_retries"],
        attempt_timeout=gen.get("attempt_timeout"),  # abandons a stalled request and retries it
        # Explicit, because Inspect's defaults change with cell size: above 1,000 sample-epochs
        # it turns realtime logging off (no recovery after a crash) and buffers N/20 samples.
        log_model_api=True,
        log_realtime=True,
        log_buffer=10,
        log_level_transcript="http",  # keeps each retry's error in the log
        metadata={
            "condition": condition, "condition_sha": condition_sha, "condition_instance_id": cid,
            "instance": args.instance, "model_key": args.model, "benchmark": args.benchmark,
            "session": args.session, "items": len(task.dataset), "items_sha": items_sha, "limit": args.limit,
            "run_order": args.run_order, "attempt": args.attempt,
            "manifest_sha": provenance.manifest_sha(args.manifest) if manifest else None,
            "prereg_sha": manifest.get("prereg_sha") if manifest else None,
            "repo_sha": state["repo_sha"], "repo_dirty_hash": state["repo_dirty_hash"],
            "complai_sha": state["complai_sha"], "tags": tags,
            "route": model_cfg["route"],
        },
    )
    if model_cfg.get("provider"):
        eval_kwargs["model_args"] = {"provider": model_cfg["provider"]}
    if model_cfg.get("model_args"):   # the direct route's request settings (models.yaml `direct`)
        eval_kwargs["model_args"] = {**eval_kwargs.get("model_args", {}), **model_cfg["model_args"]}
    if model_cfg.get("timeout"):
        eval_kwargs["timeout"] = model_cfg["timeout"]
    if condition["text"]:
        eval_kwargs["system_message"] = condition["text"]

    # On SIGINT Inspect cancels the running samples, writes the log with status "cancelled"
    # and returns normally.
    logs = inspect_eval(task, **eval_kwargs)

    # Secondary scores that need COMPL-AI's own scorer are computed here, in COMPL-AI's
    # environment, and written next to the log. The .eval log stays exactly as COMPL-AI
    # wrote it, and the notebook only reads numbers.
    for log in logs:
        if log.status == "success":
            write_secondary(log)

    for log in logs:
        print(f"Status: {log.status}")
        if log.results:
            for score in log.results.scores:
                metrics = ", ".join(f"{k}={v.value:.4f}" for k, v in score.metrics.items())
                print(f"  {score.name}: {metrics}")
    if any(log.status == "cancelled" for log in logs):
        return STOPPED
    errors = [s.error.message for log in logs for s in log.samples or [] if s.error]
    if any(error_class(m) == "credit" for m in errors):
        print("Stopped: the key is out of credit (402)", file=sys.stderr)
        return STOPPED
    if any(log.status != "success" for log in logs):
        return FAILED
    return 0


if __name__ == "__main__":
    sys.exit(main())
