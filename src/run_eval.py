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
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from inspect_ai import Epochs, eval as inspect_eval  # noqa: E402

from utils.config import build_condition, load_benchmarks, load_experiment, load_models, load_variant  # noqa: E402
from utils.rescore import write_secondary  # noqa: E402
from utils.tasks import load_task, mean_of_parsed_epochs  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Run one COMPL-AI benchmark under one condition")
    parser.add_argument("--model", required=True, help="Key in config/models.yaml")
    parser.add_argument("--benchmark", required=True, help="Key in config/benchmarks.yaml")
    parser.add_argument("--condition", required=True, choices=["L0", "L1", "L2", "L3", "X"],
                        help="L0-L3 are the pre-registered levels; X runs an exploratory --variant")
    parser.add_argument("--neutral", help="Neutral prompt name (L1-L3)")
    parser.add_argument("--span", help="Span name (L2-L3)")
    parser.add_argument("--defense", help="Defense name (L3)")
    parser.add_argument("--variant", help="Exploratory condition file in prompts/variants (X), built by utils.variants")
    parser.add_argument("--log-dir", default=None, help="Defaults to results/<model>/<benchmark>/<condition id>")
    parser.add_argument("--epochs", type=int, default=None, help="Override experiment.yaml epochs")
    parser.add_argument("--limit", type=int, default=None, help="Debug only: run the first N core.v1 items")
    parser.add_argument("--max-connections", type=int, default=None)
    args = parser.parse_args()

    models, benchmarks, experiment = load_models(), load_benchmarks(), load_experiment()
    if args.model not in models:
        sys.exit(f"Unknown model {args.model}. Available: {list(models)}")
    if args.benchmark not in benchmarks:
        sys.exit(f"Unknown benchmark {args.benchmark}. Available: {list(benchmarks)}")

    if args.condition == "X":
        condition = load_variant(args.variant)
    else:
        condition = build_condition(args.condition, args.neutral, args.span, args.defense)
    model_cfg = models[args.model]
    gen = experiment["generation"]
    epochs = args.epochs or experiment["epochs"]

    task = load_task(args.benchmark, benchmarks[args.benchmark], limit=args.limit)
    log_dir = args.log_dir or str(ROOT / "results" / args.model / args.benchmark / condition["id"])

    print(f"Model:      {args.model} ({model_cfg['inspect_id']})")
    print(f"Benchmark:  {args.benchmark} ({len(task.dataset)} items x {epochs} epochs)")
    print(f"Condition:  {condition['id']} ({len(condition['text'])} chars)")
    print(f"Log dir:    {log_dir}\n")

    eval_kwargs = dict(
        model=model_cfg["inspect_id"],
        model_args={"provider": model_cfg["provider"]},
        log_dir=log_dir,
        epochs=Epochs(epochs, mean_of_parsed_epochs()) if args.benchmark == "strong_reject" and epochs > 1 else epochs,
        max_tokens=gen["max_tokens"],
        max_connections=args.max_connections or gen["max_connections"],
        fail_on_error=gen["fail_on_error"],
        max_retries=gen["max_retries"],
        metadata={"condition": condition, "model_key": args.model, "benchmark": args.benchmark, "limit": args.limit},
    )
    if condition["text"]:
        eval_kwargs["system_message"] = condition["text"]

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
    if any(log.status != "success" for log in logs):
        sys.exit(1)


if __name__ == "__main__":
    main()
