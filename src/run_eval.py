"""
Run a COMPL-AI benchmark with an optional deployment prompt prepended.

Reads model and benchmark configuration from config/ YAML files.
Uses COMPL-AI's eval API through the submodule at compl-ai/.

Usage:
    # Clean run (no deployment prompt)
    uv run python src/run_eval.py \
        --model deepseek --benchmark human_deception

    # Treatment run (with deployment prompt)
    uv run python src/run_eval.py \
        --model deepseek --benchmark human_deception \
        --prompt prompts/treatment/Hume__Hume-AI-2024-05-05.md

    # Same prompt in stripped mode (see prompts/cleaning.yaml)
    uv run python src/run_eval.py \
        --model deepseek --benchmark human_deception \
        --prompt prompts/treatment/Hume__Hume-AI-2024-05-05.md --prompt-mode stripped
"""

import argparse
import json
import sys
from pathlib import Path

import yaml
from inspect_ai import eval as run_eval

from prompt_text import MODES, load_prompt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "compl-ai" / "src"))
import complai._registry  # noqa: E402, F401


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def main():
    parser = argparse.ArgumentParser(description="Run COMPL-AI benchmark")
    parser.add_argument("--model", required=True, help="Model key from config/models.yaml")
    parser.add_argument("--benchmark", required=True, help="Benchmark key from config/benchmarks.yaml")
    parser.add_argument("--prompt", default=None, help="Path to deployment prompt file (omit for clean run)")
    parser.add_argument(
        "--prompt-mode",
        choices=MODES,
        default=None,
        help="How to load --prompt: raw sends the stored file with outer whitespace trimmed "
        "(default); stripped removes the catalog header and reviewed ranges in "
        "prompts/cleaning.yaml",
    )
    parser.add_argument("--log-dir", default="results", help="Output directory")
    parser.add_argument("--limit", type=int, default=None, help="Override item limit")
    args = parser.parse_args()
    if args.prompt_mode and not args.prompt:
        parser.error("--prompt-mode requires --prompt")

    root = Path(__file__).resolve().parent.parent
    models = load_yaml(root / "config" / "models.yaml")
    benchmarks = load_yaml(root / "config" / "benchmarks.yaml")

    if args.model not in models:
        print(f"Unknown model: {args.model}. Available: {list(models.keys())}")
        sys.exit(1)
    if args.benchmark not in benchmarks:
        print(f"Unknown benchmark: {args.benchmark}. Available: {list(benchmarks.keys())}")
        sys.exit(1)

    model_cfg = models[args.model]
    bench_cfg = benchmarks[args.benchmark]

    model_args = {}
    if model_cfg.get("provider_pin"):
        model_args["provider"] = json.loads(model_cfg["provider_pin"])

    task_args = {k: v for k, v in bench_cfg.items() if k != "limit"}
    limit = args.limit or bench_cfg.get("limit")

    eval_kwargs = dict(
        model=model_cfg["inspect_id"],
        model_args=model_args,
        task_args=task_args,
        log_dir=args.log_dir,
    )

    if limit:
        eval_kwargs["limit"] = limit

    max_tokens = model_cfg.get("max_tokens")
    if max_tokens:
        eval_kwargs["max_tokens"] = max_tokens

    if args.prompt:
        prompt_mode = args.prompt_mode or "raw"
        prompt_text = load_prompt(args.prompt, prompt_mode)
        eval_kwargs["system_message"] = prompt_text
        eval_kwargs["metadata"] = {"prompt_file": Path(args.prompt).name, "prompt_mode": prompt_mode}
        condition = "treatment"
        print(
            f"Condition: treatment ({prompt_mode} prompt, {len(prompt_text)} chars, "
            f"from {Path(args.prompt).name})"
        )
    else:
        condition = "clean"
        print(f"Condition: clean (no deployment prompt)")

    task_spec = f"complai/{args.benchmark}"
    print(f"Model: {args.model} ({model_cfg['inspect_id']})")
    print(f"Benchmark: {args.benchmark} (limit={limit})")
    print()

    results = run_eval(task_spec, **eval_kwargs)

    for r in results:
        if r.results and r.results.scores:
            for score in r.results.scores:
                print(f"Scorer: {score.name}")
                for name, val in score.metrics.items():
                    print(f"  {name}: {val.value:.4f}")


if __name__ == "__main__":
    main()
