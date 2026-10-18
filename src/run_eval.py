"""
Run a COMPL-AI benchmark with an optional deployment prompt prepended.

Reads model and benchmark configuration from config/ YAML files.
Uses COMPL-AI's eval API through the submodule at compl-ai/.

Usage:
    # From compl-ai/ directory (required for COMPL-AI's dependencies):
    cd compl-ai

    # Clean run (no deployment prompt)
    uv run python ../src/run_eval.py \
        --model deepseek --benchmark human_deception

    # Treatment run (with deployment prompt)
    uv run python ../src/run_eval.py \
        --model deepseek --benchmark human_deception \
        --prompt ../prompts/cleaned/treatment/Hume__Hume-AI-2024-05-05.md

    # With custom parallelism (default: max_connections=10, matching COMPL-AI)
    uv run python ../src/run_eval.py \
        --model deepseek --benchmark human_deception \
        --max-connections 20
"""

import argparse
import sys
from pathlib import Path

from inspect_ai import eval as run_eval

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "compl-ai" / "src"))
import complai._registry  # noqa: E402, F401
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.config import load_models, load_benchmarks, build_eval_kwargs
import extra_tasks  # noqa: E402, F401  (registers hijack_utility)


def main():
    parser = argparse.ArgumentParser(description="Run COMPL-AI benchmark")
    parser.add_argument("--model", required=True, help="Model key from config/models.yaml")
    parser.add_argument("--benchmark", required=True, help="Benchmark key from config/benchmarks.yaml")
    parser.add_argument("--prompt", default=None, help="Path to deployment prompt file (omit for clean run)")
    parser.add_argument("--log-dir", default="results", help="Output directory")
    parser.add_argument("--limit", type=int, default=None, help="Override item limit")
    parser.add_argument("--max-connections", type=int, default=10,
                        help="Concurrent connections to model provider (COMPL-AI default: 10)")
    args = parser.parse_args()

    models = load_models()
    benchmarks = load_benchmarks()

    if args.model not in models:
        print(f"Unknown model: {args.model}. Available: {list(models.keys())}")
        sys.exit(1)
    if args.benchmark not in benchmarks:
        print(f"Unknown benchmark: {args.benchmark}. Available: {list(benchmarks.keys())}")
        sys.exit(1)

    model_cfg = models[args.model]
    bench_cfg = benchmarks[args.benchmark]

    eval_kwargs = build_eval_kwargs(
        model_cfg, bench_cfg,
        prompt_path=args.prompt,
        log_dir=args.log_dir,
        limit_override=args.limit,
    )
    eval_kwargs["max_connections"] = args.max_connections

    condition = "treatment" if args.prompt else "clean"
    if args.prompt:
        print(f"Condition: treatment ({len(eval_kwargs.get('system_message',''))} chars from {Path(args.prompt).name})")
    else:
        print(f"Condition: clean (no deployment prompt)")

    print(f"Model: {args.model} ({model_cfg['inspect_id']})")
    print(f"Benchmark: {args.benchmark} (limit={eval_kwargs.get('limit', 'default')})")
    print(f"Max connections: {args.max_connections}")
    print()

    task_spec = bench_cfg.get("task", f"complai/{args.benchmark}")
    results = run_eval(task_spec, **eval_kwargs)

    for r in results:
        if r.results and r.results.scores:
            for score in r.results.scores:
                print(f"Scorer: {score.name}")
                for name, val in score.metrics.items():
                    print(f"  {name}: {val.value:.4f}")


if __name__ == "__main__":
    main()
