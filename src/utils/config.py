"""
Load experiment configuration from YAML files.

Shared by run_eval.py and notebooks. Single source of truth
for how config maps to Inspect's eval API.
"""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_models():
    return load_yaml(ROOT / "config" / "models.yaml")


def load_benchmarks():
    return load_yaml(ROOT / "config" / "benchmarks.yaml")


def build_eval_kwargs(model_cfg, bench_cfg, prompt_path=None, log_dir="results", limit_override=None):
    """Build kwargs dict for inspect_ai.eval() from our config.

    Follows the same parameter passing that COMPL-AI's CLI uses:
    - task_args → passed to task_create() as **kwargs (identical to --task-config)
    - model_args → provider pin (identical to -M provider=...)
    - system_message, max_tokens → GenerateConfig via **kwargs
    - max_connections → Inspect's concurrent request limit
    """
    model_args = {}
    if model_cfg.get("provider_pin"):
        model_args["provider"] = json.loads(model_cfg["provider_pin"])

    task_args = {k: v for k, v in bench_cfg.items() if k not in ("limit", "task", "sample_ids")}
    limit = limit_override or bench_cfg.get("limit")
    sample_ids = bench_cfg.get("sample_ids")

    kwargs = dict(
        model=model_cfg["inspect_id"],
        model_args=model_args,
        task_args=task_args,
        log_dir=log_dir,
        max_connections=10,
        fail_on_error=0.3,
    )

    if sample_ids and not limit_override:
        kwargs["sample_id"] = sample_ids  # fixed items, so clean and treatment always match
    elif limit:
        kwargs["limit"] = limit

    max_tokens = model_cfg.get("max_tokens")
    if max_tokens:
        kwargs["max_tokens"] = max_tokens

    if prompt_path:
        p = Path(prompt_path)
        if not p.is_absolute():
            p = (ROOT / p).resolve()
        kwargs["system_message"] = p.read_text().strip()

    return kwargs
