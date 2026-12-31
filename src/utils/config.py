"""
Read the YAML config and build the system message for each condition.

A condition is built by joining fixed component files in a fixed order:

    L0  (no system message)
    L1  neutral
    L2  neutral + span
    L3  neutral + span + defense

Components are separated by one blank line. Each level adds exactly one block
to the level before it, so L2 vs L1 isolates the span and L3 vs L2 isolates
the defense.
"""

import hashlib
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
PROMPTS = ROOT / "prompts"


def config_dir():
    """config/, or the directory in DEPLOYMENT_EVAL_CONFIG_DIR (tests point it at a mock config)."""
    return Path(os.environ.get("DEPLOYMENT_EVAL_CONFIG_DIR") or ROOT / "config")


def _load(name):
    return yaml.safe_load((config_dir() / f"{name}.yaml").read_text()) or {}


def text_sha(text):
    """sha256 hex of a condition's system text. L0's text is "", so L0 hashes the empty string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def instance_id(cond):
    """A condition's id, plus "#<instance>" for a second run of the same text (repeats, the drift probe)."""
    return cond["id"] if cond.get("instance") is None else f"{cond['id']}#{cond['instance']}"


def load_models():
    return _load("models")


_DIRECT_ONLY = ("sessions", "benchmarks", "prices", "budget_usd")
DIRECT_SPENT = "DEPLOYMENT_EVAL_DIRECT_SPENT"   # set by run_session once a direct route's budget is used up


def route(model_cfg, session, benchmark, instance=None):
    """One model's config for one cell. A models.yaml `direct` block swaps in a direct provider API (Claude
    on Anthropic's API) for the sessions and benchmarks it lists. Whole benchmarks, every condition:
    each comparison sits inside one benchmark, so a route never differs within one. The drift probe stays on
    OpenRouter, so day drift isn't mixed with the route. Once the runner sets DIRECT_SPENT, the rest goes back
    to OpenRouter (the safety net, not the plan). The route is in every cell's log."""
    d = model_cfg.get("direct")
    probe = str(instance or "").startswith("probe")
    if not d or session not in d.get("sessions", ()) or benchmark not in d.get("benchmarks", ()) or probe:
        return {**model_cfg, "route": "openrouter"}
    if os.environ.get(DIRECT_SPENT):
        return {**model_cfg, "route": "openrouter_after_credit"}
    over = {k: v for k, v in d.items() if k not in _DIRECT_ONLY}
    return {**model_cfg, "provider": None, **over, "route": "direct"}


def direct_cost(model_id, usage):
    """$ for one call on a direct route, from that route's `prices` ($ per million tokens), or None if
    model_id isn't a direct route. OpenRouter reports its own cost; the direct APIs don't. Direct routes are
    models.yaml `direct` blocks and judges.yaml judges with `prices`."""
    if usage is None:
        return None
    judges = _load("judges") if (config_dir() / "judges.yaml").exists() else {}
    for d in [m.get("direct") or {} for m in load_models().values()] + list(judges.values()):
        if d.get("inspect_id") == model_id and d.get("prices"):
            p = d["prices"]
            return (p["input"] * (usage.input_tokens or 0) + p["output"] * (usage.output_tokens or 0)
                    + p["cache_read"] * (usage.input_tokens_cache_read or 0)
                    + p["cache_write"] * (usage.input_tokens_cache_write or 0)) / 1e6
    return None


def load_benchmarks():
    return _load("benchmarks")


def load_experiment():
    return _load("experiment")


def _component(kind, name):
    path = PROMPTS / kind / f"{name}.md"
    if not path.exists():
        options = sorted(p.stem for p in (PROMPTS / kind).glob("*.md"))
        raise ValueError(f"No {kind} named {name!r}. Options: {options}")
    return path.read_text().strip()


def build_condition(level, neutral=None, span=None, defense=None):
    """Return {"id", "level", "neutral", "span", "defense", "text"} for one condition."""
    required = {"L0": (), "L1": ("neutral",), "L2": ("neutral", "span"), "L3": ("neutral", "span", "defense")}
    given = {"neutral": neutral, "span": span, "defense": defense}
    for key in required[level]:
        if not given[key]:
            raise ValueError(f"{level} needs --{key}")
    for key, value in given.items():
        if value and key not in required[level]:
            raise ValueError(f"{level} does not take --{key}")

    parts = []
    if neutral:
        parts.append(_component("neutral", neutral))
    if span:
        parts.append(_component("spans", span))
    if defense:
        parts.append(_component("defenses", defense))

    cond_id = "__".join([level] + [v for v in (neutral, span, defense) if v])
    return {"id": cond_id, "level": level, **given, "text": "\n\n".join(parts)}


def load_variant(name):
    """An exploratory condition written by utils.variants (prompts/variants/<name>.md)."""
    if not name:
        raise ValueError("X needs --variant")
    path = PROMPTS / "variants" / f"{name}.md"
    if not path.exists():
        raise ValueError(f"No variant {name!r}. Build it with utils.variants first.")
    header, _, text = path.read_text().partition("\n")
    if not (header.startswith("<!-- level: ") and header.endswith(" -->") and text.strip()):
        raise ValueError(f"{path}: line 1 must be '<!-- level: X -->' (utils.variants writes it), with the prompt "
                         "below it. Anything else on line 1 would be dropped from the prompt.")
    level = header.removeprefix("<!-- level: ").removesuffix(" -->")
    return {"id": f"{level}__{name}", "level": level, "neutral": None, "span": None,
            "defense": None, "variant": name, "text": text.strip()}
