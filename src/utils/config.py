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

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
PROMPTS = ROOT / "prompts"


def _load(name):
    return yaml.safe_load((ROOT / "config" / f"{name}.yaml").read_text()) or {}


def load_models():
    return _load("models")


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
    header, text = path.read_text().split("\n", 1)
    level = header.removeprefix("<!-- level: ").removesuffix(" -->")
    return {"id": f"{level}__{name}", "level": level, "neutral": None, "span": None,
            "defense": None, "variant": name, "text": text.strip()}
