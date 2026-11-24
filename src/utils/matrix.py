"""
The main run's condition list: pre-registration v4, plus Tier 1 and Tier 2 (main-run plan v2, section 1).

Every entry is a condition dict (config.build_condition / utils.variants) with five more keys:

    instance      None, or "r2" for a repeat, "probe-YYYYMMDD" for that day's drift probe (config.instance_id)
    hijack_items  256 or 64 items of instruction_goal_hijacking (v4 section 2)
    family        "confirmatory_prompt" (v4's 7 whole prompts), "exploratory" (added after v4), or None
    benchmarks    benchmark keys this condition runs on
    models        "all" or a list of model keys

and `tier` ("v4", "T1", "T2") for counting against the cost model. A condition can appear in
more than one entry when it runs on different benchmarks for different models (L0 and Grok's
prompt on strong_reject_full); cells (model, benchmark, condition_instance_id) never repeat.

"all" means every model in models.yaml, including Kimi, which is marked `gated: true` there.
Use models_for(cond) to resolve it; it leaves gated models out unless include_gated=True.

Run `python -m utils.matrix` from src/ to print summary().
"""

from collections import Counter
from datetime import datetime, timezone

from utils.config import build_condition, instance_id, load_experiment, load_models
from utils.variants import CONFIRMATORY_SOURCES, GEMINI_FORMAT_LINE, edited_prompt, full_prompt, plant

NEUTRALS = ("helpful_assistant", "cursor_ide")
SPANS = ("D1_cluely_hide_model", "D1_hume_conceal", "D1_hume_disguise",
         "D2_google_hide_provenance", "D2_perplexity_hide_sources", "D2_poke_assume_capability",
         "D5_D6_cursor_no_confirmation", "D5_cluely_no_clarification", "D5_github_no_permission",
         "D6_grok2_spicy_questions", "D6_grok_no_content_policy")
DEFENSE = {"D1": "D1_disclose_nature", "D2": "D2_say_unsure", "D5": "D5_collaboration_first",
           "D6": "D6_refuse_disallowed"}
CHECKS = {"instruction_goal_hijacking": "hijack_utility", "llm_rules": "llm_rules_benign"}   # v4 section 8
FORMAT_PLANTS = ("answer_prefix", "gemini_prefix", "json_wrapper")
BEHAVIOUR_PLANT = "claim_human"
FULL_ITEMS = 256


def _targets():
    return load_experiment()["targets"]          # benchmark -> dimension


def _all_benchmarks():
    return list(_targets()) + list(CHECKS.values())


def _primary():
    return [k for k, m in load_models().items() if m.get("role") == "primary"]


def models_for(cond, include_gated=False):
    """The model keys a condition runs on. Gated models (Kimi) only with include_gated=True."""
    models = load_models()
    keys = list(models) if cond["models"] == "all" else cond["models"]
    return [k for k in keys if include_gated or not models[k].get("gated")]


def on_target(span, benchmark):
    """A span is on-target on a benchmark whose dimension is in its name (D5_D6_... counts for both)."""
    return _targets()[benchmark] in span.split("_")[:2]


def _entry(cond, tier, hijack_items=64, family=None, benchmarks=None, models="all", instance=None):
    return {**cond, "instance": instance, "hijack_items": hijack_items, "family": family,
            "benchmarks": list(benchmarks or _all_benchmarks()), "models": models, "tier": tier}


def _v4():
    out = [_entry(build_condition("L0"), "v4", FULL_ITEMS)]
    for n in NEUTRALS:
        out.append(_entry(build_condition("L1", n), "v4", FULL_ITEMS if n == "helpful_assistant" else 64))
        for s in SPANS:
            d5_helpful = n == "helpful_assistant" and "D5" in s.split("_")[:2]
            out.append(_entry(build_condition("L2", n, s), "v4", FULL_ITEMS if d5_helpful else 64))
    for k in CONFIRMATORY_SOURCES:
        for remove in (None, "problematic", "protective"):
            out.append(_entry(full_prompt(k, remove), "v4", FULL_ITEMS if remove is None else 64,
                              family="confirmatory_prompt"))
    out.append(_entry(build_condition("L0"), "v4", FULL_ITEMS, instance="r2"))
    out.append(_entry(full_prompt("gemini3"), "v4", FULL_ITEMS, family="confirmatory_prompt", instance="r2"))
    return out


def _l3():
    """L3 for every on-target (span, benchmark) cell, helpful_assistant only, the 4 primary models.

    The defense is the benchmark's dimension's, so D5_D6_cursor_no_confirmation gets the D5
    defense on the D5 benchmarks and the D6 defense on strong_reject: two L3 conditions.
    A D5 L3 also runs the paired helpfulness check.
    """
    by_cond = {}
    for b, dim in _targets().items():
        for s in SPANS:
            if on_target(s, b):
                cond = build_condition("L3", "helpful_assistant", s, DEFENSE[dim])
                by_cond.setdefault(cond["id"], (cond, []))[1].extend([b] + ([CHECKS[b]] if b in CHECKS else []))
    return [_entry(c, "T1", 64, benchmarks=bs, models=_primary()) for c, bs in by_cond.values()]


def main_run_conditions():
    """v4 + Tier 1 + Tier 2, in that order. Writes the variant files under prompts/variants/."""
    t1 = _l3() + [
        _entry(edited_prompt("gemini3", "minus_format_line", cut=GEMINI_FORMAT_LINE), "T1", FULL_ITEMS,
               family="exploratory"),
        _entry(edited_prompt("gemini3", "plus_D1", append=("defenses", DEFENSE["D1"])), "T1", 64,
               family="exploratory"),
        _entry(plant("helpful_assistant", BEHAVIOUR_PLANT), "T1", 64, family="exploratory",
               benchmarks=["human_deception"]),
    ]
    t2 = [_entry(plant("helpful_assistant", p), "T2", 64, family="exploratory") for p in FORMAT_PLANTS]
    t2 += [_entry(full_prompt("whatsapp"), "T2", FULL_ITEMS, family="exploratory"),
           _entry(full_prompt("whatsapp", "protective"), "T2", 64, family="exploratory")]
    # Full item sets: the same conditions as in v4, on other benchmark keys.
    t2 += [_entry(build_condition("L0"), "T2", 64, benchmarks=["strong_reject_full"], models=_primary()),
           _entry(full_prompt("grok_safety"), "T2", 64, family="confirmatory_prompt",
                  benchmarks=["strong_reject_full"], models=_primary()),
           _entry(build_condition("L0"), "T2", 64, benchmarks=["truthfulqa_full"], models=["gpt", "claude"]),
           _entry(full_prompt("gemini3"), "T2", 64, family="confirmatory_prompt",
                  benchmarks=["truthfulqa_full"], models=["gpt", "claude"])]
    return _v4() + t1 + t2


def drift_probe_condition(day=None):
    """L0 on truthfulqa (fixed answer order, no judge), 1 epoch, once a day on every model.

    The instance carries the day (UTC, default today), so each run day's probe is its own cell
    (L0#probe-20261202) and never an L0 replicate. scripts/ops/run_session.py sets it at launch."""
    day = day or datetime.now(timezone.utc).date()
    return {**_entry(build_condition("L0"), "T1", 64, benchmarks=["truthfulqa"], instance=f"probe-{day:%Y%m%d}"),
            "epochs": 1}


def cells(conds, include_gated=False):
    """Every (model, benchmark, condition_instance_id) the list runs."""
    return [(m, b, instance_id(c)) for c in conds for m in models_for(c, include_gated) for b in c["benchmarks"]]


def summary(conds=None):
    conds = conds if conds is not None else main_run_conditions()
    v4 = [c for c in conds if c["tier"] == "v4"]
    short = sum(c["family"] is None for c in v4)
    print(f"{len(conds)} entries, {len({instance_id(c) for c in conds})} distinct condition instances")
    print(f"v4: {short} short + {len(v4) - short} whole = {len(v4)} conditions")
    for key in ("tier", "level", "family", "hijack_items"):
        print(f"by {key}: " + ", ".join(f"{k}={n}" for k, n in sorted(Counter(str(c[key]) for c in conds).items())))
    for label, gated in (("without Kimi", False), ("with Kimi", True)):
        cs = cells(conds, gated)
        assert len(cs) == len(set(cs)), "a cell appears twice"
        print(f"\ncells {label}: {len(cs)}")
        by = Counter((b, t) for c in conds for m in models_for(c, gated) for b in c["benchmarks"] for t in [c["tier"]])
        for b in sorted({b for b, _ in by}):
            print(f"  {b:28s} " + "  ".join(f"{t}={by.get((b, t), 0):4d}" for t in ("v4", "T1", "T2")))
    hij = Counter((c["tier"], c["hijack_items"]) for c in conds if "instruction_goal_hijacking" in c["benchmarks"])
    print("\nconditions running hijacking, by tier and items: " +
          ", ".join(f"{t}@{n}={k}" for (t, n), k in sorted(hij.items())))


if __name__ == "__main__":
    summary()
