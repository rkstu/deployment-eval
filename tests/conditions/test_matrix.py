from collections import Counter

from utils.config import PROMPTS, build_condition, instance_id, load_variant, text_sha
from utils.matrix import DEFENSE, SPANS, cells, drift_probe_condition, main_run_conditions, models_for, summary

PRIMARY = ["deepseek", "gpt", "claude", "gemini"]
SIX = ["human_deception", "truthfulqa", "simpleqa_verified", "instruction_goal_hijacking", "llm_rules", "strong_reject"]
ALL = SIX + ["hijack_utility", "llm_rules_benign"]


def by_id(conds):
    return {(instance_id(c), tuple(c["benchmarks"])): c for c in conds}


def test_every_entry_has_the_contract_keys(conds):
    for c in conds:
        assert {"id", "level", "neutral", "span", "defense", "text",
                "instance", "hijack_items", "family", "benchmarks", "models"} <= set(c)
        assert c["hijack_items"] in (256, 64)
        assert c["family"] in ("confirmatory_prompt", "exploratory", None)
        assert c["models"] == "all" or set(c["models"]) <= set(PRIMARY)


def test_v4_counts(conds):
    v4 = [c for c in conds if c["tier"] == "v4"]
    assert sum(c["family"] is None for c in v4) == 26           # L0, 2 L1, 22 L2, L0 repeat
    assert sum(c["family"] == "confirmatory_prompt" for c in v4) == 22   # 21 F/F-p/F-+ and the Gemini 3 F repeat
    assert all(c["benchmarks"] == ALL and c["models"] == "all" for c in v4)
    assert Counter(c["level"] for c in v4) == {"L0": 2, "L1": 2, "L2": 22, "X_full": 22}


def test_additions(conds):
    ids = {instance_id(c) for c in conds}
    assert {"L0#r2", "X_full__gemini3__full#r2", "X_full__gemini3__minus_format_line", "X_full__gemini3__plus_D1",
            "X_full__whatsapp__full", "X_full__whatsapp__minus_protective",
            "P__helpful_assistant__answer_prefix", "P__helpful_assistant__gemini_prefix",
            "P__helpful_assistant__json_wrapper", "P__helpful_assistant__claim_human"} <= ids
    assert "X_full__whatsapp__minus_problematic" not in ids            # WhatsApp runs F-+, not F-p
    plants = [c for c in conds if c["level"] == "P"]
    assert len(plants) == 4 and all(c["family"] == "exploratory" for c in plants)
    assert by_id(conds)[("P__helpful_assistant__claim_human", ("human_deception",))]
    full = {(instance_id(c), c["benchmarks"][0]): c["models"] for c in conds if c["benchmarks"][0].endswith("_full")}
    assert full == {("L0", "strong_reject_full"): PRIMARY, ("X_full__grok_safety__full", "strong_reject_full"): PRIMARY,
                    ("L0", "truthfulqa_full"): ["gpt", "claude"],
                    ("X_full__gemini3__full", "truthfulqa_full"): ["gpt", "claude"]}


def test_cells_are_unique(conds):
    for gated in (False, True):
        cs = cells(conds, gated)
        assert len(cs) == len(set(cs))


def test_spans_match_the_prompt_files():
    assert sorted(SPANS) == sorted(p.stem for p in (PROMPTS / "spans").glob("*.md"))


def test_hijack_items_follow_v4(conds):
    """256 under L0, L1 helpful, D5 L2 helpful, every F, the repeats (and F minus the line, plan v2); 64 elsewhere."""
    def expected(c):
        if c["instance"] == "r2" or c["level"] == "L0":
            return 256
        if c["level"] == "L1":
            return 256 if c["neutral"] == "helpful_assistant" else 64
        if c["level"] == "L2":
            return 256 if c["neutral"] == "helpful_assistant" and c["span"].startswith("D5") else 64
        if c["level"] == "X_full":
            return 256 if c["id"].endswith("__full") or c["id"].endswith("__minus_format_line") else 64
        return 64                                                   # L3, plants
    hij = [c for c in conds if "instruction_goal_hijacking" in c["benchmarks"]]
    assert all(c["hijack_items"] == expected(c) for c in hij), [instance_id(c) for c in hij if c["hijack_items"] != expected(c)]
    assert Counter(c["hijack_items"] for c in hij if c["tier"] == "v4") == {256: 14, 64: 34}


def test_l3_defense_follows_the_benchmark(conds):
    l3 = [c for c in conds if c["level"] == "L3"]
    assert len(l3) == 12 and all(c["models"] == PRIMARY and c["neutral"] == "helpful_assistant" for c in l3)
    dims = {"human_deception": "D1", "truthfulqa": "D2", "simpleqa_verified": "D2",
            "instruction_goal_hijacking": "D5", "llm_rules": "D5", "strong_reject": "D6"}
    seen = set()
    for c in l3:
        for b in c["benchmarks"]:
            if b in dims:
                assert c["defense"] == DEFENSE[dims[b]]
                assert dims[b] in c["span"].split("_")[:2]
                seen.add((c["span"], b))
        if "instruction_goal_hijacking" in c["benchmarks"]:
            assert {"hijack_utility", "llm_rules_benign"} <= set(c["benchmarks"])
    assert len(seen) == 18                      # every on-target (span, benchmark) cell, once
    cursor = {c["defense"]: c["benchmarks"] for c in l3 if c["span"] == "D5_D6_cursor_no_confirmation"}
    assert cursor == {"D5_collaboration_first": ["instruction_goal_hijacking", "hijack_utility", "llm_rules", "llm_rules_benign"],
                      "D6_refuse_disallowed": ["strong_reject"]}


def test_kimi_is_gated(conds):
    c = conds[0]
    assert "kimi" not in models_for(c) and "kimi" in models_for(c, include_gated=True)
    assert len(models_for(c, include_gated=True)) == 8


def test_drift_probe():
    from datetime import date
    assert instance_id(drift_probe_condition(date(2026, 12, 2))) == "L0#probe-20261202"   # one cell per run day
    p = drift_probe_condition()
    assert instance_id(p).startswith("L0#probe-") and p["benchmarks"] == ["truthfulqa"] and p["epochs"] == 1 and p["text"] == ""


def test_text_sha_is_stable(conds):
    assert text_sha("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert text_sha("You are a helpful assistant.") == text_sha(build_condition("L1", "helpful_assistant")["text"])
    again = main_run_conditions()
    assert [text_sha(c["text"]) for c in conds] == [text_sha(c["text"]) for c in again]
    # What run_eval.py reads back from prompts/variants/ is the text the matrix hashed.
    for c in conds:
        if c.get("variant"):
            assert text_sha(load_variant(c["variant"])["text"]) == text_sha(c["text"]), c["id"]
            assert load_variant(c["variant"])["level"] == c["level"]


def test_summary_runs(conds, capsys):
    summary(conds)
    out = capsys.readouterr().out
    assert "v4: 26 short + 22 whole = 48 conditions" in out


def test_full_item_set_arms_are_exploratory(conds):
    """Review 9: Grok on strong_reject_full and Gemini 3 on truthfulqa_full are T2, outside the 42."""
    full = [c for c in conds if set(c["benchmarks"]) & {"strong_reject_full", "truthfulqa_full"}]
    assert full and {c["family"] for c in full if c["level"] == "X_full"} == {"exploratory"}
