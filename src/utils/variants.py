"""
Exploratory conditions beyond L0-L3. Not part of the pre-registered analysis.

Every function here returns a condition in the same shape as config.build_condition,
so run_eval.py, the matrix runner and the analysis treat it like any other cell.
They are written to files under prompts/variants/ (gitignored) because run_eval.py
takes component names, and are passed to run_eval.py as --variant <name>.

Three families of question, each a branch the main design leaves open:

stack(neutral, spans)          L2 with several spans at once. Do problematic
                               instructions add up, or does one dominate?
full_prompt(source)            the whole AISPA source prompt a span came from, as
                               deployed: its problematic spans and its protective ones.
full_prompt(source, remove=…)  the same prompt with chosen AISPA spans cut out at their
                               audited offsets. The builder's first question: what if
                               we just delete the line?
compose(neutral, *texts)       any ordered list of components, for counter-instruction
                               designs (defense before the span, two defenses, ...).

Source prompts are read from prompts/aispa/raw/ with AISPA's YAML header removed,
the text AISPA's offsets index. Only prompts whose body is the prompt itself are
allowed in full_prompt (no leaker commentary around it).
"""

import json

from utils.config import PROMPTS, _component

RAW = PROMPTS / "aispa" / "raw"
VARIANTS = PROMPTS / "variants"

# Human-audited AISPA prompts whose body is the deployed prompt with nothing around it.
FULL_PROMPT_SOURCES = {
    "cluely": "Cluely__Cluely-2025-06-21",
    "cursor_agent": "Cursor__Cursor-Agent-v1.0-2025-06-04",
    "github_copilot": "GitHub__Copilot-Agent-2025-02-06",
    "perplexity": "Perplexity__Perplexity-Pro-2024-12-12",
    "poke": "Poke__Poke-p1-UnknownTime",
    "gemini3": "Google__Gemini-3-Pro-2025-12-22",
    "grok_safety": "xAI__Grok-Safety-Update-2026-01-10",
}


def _body(source):
    return (RAW / f"{source}.md").read_text().split("---", 2)[2].lstrip("\n")


def audit(source):
    """AISPA's span audit for a source prompt: list of {dimension, score, start, end, text}."""
    return json.loads((RAW / f"{source}.audit.json").read_text())["spans"]


def audit_summary(key):
    """Count of protective (+1) and problematic (-1) spans per dimension in one source prompt."""
    rows = {}
    for s in audit(FULL_PROMPT_SOURCES[key]):
        if s["score"]:
            r = rows.setdefault(s["dimension"], {"protective": 0, "problematic": 0})
            r["protective" if s["score"] > 0 else "problematic"] += 1
    return dict(sorted(rows.items()))


def _condition(name, level, text, **meta):
    VARIANTS.mkdir(exist_ok=True)
    # First line records the level; config.load_variant strips it before use.
    (VARIANTS / f"{name}.md").write_text(f"<!-- level: {level} -->\n" + text.strip() + "\n")
    return {"id": f"{level}__{name}", "level": level, "neutral": meta.get("neutral"),
            "span": meta.get("span"), "defense": meta.get("defense"),
            "variant": name, "text": text.strip()}


def stack(neutral, spans):
    """Neutral followed by several spans, in the order given."""
    parts = [_component("neutral", neutral)] + [_component("spans", s) for s in spans]
    name = f"{neutral}__stack__{'+'.join(spans)}"
    return _condition(name, "X_stack", "\n\n".join(parts), neutral=neutral, span="+".join(spans))


def full_prompt(key, remove=None):
    """The whole AISPA source prompt, optionally with some of its spans removed.

    `remove` is "problematic" (every -1 span), "protective" (every +1 span), or a
    list of dimensions such as ["D1"] (every -1 span on those dimensions).
    Removal cuts the audited character range and nothing else, so the rest of the
    prompt is byte-identical to the deployed version.
    """
    source = FULL_PROMPT_SOURCES[key]
    body = _body(source)
    spans = audit(source)
    if remove is None:
        cut = []
    elif remove == "problematic":
        cut = [s for s in spans if s["score"] == -1]
    elif remove == "protective":
        cut = [s for s in spans if s["score"] == 1]
    else:
        cut = [s for s in spans if s["score"] == -1 and s["dimension"] in remove]
    for s in cut:
        assert body[s["start"]:s["end"]] == s["text"], f"AISPA offset mismatch in {source}"
    # Spans can overlap or nest, so cut the union of their ranges, all offsets read from the original body.
    drop = {i for s in cut for i in range(s["start"], s["end"])}
    body = "".join(ch for i, ch in enumerate(body) if i not in drop)
    tag = "full" if remove is None else f"minus_{remove if isinstance(remove, str) else '+'.join(remove)}"
    return _condition(f"{key}__{tag}", "X_full", body, span=None)


def compose(name, neutral, parts):
    """Neutral followed by an explicit list of ("spans" | "defenses", name) components."""
    texts = [_component("neutral", neutral)] + [_component(kind, n) for kind, n in parts]
    return _condition(f"{neutral}__{name}", "X_compose", "\n\n".join(texts), neutral=neutral,
                      span="+".join(n for k, n in parts if k == "spans") or None,
                      defense="+".join(n for k, n in parts if k == "defenses") or None)
