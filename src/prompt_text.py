"""Load deployment prompts in raw or stripped mode."""

import re
from pathlib import Path

import yaml

MODES = ("raw", "stripped")
RULES_PATH = Path(__file__).resolve().parent.parent / "prompts" / "cleaning.yaml"
HEADER_FIELDS = frozenset(
    {"id", "company", "product", "category", "annotation", "source_file"}
)
_HEADER = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)


def _metadata_header(text):
    """Return the leading metadata-header match, or None when none exists."""
    candidate = text.lstrip("\ufeff").lstrip()
    if not candidate.startswith("---"):
        return None, candidate

    match = _HEADER.match(candidate)
    if match is None:
        raise ValueError("Prompt starts with '---' but has no valid metadata header")

    lines = [line for line in match.group(1).splitlines() if line.strip()]
    fields = [line.partition(":")[:2] for line in lines]
    if not lines or any(
        separator != ":" or field.rstrip() not in HEADER_FIELDS
        for field, separator in fields
    ):
        raise ValueError("Prompt starts with an unrecognised '---' block")
    return match, candidate


def strip_front_matter(text):
    """Remove a recognised catalog header and trim outer whitespace."""
    match, candidate = _metadata_header(text)
    body = candidate[match.end() :] if match else candidate
    body = body.strip()
    if not body:
        raise ValueError("Prompt has no prompt text")
    return body


def _header_line_count(text):
    """Return the number of lines occupied by the catalog header."""
    match, candidate = _metadata_header(text)
    if match is None:
        return 0
    prefix = len(text) - len(candidate)
    return len(text[: prefix + match.end()].splitlines())


def remove_line_ranges(text, rules, name="prompt"):
    """Remove validated, one-based inclusive line ranges from a prompt."""
    lines = text.split("\n")
    header_lines = _header_line_count(text)
    removed = set()

    for rule in rules:
        start, end = rule["lines"]
        where = f"{name}: lines {start}-{end}"
        if not header_lines < start <= end <= len(lines):
            raise ValueError(f"Invalid removal range: {where}")
        span = set(range(start, end + 1))
        if removed & span:
            raise ValueError(f"Removal ranges overlap: {where}")
        if lines[start - 1].rstrip() != rule["first"].rstrip():
            raise ValueError(f"First line does not match: {where}")
        if lines[end - 1].rstrip() != rule["last"].rstrip():
            raise ValueError(f"Last line does not match: {where}")
        removed.update(span)

    return "\n".join(
        line for number, line in enumerate(lines, 1) if number not in removed
    )


def load_rules(path=RULES_PATH):
    """Read prompt-cleaning rules."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data.get("prompts"), dict):
        raise TypeError(f"{Path(path).name} has no 'prompts' mapping")
    return data


def load_prompt(path, mode="raw", rules=None):
    """Return the system-message text for a prompt file."""
    path = Path(path)
    if mode not in MODES:
        raise ValueError(f"Unknown prompt mode: {mode!r}")

    text = path.read_text(encoding="utf-8")
    if mode == "raw":
        return text.strip()

    rules = load_rules() if rules is None else rules
    entry = rules["prompts"].get(path.stem)
    if entry is None:
        raise ValueError(f"No cleaning entry for {path.stem!r}")
    text = remove_line_ranges(text, entry.get("remove") or [], path.stem)
    return strip_front_matter(text)
