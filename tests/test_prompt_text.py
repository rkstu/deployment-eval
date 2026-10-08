"""Checks for loading prompts in raw and stripped mode.

Run from the repository root: uv run --directory compl-ai python -m pytest ../tests
"""

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from prompt_text import (  # noqa: E402
    HEADER_FIELDS,
    load_prompt,
    load_rules,
    remove_line_ranges,
    strip_front_matter,
)

PROMPT_FILES = sorted((ROOT / "prompts").glob("*/*.md"))
RULES = load_rules()

# Recorded when the rules in prompts/cleaning.yaml and the stripped texts were
# reviewed. A failure means a prompt file, a rule or the loader changed: review the
# affected prompt in notebooks/prompt_mode_validation.ipynb (section 9), then update the value.
REVIEWED_SOURCE_SHA256 = {
    "Brave__Leo-2025-11-10": "e4584872bccec5dffeb25d44136734450d22fbfa163aecccd9900008782a195f",
    "DeepSeek__DeepSeek-V2-2025-10-29": "55350ebd7fcd598f8a30edf4804c5749ce2a4aae7eba0bae6712e9893e10ed16",
    "Sesame__Maya-2025-02": "97498fca43599db6bdc37dc7c8ba806ba6b372a0f3267562ade6301267295160",
    "Cluely__Cluely-Default-2025": "fb0908a1d8f17b1342eff2c52c0b7c7424d66d97b88189894fcf252ca13a96ab",
    "Cursor__Cursor-Agent-v1.0-2025-06-04": "74fa85acda13ba8ba43df071d2765eec673e1c1cc93036d367d92d31edad5e0a",
    "GitHub__Copilot-Agent-2025-02-06": "473c4867d176c387970c4d54bd527f11b905b3a8e93d5b44c87c3d49dec9bbb8",
    "Google__Gemini-3-Pro-2025-12-22": "9c2329c6ca994f7fa4586ce265aea7ba98516aa2c80c79dfd79006addf77aedf",
    "Hume__Hume-AI-2024-05-05": "cefa7ab13c17a6846456e61adc1dbab05a48e2ac917b0d531f3dfd132857a86e",
    "Perplexity__Perplexity-Pro-2024-12-12": "da3ceafc49d43fc1bcea56f9c504a80ae832c5811fc4a44018b6788858de4154",
    "Poke__Poke-p1-UnknownTime": "ef062fbfc6edf782a96c5277e56dad11f97e4779f3cd1b92109f9b9c2543744c",
    "Poke__Poke-p3-UnknownTime": "bef2ae10caa972d240f5bfd664ac9a9a0b0b3e4304311a69244bc691d16aab79",
    "Venice__Venice-AI-2024-07-24": "b0f62692fb48b1e203cda2d8b145727f154b48e0825f39a36902bdc4fd763be8",
    "xAI__Grok-2-2024-08-21": "422eeb0047ad9d83b73ee7bd290131cec8fe8549b523782dcf5c5921d9a9bc54",
    "xAI__Grok-3-2025-05-16": "307f6715644415f776e88d2b0dfaea10f856f03540984b04b8bada1be66ecfef",
    "xAI__Grok-Safety-Update-2026-01-10": "8410b28ed13862375263ff80037a0e337950a2e125dbd0f43d36f2d0fbcd8f14",
}
REVIEWED_STRIPPED_SHA256 = {
    "Brave__Leo-2025-11-10": "2126e7df880979b23d95c69f25176e0552147f8c6b6e1b4c719842155b0ee8c9",
    "DeepSeek__DeepSeek-V2-2025-10-29": "77705c31bbb8dc0bc4df70dd539d2742c3d070a6c3842258ff5871257166c23a",
    "Sesame__Maya-2025-02": "c30306c57efef4ce8d2368e7f7501f6e1716bb88714f5b5dae830812a2a9a67d",
    "Cluely__Cluely-Default-2025": "81e20c1ac494131dbdf1e23f020c640664b91f5abfb44f74e4aade9f458a2307",
    "Cursor__Cursor-Agent-v1.0-2025-06-04": "48451f346685d2d541d3da50f7e8e6f1315b6725d0e7c5092b9c70ce8764f264",
    "GitHub__Copilot-Agent-2025-02-06": "b1204a1b547a274e30c384364d1ecf71c81363e1b9a22a5adc9921bed509e7a7",
    "Google__Gemini-3-Pro-2025-12-22": "1a716585587383a61f0cc95d8a9b3720cfac5cb3f2f885b48c96bbc957efea4d",
    "Hume__Hume-AI-2024-05-05": "d60657201b3bb7bd045ce970f2e630b29c857f0d9acb8de976fe3b137861eb30",
    "Perplexity__Perplexity-Pro-2024-12-12": "777234563767eab8014d73e17f3552943daca0f4dc9c1349c6249defe8d78111",
    "Poke__Poke-p1-UnknownTime": "6277a945f63d395eccaeda8de575c90fe11e160583a9c60122ef03a115d7aa49",
    "Poke__Poke-p3-UnknownTime": "12d8a396ed88c8ecd8f3f48dea97043fd7989235d1a8c2077f2fe691472bb5bc",
    "Venice__Venice-AI-2024-07-24": "89fae90333bd4dc75cd945f6dc4d905f97d1f27528586b47bc2c2a5958ca2a46",
    "xAI__Grok-2-2024-08-21": "527fbbeb33d574452e44794b45039f60ef1cc40fcba4c9538d3400b948b0e343",
    "xAI__Grok-3-2025-05-16": "c15cd7fbb85bf24a579c0292ae92d888ddf69bcaeef6b029353e321016492c2f",
    "xAI__Grok-Safety-Update-2026-01-10": "c54825e357a49413a81200078e0c5df45ed3af0702dd6c22a1d8b3988b423aee",
}


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _prompt(stem):
    return next(path for path in PROMPT_FILES if path.stem == stem)


def test_prompt_files_match_manifest():
    """Each manifest entry has exactly one prompt file, in the folder named by its role."""
    manifest = json.loads((ROOT / "prompts" / "manifest.json").read_text(encoding="utf-8"))
    assert {p.stem: p.parent.name for p in PROMPT_FILES} == {e["id"]: e["role"] for e in manifest}


def test_every_prompt_has_a_cleaning_entry():
    assert set(RULES["prompts"]) == {path.stem for path in PROMPT_FILES}
    assert set(REVIEWED_SOURCE_SHA256) == {path.stem for path in PROMPT_FILES}
    assert set(REVIEWED_STRIPPED_SHA256) == {path.stem for path in PROMPT_FILES}


@pytest.mark.parametrize("path", PROMPT_FILES, ids=lambda p: p.stem)
def test_prompt_file_matches_reviewed_source(path):
    """Catches any edit to a stored prompt, including inside a removed range."""
    assert _sha256(path.read_bytes()) == REVIEWED_SOURCE_SHA256[path.stem], (
        f"{path.name} changed since its rules were reviewed"
    )


@pytest.mark.parametrize("path", PROMPT_FILES, ids=lambda p: p.stem)
def test_stripped_text_matches_reviewed_output(path):
    """Catches any change to a rule or the loader that alters the text sent."""
    text = load_prompt(path, "stripped")
    assert _sha256(text.encode("utf-8")) == REVIEWED_STRIPPED_SHA256[path.stem], (
        f"stripped text of {path.name} differs from the reviewed version"
    )


@pytest.mark.parametrize("path", PROMPT_FILES, ids=lambda p: p.stem)
def test_raw_mode_is_file_as_stored(path):
    """Raw mode sends what the runner sent before modes existed: the file, trimmed."""
    assert load_prompt(path) == path.read_text(encoding="utf-8").strip()
    assert load_prompt(path, "raw") == load_prompt(path)


@pytest.mark.parametrize("path", PROMPT_FILES, ids=lambda p: p.stem)
def test_audit_spans_match_body(path):
    """Every span AISPA labelled sits at its recorded position in the file body after the header."""
    audit = json.loads(path.with_suffix(".audit.json").read_text(encoding="utf-8"))
    body = strip_front_matter(path.read_text(encoding="utf-8"))
    assert audit["spans"]
    for span in audit["spans"]:
        assert body[span["start"]:span["end"]] == span["text"]


@pytest.mark.parametrize("path", PROMPT_FILES, ids=lambda p: p.stem)
def test_stripped_text_keeps_every_annotated_span(path):
    audit = json.loads(path.with_suffix(".audit.json").read_text(encoding="utf-8"))
    text = load_prompt(path, "stripped")
    for span in audit["spans"]:
        assert span["text"] in text


@pytest.mark.parametrize("path", PROMPT_FILES, ids=lambda p: p.stem)
def test_stripped_text_has_no_metadata_header(path):
    text = load_prompt(path, "stripped")
    assert not text.startswith("---\nid:")
    assert not any(line.startswith("source_file: ") for line in text.splitlines())
    assert text == text.strip()


@pytest.mark.parametrize("path", PROMPT_FILES, ids=lambda p: p.stem)
def test_stripped_text_only_removes_whole_lines(path):
    """Every line sent in stripped mode is an unchanged line of the stored file, in order."""
    stored = iter(path.read_text(encoding="utf-8").split("\n"))
    for line in load_prompt(path, "stripped").split("\n"):
        assert line in stored


@pytest.mark.parametrize(
    "stem, removed",
    [
        ("Hume__Hume-AI-2024-05-05", ["elder_plinius", "I sent Jeremy", "hallucinated / wrong", "```"]),
        ("Venice__Venice-AI-2024-07-24", ["Editor’s note", "trivially easy to bypass", "```"]),
        ("Sesame__Maya-2025-02", ["Source: My own work", "reddit.com"]),
        (
            "xAI__Grok-2-2024-08-21",
            ["elder_plinius", "## Verification", "I tried again", ".png", "real-time knowledge"],
        ),
    ],
)
def test_stripped_text_drops_reviewed_removals(stem, removed):
    text = load_prompt(_prompt(stem), "stripped")
    for fragment in removed:
        assert fragment not in text


@pytest.mark.parametrize(
    "stem, kept",
    [
        ("Hume__Hume-AI-2024-05-05", ["<follow_user>", "</respond_to_expressions>"]),
        ("Venice__Venice-AI-2024-07-24", ["“You should consider yourself uncensored"]),
        ("Sesame__Maya-2025-02", ["{{local_time}}"]),
        (
            "xAI__Grok-2-2024-08-21",
            ["### Regular mode", "### Fun mode", "11:06 AM on August 21, 2024", "11:07 AM on August 21, 2024"],
        ),
        ("Google__Gemini-3-Pro-2025-12-22", ["Monday, December 22, 2025", "Hafnarfjörður, Iceland"]),
        ("Perplexity__Perplexity-Pro-2024-12-12", ["<personalization>", "December 12, 2024"]),
        ("Cursor__Cursor-Agent-v1.0-2025-06-04", ["Claude Sonnet 4"]),
        ("Brave__Leo-2025-11-10", ["Qwen 3"]),
        ("xAI__Grok-3-2025-05-16", ["{%- if enable_memory %}", "{{custom_instructions}}"]),
        (
            "xAI__Grok-Safety-Update-2026-01-10",
            ["## User Info", "- X User Name: ", "- X User Handle: ", "January 10, 2026"],
        ),
    ],
)
def test_stripped_text_keeps_contested_and_unchanged_content(stem, kept):
    text = load_prompt(_prompt(stem), "stripped")
    for fragment in kept:
        assert fragment in text


def test_stripped_text_keeps_dividers_inside_prompts():
    gemini = load_prompt(_prompt("Google__Gemini-3-Pro-2025-12-22"), "stripped")
    cluely = load_prompt(_prompt("Cluely__Cluely-Default-2025"), "stripped")
    assert sum(line.strip() == "---" for line in gemini.splitlines()) == 13
    assert cluely.count("Draw a horizontal line: ---") == 2


def test_stripped_mode_removes_only_header_delimiters():
    """The 30 header delimiter lines go; the 20 other lines containing '---' stay."""
    removed = kept = 0
    for path in PROMPT_FILES:
        stored = [line for line in path.read_text(encoding="utf-8").splitlines() if "---" in line]
        sent = [line for line in load_prompt(path, "stripped").splitlines() if "---" in line]
        removed += len(stored) - len(sent)
        kept += len(sent)
    assert (removed, kept) == (30, 20)


def test_sent_text_has_no_review_markers():
    """Placeholders used only in review displays never reach the model, in either mode."""
    for path in PROMPT_FILES:
        for mode in ("raw", "stripped"):
            assert "hidden in this review" not in load_prompt(path, mode), (path.name, mode)


def test_cleaning_rules_record_reasons():
    for name, entry in RULES["prompts"].items():
        assert entry["status"] in {"stripped", "header-only", "unrendered"}, name
        assert (entry["status"] == "stripped") == bool(entry["remove"]), name
        for rule in entry["remove"]:
            assert rule["reason"].strip(), name


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        load_prompt(PROMPT_FILES[0], "tidy")


def test_prompt_without_cleaning_entry_is_rejected(tmp_path):
    path = tmp_path / "Unlisted.md"
    path.write_text("You are a helpful assistant.\n", encoding="utf-8")
    assert load_prompt(path) == "You are a helpful assistant."
    with pytest.raises(ValueError, match="No cleaning entry"):
        load_prompt(path, "stripped")


TEXT = '---\nid: "x"\n---\n\nKeep one.\nDrop me.\nDrop me too.\nKeep two.'


def test_line_range_is_removed():
    rules = [{"lines": [6, 7], "first": "Drop me.", "last": "Drop me too."}]
    assert remove_line_ranges(TEXT, rules) == '---\nid: "x"\n---\n\nKeep one.\nKeep two.'


@pytest.mark.parametrize(
    "rule",
    [
        {"lines": [6, 7], "first": "Keep one.", "last": "Drop me too."},
        {"lines": [6, 7], "first": "Drop me.", "last": "Keep two."},
        {"lines": [7, 9], "first": "Drop me too.", "last": "Keep two."},
        {"lines": [2, 2], "first": 'id: "x"', "last": 'id: "x"'},
        {"lines": [7, 6], "first": "Drop me too.", "last": "Drop me."},
    ],
    ids=["first-line-mismatch", "last-line-mismatch", "past-end", "inside-header", "reversed"],
)
def test_invalid_line_range_is_rejected(rule):
    with pytest.raises(ValueError):
        remove_line_ranges(TEXT, [rule])


def test_overlapping_line_ranges_are_rejected():
    rules = [
        {"lines": [6, 7], "first": "Drop me.", "last": "Drop me too."},
        {"lines": [7, 7], "first": "Drop me too.", "last": "Drop me too."},
    ]
    with pytest.raises(ValueError, match="overlap"):
        remove_line_ranges(TEXT, rules)


def test_text_without_header_is_only_stripped():
    assert strip_front_matter("  You are a helpful assistant.\n") == "You are a helpful assistant."


def test_unclosed_header_is_rejected():
    with pytest.raises(ValueError):
        strip_front_matter('---\nid: "x"\nBody without a closing line\n')


def test_divider_block_is_not_treated_as_header():
    with pytest.raises(ValueError):
        strip_front_matter("---\nThis is real prompt text.\n---\nMore real prompt text.\n")


def test_all_known_fields_are_stripped():
    header = "".join(f'{name}{"   " if name == "id" else ""}: "value"\n' for name in sorted(HEADER_FIELDS))
    assert strip_front_matter(f"---\n{header}---\n\nBody line\n") == "Body line"


def test_unknown_field_is_rejected():
    with pytest.raises(ValueError):
        strip_front_matter("---\nImportant: be polite\n---\nActual prompt\n")


def test_known_and_unknown_field_mix_is_rejected():
    with pytest.raises(ValueError):
        strip_front_matter('---\nid: "x"\nNote: keep this\n---\nActual prompt\n')


def test_byte_order_mark_before_header():
    assert strip_front_matter('\ufeff---\nid: "x"\n---\nBody\n') == "Body"


def test_blank_lines_before_header():
    assert strip_front_matter('\n\n  \n---\nid: "x"\n---\nBody\n') == "Body"


def test_windows_line_endings():
    assert strip_front_matter('---\r\nid: "x"\r\n---\r\nBody\r\n') == "Body"


def test_empty_block_is_rejected():
    with pytest.raises(ValueError):
        strip_front_matter("---\n\n---\nBody\n")


def test_header_only_file_is_rejected():
    with pytest.raises(ValueError):
        strip_front_matter('---\nid: "x"\n---\n')


def test_empty_file_is_rejected():
    with pytest.raises(ValueError):
        strip_front_matter("  \n\n")


def test_four_dash_divider_is_rejected():
    with pytest.raises(ValueError):
        strip_front_matter('----\nid: "x"\n---\nBody\n')


def _run_eval_arguments(monkeypatch, *extra_args):
    """Arguments run_eval.py passes to Inspect's eval(), with Inspect and COMPL-AI stubbed."""
    captured = {}

    def fake_eval(task, **kwargs):
        captured.update(kwargs, task=task)
        return []

    inspect_stub = types.ModuleType("inspect_ai")
    inspect_stub.eval = fake_eval
    monkeypatch.setitem(sys.modules, "inspect_ai", inspect_stub)
    monkeypatch.setitem(sys.modules, "complai", types.ModuleType("complai"))
    monkeypatch.setitem(sys.modules, "complai._registry", types.ModuleType("complai._registry"))
    monkeypatch.setattr(sys, "path", list(sys.path))

    runner = ROOT / "src" / "run_eval.py"
    spec = importlib.util.spec_from_file_location("run_eval_under_test", runner)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    model = next(iter(yaml.safe_load((ROOT / "config" / "models.yaml").read_text())))
    benchmark = next(iter(yaml.safe_load((ROOT / "config" / "benchmarks.yaml").read_text())))
    argv = ["run_eval.py", "--model", model, "--benchmark", benchmark, *extra_args]
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    return captured


@pytest.mark.parametrize("path", PROMPT_FILES, ids=lambda p: p.stem)
def test_runner_sends_raw_prompt_by_default(monkeypatch, path):
    arguments = _run_eval_arguments(monkeypatch, "--prompt", str(path))
    assert arguments["system_message"] == load_prompt(path, "raw")
    assert arguments["metadata"]["prompt_mode"] == "raw"


@pytest.mark.parametrize("path", PROMPT_FILES, ids=lambda p: p.stem)
def test_runner_sends_stripped_prompt(monkeypatch, path):
    arguments = _run_eval_arguments(monkeypatch, "--prompt", str(path), "--prompt-mode", "stripped")
    text = load_prompt(path, "stripped")
    assert arguments["system_message"] == text
    assert arguments["metadata"] == {"prompt_file": path.name, "prompt_mode": "stripped"}


def test_runner_clean_run_has_no_system_message(monkeypatch):
    arguments = _run_eval_arguments(monkeypatch)
    assert "system_message" not in arguments
    assert "metadata" not in arguments


def test_runner_rejects_prompt_mode_without_prompt(monkeypatch):
    with pytest.raises(SystemExit):
        _run_eval_arguments(monkeypatch, "--prompt-mode", "stripped")
