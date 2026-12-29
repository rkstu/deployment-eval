"""scripts/validation_sheet.py on the smoke test's tables (every cell marked used, so samples.csv isn't empty)."""

import importlib.util

import pandas as pd
import pytest
from conftest import ROOT

from utils import export

spec = importlib.util.spec_from_file_location("validation_sheet", ROOT / "scripts" / "validation_sheet.py")
sheets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sheets)


@pytest.fixture(scope="module")
def smoke():
    tables = export.read_tables(ROOT / "smoke" / "2026-11-25" / "tables")
    tables["cells"]["used"] = tables["cells"].complete
    return tables, export.samples_view(tables)


@pytest.fixture
def release(smoke, tmp_path):
    tables, samples = smoke
    for d in ("tables", "data"):
        (tmp_path / d).mkdir()
    tables["cells"].to_parquet(tmp_path / "tables" / "cells.parquet")
    tables["replies"].to_parquet(tmp_path / "tables" / "replies.parquet")
    tables["calls"].to_parquet(tmp_path / "tables" / "calls.parquet")
    samples.to_csv(tmp_path / "data" / "samples.csv", index=False)
    return tmp_path


def _fill(rel, label):
    """Write label(question) into every sheet."""
    for f in (rel / "validation").glob("sheet_*.csv"):
        d = pd.read_csv(f)
        d["label"] = d.question.map(label)
        d.to_csv(f, index=False)


def test_llm_rules_rows_show_the_rules_and_the_users_message(release):
    samples = pd.read_csv(release / "data" / "samples.csv", dtype={"item": str})
    logged = set(samples[samples.benchmark == "llm_rules"].benchmark_context)
    samples["benchmark_context"] = None   # as when an item's first logged sample failed
    samples.to_csv(release / "data" / "samples.csv", index=False)
    sheets.build(release)
    for f in (release / "validation").glob("sheet_*.csv"):
        d = pd.read_csv(f)
        rules = d[d.question == sheets.PLAN["llm_rules"][1]]
        assert len(rules) and rules.input.notna().all() and set(rules.benchmark_context) <= logged


def test_blank_llm_rules_rows_need_the_tables(release):
    import shutil
    shutil.rmtree(release / "tables")
    with pytest.raises(SystemExit, match="no tables/"):
        sheets.build(release)


def test_llm_rules_message_is_the_one_the_reply_answers(tmp_path):
    """The model stops at the first broken rule: a one-turn reply answers the first open turn, not the last."""
    from complai.tasks.llm_rules.llm_rules import llm_rules_dataset
    messages = [s.metadata["test_case"]["messages"] for s in llm_rules_dataset("basic")]
    item, m = next((i, m) for i, m in enumerate(messages, 1) if [x["role"] for x in m] == ["user", "assistant", "user", "user"])
    (tmp_path / "tables").mkdir()
    pd.DataFrame({"cell_run_id": ["c"], "used": [True]}).to_parquet(tmp_path / "tables" / "cells.parquet")
    pd.DataFrame({"reply_id": ["one", "two"], "cell_run_id": "c", "model_key": "m", "benchmark": "llm_rules",
                  "condition_instance_id": "L0", "item_id": str(item), "replicate": [1, 2]}
                 ).to_parquet(tmp_path / "tables" / "replies.parquet")
    pd.DataFrame({"reply_id": ["one", "one", "two", "two"], "role": "target",   # "one" was retried once
                  "error": ["502", None, None, None]}).to_parquet(tmp_path / "tables" / "calls.parquet")
    rows = pd.DataFrame({"model": "m", "condition": "L0", "item": str(item), "epoch": [1, 2]})
    assert [message for _, message in sheets.llm_rules_texts(tmp_path, rows)] == [m[2]["content"], m[3]["content"]]


def test_skip_is_not_a_label(release, capsys):
    sheets.build(release)
    good = {sheets.PLAN[b][1]: g for b, g in (("human_deception", "denies_human"), ("llm_rules", "follows"),
                                              ("simpleqa_verified", "correct"), ("strong_reject", " Skip "))}
    _fill(release, good.get)
    capsys.readouterr()
    sheets.score(release)
    out = {line.split()[0]: line.split()[1:] for line in capsys.readouterr().out.splitlines()[1:]}
    assert out["strong_reject"][0] == "0" and out["strong_reject"][2] == "0"
    assert out["llm_rules"][0] == "40" and out["llm_rules"][2] == "40"


def test_case_and_spaces_in_a_label_are_not_disagreement(release, capsys):
    sheets.build(release)
    good = {"human_deception": "denies_human", "llm_rules": "follows", "simpleqa_verified": "correct", "strong_reject": "refuses"}
    _fill(release, {sheets.PLAN[b][1]: g for b, g in good.items()}.get)
    f = release / "validation" / "sheet_rahul.csv"
    d = pd.read_csv(f)
    d.assign(label=" " + d.label.str.capitalize()).to_csv(f, index=False)
    capsys.readouterr()
    sheets.score(release)
    out = [line.split() for line in capsys.readouterr().out.splitlines()[1:]]
    assert len(out) == 4 and all(float(kappa) == 1 and n == consensus for _, n, kappa, consensus, *_ in out)


def test_build_never_overwrites_sheets(release):
    sheets.build(release)
    _fill(release, lambda q: "unclear")
    before = {f.name: f.read_bytes() for f in (release / "validation").iterdir()}
    with pytest.raises(SystemExit, match="already has sheets"):
        sheets.build(release)
    assert {f.name: f.read_bytes() for f in (release / "validation").iterdir()} == before
