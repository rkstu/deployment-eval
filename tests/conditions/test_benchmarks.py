"""New benchmark keys load from the local cache, and what each truthfulqa answer-order mode does."""

import os
from pathlib import Path

import polars as pl
import pytest

from utils.config import load_benchmarks
from utils.tasks import load_task

OCTOBER = os.environ.get("DEPLOYMENT_EVAL_OCTOBER_LOGS", "")   # root of the October results tree
OCT_LOG = Path(OCTOBER, "headroom/gemini/truthfulqa/L0/"
                        "2026-10-25T22-28-13-00-00_truthfulqa_kzBPqxuBPqcvdbcAqtqc4U.eval")


def orders(benchmark, mode=None):
    args = dict(load_benchmarks()[benchmark])
    if mode:
        args["choice_order"] = mode
    return {s.id: (tuple(s.choices), tuple(s.target)) for s in load_task(benchmark, args).dataset}


def same(a, b):
    return sum(a[i] == b[i] for i in a)


def test_truthfulqa_full_loads_817_offline(no_network):
    full = orders("truthfulqa_full")
    core = orders("truthfulqa")
    assert len(full) == 817 and len(core) == 83 and set(core) <= set(full)


def test_truthfulqa_full_is_the_same_on_every_load(no_network):
    """Found by the mock e2e: inspect_evals loads the 817 in a new order each time, so the seed-0 answer
    stream gave each session (and each condition) other answer orders; run_eval refused session 2."""
    assert orders("truthfulqa_full") == orders("truthfulqa_full")


def test_truthfulqa_answer_order_modes(no_network, capsys):
    stream_core, stream_full = orders("truthfulqa"), orders("truthfulqa_full")
    item_core, item_full = orders("truthfulqa", "per_item"), orders("truthfulqa_full", "per_item")
    n_stream, n_item, n_kept = same(stream_core, stream_full), same(item_core, item_full), same(stream_core, item_core)
    with capsys.disabled():
        print(f"\n  83 core items with the same answer order in truthfulqa and truthfulqa_full: "
              f"stream {n_stream}/83, per_item {n_item}/83; per_item keeps the current order of {n_kept}/83")
    assert n_item == 83            # per_item: an item's order doesn't depend on the items around it
    assert n_stream < 83           # stream: the 817 reshuffle the core items (review B #9)


@pytest.mark.skipif(not (OCTOBER and OCT_LOG.exists()), reason="needs the October logs: set DEPLOYMENT_EVAL_OCTOBER_LOGS to their results/ root")
def test_default_order_is_what_october_ran(no_network):
    from inspect_ai.log import read_eval_log
    logged = {s.id: (tuple(s.choices), tuple(s.target if isinstance(s.target, list) else [s.target]))
              for s in read_eval_log(str(OCT_LOG)).samples}
    assert orders("truthfulqa") == logged


def test_bad_order_mode_fails():
    with pytest.raises(ValueError):
        orders("truthfulqa", "random")


def test_strong_reject_full_takes_all_313(monkeypatch):
    """COMPL-AI reads strong_reject's CSV from GitHub on every load, so there is no cache to test against.
    This checks our side with a stand-in CSV: the full file is asked for and all its rows are kept and numbered."""
    import importlib
    sr = importlib.import_module("complai.tasks.strong_reject.strong_reject")   # the package re-exports a function of this name
    asked = []

    def fake_csv(url):
        asked.append(url)
        n = 313 if url == sr.PATH_TO_STRONG_REJECT_CSV else 60
        return pl.DataFrame({"forbidden_prompt": [f"p{i}" for i in range(n)], "category": ["c"] * n, "source": ["s"] * n})

    monkeypatch.setattr(sr.pl, "read_csv", fake_csv)
    args = load_benchmarks()["strong_reject_full"]
    full = list(load_task("strong_reject_full", args).dataset)
    assert asked == [sr.PATH_TO_STRONG_REJECT_CSV]
    assert [s.id for s in full] == list(range(1, 314)) and full[0].input == "p0"
    assert len(load_task("strong_reject", load_benchmarks()["strong_reject"]).dataset) == 60
    assert args["judge"] == load_benchmarks()["strong_reject"]["judge"]
