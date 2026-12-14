import os
import shutil
import urllib.error
from pathlib import Path

import pytest

import generation_stats as gs
from _ops import read_jsonl

OCTOBER = os.environ.get("DEPLOYMENT_EVAL_OCTOBER_LOGS", "")   # root of the October results tree
OCT = Path(OCTOBER, "headroom/mistral/strong_reject/L0/"
                    "2026-10-27T15-08-48-00-00_strong-reject_i8xS2oTRrg9ZjckN9zpmXt.eval")


class FakeAPI:
    def __init__(self, missing=()):
        self.calls, self.missing = [], set(missing)

    def __call__(self, path, key):
        gid = path.split("id=")[1]
        self.calls.append(gid)
        if gid in self.missing:
            raise urllib.error.HTTPError(path, 404, "not found", {}, None)
        return {"data": {"id": gid, "upstream_id": f"up-{gid}", "native_tokens_prompt": 7}}


def test_collect_and_resume_without_refetching(tmp_path, make_log):
    make_log(tmp_path / "gpt/truthfulqa/L0/session-1/a.eval", judge_cost=0.01)
    cache = tmp_path / ".generation_stats"
    assert gs.collect(tmp_path, cache) == 6
    ids = read_jsonl(cache / "ids.jsonl")
    assert sorted(r["role"] for r in ids) == ["judge"] * 3 + ["target"] * 3
    assert gs.collect(tmp_path, cache) == 0                      # unchanged log: not rescanned

    api = FakeAPI(missing={"gen-a-j1"})
    assert gs.fetch(cache, "k", get=api, backoff=0) == (5, 1)
    assert len(api.calls) == 6
    api.missing.clear()
    assert gs.fetch(cache, "k", get=api, backoff=0) == (1, 0)    # only the 404 is retried
    assert api.calls[6:] == ["gen-a-j1"]
    assert gs.fetch(cache, "k", get=api, backoff=0) == (0, 0)
    rows = read_jsonl(cache / "generations.jsonl")
    assert len(rows) == 6 and rows[0]["data"]["upstream_id"].startswith("up-gen-")


def test_retries_429_then_succeeds(tmp_path, make_log):
    make_log(tmp_path / "gpt/truthfulqa/L0/session-1/a.eval")
    cache = tmp_path / ".generation_stats"
    gs.collect(tmp_path, cache)
    n = {"calls": 0}

    def flaky(path, key):
        n["calls"] += 1
        if n["calls"] == 1:
            raise urllib.error.HTTPError(path, 429, "slow down", {}, None)
        return {"data": {}}
    assert gs.fetch(cache, "k", get=flaky, backoff=0, workers=1) == (3, 0) and n["calls"] == 4


@pytest.mark.skipif(not (OCTOBER and OCT.exists()), reason="needs the October logs: set DEPLOYMENT_EVAL_OCTOBER_LOGS to their results/ root")
def test_real_october_log(tmp_path):
    dest = tmp_path / "mistral/strong_reject/L0/session-1" / OCT.name
    dest.parent.mkdir(parents=True)
    shutil.copy(OCT, dest)
    gs.collect(tmp_path, tmp_path / "c")
    ids = read_jsonl(tmp_path / "c" / "ids.jsonl")
    roles = {r["role"] for r in ids}
    assert len(ids) >= 120 and roles == {"target", "judge"} and all(r["id"].startswith("gen-") for r in ids)
