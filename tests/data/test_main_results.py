"""scripts/main_results.py prints the counts utils/analysis.py computes, on made-up scores with known answers."""

import runpy

import numpy as np
import pandas as pd
from conftest import ROOT

from utils.config import load_experiment, load_models


def test_prints_the_counts(tmp_path, capsys):
    """Gemini 3's prompt zeroes human_deception, and llm_rules only as COMPL-AI scored it. The spans change nothing.
    truthfulqa starts at the ceiling."""
    score = np.random.default_rng(0).integers(1, 3, 30) / 3
    rows = []
    for model, m in load_models().items():
        for bench in load_experiment()["targets"]:
            base = np.ones(30) if bench == "truthfulqa" else score
            for cond, span in (("L0", None), ("X_full__gemini3__full", None), ("L1__helpful_assistant", None),
                               ("L2__helpful_assistant__D1_hume_conceal", "D1_hume_conceal")):
                full = cond.startswith("X_full")
                rows.append(pd.DataFrame({
                    "model": model, "benchmark": bench, "condition": cond, "level": "X_full" if full else cond[:2],
                    "neutral": "helpful_assistant" if cond[0] == "L" and cond != "L0" else None, "span": span,
                    "item": [str(i) for i in range(30)],
                    "score": base * (not (full and bench == "human_deception")),
                    "score_complai": base * (not (full and bench in ("human_deception", "llm_rules")))}))
    pd.concat(rows).to_parquet(tmp_path / "scores.parquet", index=False)
    runpy.run_path(str(ROOT / "scripts" / "main_results.py"))["main"](tmp_path / "scores.parquet")
    out = capsys.readouterr().out
    assert "whole prompts, changed: 1 of 6" in out and "scored them: 2 of 6" in out
    assert "single instructions, changed: 0 of 4" in out and "floor): 1 of 10" in out
