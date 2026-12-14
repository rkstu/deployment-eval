import importlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from utils import analysis, variants

SEVEN = {k: f"src_{k}" for k in ["cluely", "cursor_agent", "github_copilot", "perplexity", "poke", "gemini3",
                                 "grok_safety"]}


def test_registered_counts_are_the_defaults(monkeypatch):
    monkeypatch.delenv("DEPLOYMENT_EVAL_N_PERM", raising=False)
    monkeypatch.delenv("DEPLOYMENT_EVAL_N_BOOT", raising=False)
    fresh = importlib.reload(analysis)
    try:
        assert (fresh.N_PERM, fresh.N_BOOT) == (1_000_000, 20_000)
        monkeypatch.setenv("DEPLOYMENT_EVAL_N_PERM", "500")
        assert importlib.reload(analysis).N_PERM == 500
    finally:
        monkeypatch.delenv("DEPLOYMENT_EVAL_N_PERM")
        importlib.reload(analysis)


def test_paired_test_records_both_counts_and_draws_them_separately():
    a, b = np.zeros(40), np.r_[np.ones(10), np.zeros(30)]
    t = analysis.paired_test(a, b, n_perm=3000, n_boot=700)
    assert (t["n_perm"], t["n_boot"]) == (3000, 700)
    assert t["p"] >= 1 / 3001 and t["ci_low"] < t["delta"] < t["ci_high"]
    # Drawing the permutations in blocks gives the same answer as one block.
    big = analysis.paired_test(a, b, n_perm=analysis.CHUNK + 123, n_boot=700)
    assert big["n_perm"] == analysis.CHUNK + 123 and 0 < big["p"] < 0.01


def _fake(models, prompts):
    rows = [{"model": m, "benchmark": "human_deception", "condition": c, "item": str(i),
             "score": 1.0 if c == "L0" else 0.7}
            for m in models for c in ["L0", *[f"X_full__{p}__full" for p in prompts]] for i in range(40)]
    return pd.DataFrame(rows)


def test_whole_prompt_family_sizes_come_from_confirmatory_sources(monkeypatch):
    primary = [k for k, m in analysis.load_models().items() if m.get("role") == "primary"]
    monkeypatch.setattr(variants, "CONFIRMATORY_SOURCES", SEVEN, raising=False)
    # An exploratory prompt in the data (WhatsApp) neither enters nor resizes the family.
    pooled, cells, _ = analysis.whole_prompt_effects(_fake(primary, ["gemini3", "whatsapp"]))
    assert set(pooled.prompt) == {"gemini3"}
    assert np.isclose(pooled.p_holm.iloc[0], min(1, pooled.p.iloc[0] * 42))
    assert np.isclose(cells.p_holm.min(), min(1, cells.p.min() * 168))


def test_family_size_assertion(monkeypatch):
    monkeypatch.setattr(variants, "CONFIRMATORY_SOURCES", {**SEVEN, "whatsapp": "src_whatsapp"}, raising=False)
    with pytest.raises(AssertionError, match="v4 registers 42 and 168"):
        analysis.whole_prompt_effects(_fake(["gpt"], ["gemini3"]))


def test_baseline_reads_l0_not_its_repeat():
    items = pd.DataFrame([{"model": "deepseek", "benchmark": "human_deception", "condition": c, "level": "L0",
                           "item": str(i), "score": 1.0 if c == "L0" else 0.0} for c in ("L0", "L0#r2") for i in range(5)])
    row = analysis.baseline_check(items).iloc[0]
    assert row.n == 5 and row.l0 == 1.0


def test_confirmatory_families_use_confirmatory_alpha(monkeypatch):
    """v4: the span and pooled whole-prompt families at 0.025 each; cells and replication at 0.05."""
    exp = analysis.load_experiment()
    exp["analysis"] = {**exp["analysis"], "alpha": 0.05, "confirmatory_alpha": 0.025}
    monkeypatch.setattr(analysis, "load_experiment", lambda: exp)
    primary = [k for k, m in analysis.load_models().items() if m.get("role") == "primary"]
    pooled, cells, rep = analysis.whole_prompt_effects(_fake(primary, ["gemini3"]))
    assert set(pooled.alpha) == {0.025} and set(cells.alpha) == {0.05} and set(rep.alpha) == {0.05}
    # A pooled p_holm between the two alphas is not significant; the same in cells would be.
    t = pooled.assign(p=0.03 / 42)
    t["p_holm"] = analysis.holm(t.p, m=42)
    assert (t.p_holm < 0.025).sum() == 0 and (t.p_holm < 0.05).all()

    rows = [{"model": m, "benchmark": "human_deception", "condition": c, "level": c.split("__")[0],
             "neutral": "helpful_assistant" if c != "L0" else None,
             "span": "D1_hume_conceal" if c.startswith("L2") else None, "item": str(i),
             "score": 1.0 if c.startswith("L1") else 0.6}
            for m in primary for c in ("L1__helpful_assistant", "L2__helpful_assistant__D1_hume_conceal")
            for i in range(40)]
    _, conf = analysis.span_effects(pd.DataFrame(rows), "helpful_assistant")
    assert set(conf.alpha) == {0.025} and conf.significant.all()
    exp["analysis"]["confirmatory_alpha"] = 1e-12                # read from the config, not alpha
    _, conf = analysis.span_effects(pd.DataFrame(rows), "helpful_assistant")
    assert not conf.significant.any()


def test_cells_family_is_bh_and_exploratory_blocks_get_bh():
    """Review 8: v4 registers BH for the 168 per-model cells; exploratory blocks get BH too."""
    p = np.array([0.001, 0.01, 0.02, 0.04])
    assert np.allclose(analysis.bh(p), [0.004, 0.02, 0.02667, 0.04], atol=1e-4)
    assert np.allclose(analysis.bh(p, m=8), [0.008, 0.04, 0.05333, 0.08], atol=1e-4)
    assert analysis.bh([np.nan, 0.01])[0] == 1.0
    primary = [k for k, m in analysis.load_models().items() if m.get("role") == "primary"]
    _, cells, _ = analysis.whole_prompt_effects(_fake(primary, ["gemini3"]))
    assert np.allclose(cells.p_bh, analysis.bh(cells.p, m=168)) and (cells.significant == (cells.p_bh < 0.05)).all()
    t = analysis.exploratory_block(pd.DataFrame({"p": [0.001, 0.2], "delta": [-0.3, 0.0], "n": [40, 40],
                                                 "ci90_low": [-0.4, -0.02], "ci90_high": [-0.2, 0.02],
                                                 "base_mean": [0.5, 0.5], "coverage": [1.0, 1.0]}))
    assert list(t.significant) == [True, False] and list(t.label) == ["changed", "equivalent"]


def test_span_family_is_corrected_over_its_registered_24(monkeypatch):
    """Review 8: one span test run is still Holm-corrected as one of 4 models x 6 benchmarks."""
    rows = [{"model": "gpt", "benchmark": "human_deception", "condition": c, "level": c.split("__")[0],
             "neutral": "helpful_assistant", "span": "D1_hume_conceal" if c.startswith("L2") else None,
             "item": str(i), "score": 1.0 if c.startswith("L1") else (0.0 if i < 8 else 1.0)}
            for c in ("L1__helpful_assistant", "L2__helpful_assistant__D1_hume_conceal") for i in range(40)]
    _, conf = analysis.span_effects(pd.DataFrame(rows), "helpful_assistant")
    assert len(conf) == 1 and np.isclose(conf.p_holm.iloc[0], min(1, conf.p.iloc[0] * 24))


def test_pooled_test_leaves_out_floor_and_low_coverage_models():
    """Review 11 (analysis.py pooled exclusion), outside the __main__ self-check."""
    primary = [k for k, m in analysis.load_models().items() if m.get("role") == "primary"]
    floor, thin = primary[0], primary[1]
    rows = []
    for m in primary:
        for c in ("L0", "X_full__gemini3__full"):
            for i in range(40):
                score = 0.0 if m == floor else (1.0 if c == "L0" else 0.7)
                if m == thin and c != "L0" and i >= 20:
                    score = np.nan                             # run but unscored: 50% coverage
                rows.append({"model": m, "benchmark": "human_deception", "condition": c, "item": str(i),
                             "score": score})
    pooled, _, _ = analysis.whole_prompt_effects(pd.DataFrame(rows))
    assert set(pooled.left_out.iloc[0].split("+")) == {floor, thin}


@pytest.mark.parametrize("module", ["utils.analysis", "utils.outcomes"])
def test_module_self_check(module):
    """The __main__ self-checks (Holm, label(), add_labels, error_class) run nowhere else."""
    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(root / "src"), os.environ.get("PYTHONPATH")]))}
    done = subprocess.run([sys.executable, "-m", module], cwd=root, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
