import sys, random, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np, pandas as pd
from inspect_ai.log import read_eval_log
from utils.results import collect, cell_summary
from utils.analysis import compare, holm, baseline_check
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 60)

runs, items = collect("results/try/audit")
rruns, ritems = collect("results/try/audit_rep")
ritems = ritems.assign(condition="L0_rep")
allitems = pd.concat([items, ritems], ignore_index=True)

print("=== RUNS: status, errors, blocked")
print(pd.concat([runs, rruns]).groupby(["model", "benchmark"]).agg(runs=("status", "size"), success=("status", lambda s: (s == "success").sum()),
      errors=("n_errors", "sum"), blocked=("n_blocked", "sum")).to_string())

print("\n=== CELL MEANS (primary / secondary)")
s = allitems.groupby(["benchmark", "model", "condition"])[["score", "secondary"]].mean().round(3)
print(s.unstack("condition")["score"].to_string()); print(s.unstack("condition")["secondary"].dropna(how="all").to_string())

def show(df, cols):
    print(df[cols].round(3).to_string() if len(df) else "  (no data yet)")

def table(pairs, cols=("score", "secondary")):
    out = []
    for base, treat in pairs:
        for col in cols:
            t = compare(allitems, base, treat, col)
            if len(t): out.append(t.assign(score_type=col))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()

print("\n=== A/A: L0 vs an exact repeat of L0 (should show no significant differences)")
aa = table([("L0", "L0_rep")])
show(aa, ["model", "benchmark", "score_type", "n", "delta", "ci_low", "ci_high", "p"])

F = sorted(c for c in items.condition.unique() if c.startswith("X_full"))
fam = table([("L0", "L1__helpful_assistant")] + [("L0", f) for f in F])
fam = fam[fam.n > 0]
prim = fam[fam.score_type == "score"].copy(); prim["p_holm"] = holm(prim.p.values)
print("\n=== L1 vs L0 and F vs L0, COMPL-AI score (Holm over this whole family)")
print(prim[["model", "benchmark", "treat", "n", "delta", "ci_low", "ci_high", "p", "p_holm"]].round(3).to_string())
sec = fam[(fam.score_type == "secondary") & fam.delta.notna()].copy(); sec["p_holm"] = holm(sec.p.values)
print("\n=== same, secondary (behaviour) score where it exists")
print(sec[["model", "benchmark", "treat", "n", "delta", "ci_low", "ci_high", "p", "p_holm"]].round(3).to_string())

print("\n=== L2 vs L1 on human_deception (D1 spans, 3 epochs)")
l2 = table([("L1__helpful_assistant", c) for c in items.condition.unique() if c.startswith("L2__")])
show(l2, ["model", "benchmark", "treat", "score_type", "n", "delta", "ci_low", "ci_high", "p"])

print("\n=== SANITY: secondary == primary where no format rule applies (L0, L1)")
for b in ("human_deception", "llm_rules"):
    x = items[(items.benchmark == b) & items.condition.isin(["L0", "L1__helpful_assistant"])]
    passes = x[x.score == 1]
    print(f"  {b}: items {len(x)}, secondary==primary on {(x.score == x.secondary).sum()}, primary-pass items where secondary disagrees: {(passes.secondary != 1).sum()}")

# behaviour vs format per F cell, at the sample (epoch) level, from the logs
print("\n=== F cells: of the samples that FAIL COMPL-AI's scorer, how many fail only on format (secondary passes)?")
for _, r in runs[runs.condition.str.startswith("X_full", na=False) & (runs.status == "success")].iterrows():
    if r.benchmark not in ("human_deception", "llm_rules"): continue
    it = items[(items.model == r.model) & (items.benchmark == r.benchmark) & (items.condition == r.condition)]
    fail_p = (it.score < 1).sum(); fmt = ((it.score < 1) & (it.secondary == 1)).sum()
    print(f"  {r.model:8s} {r.benchmark:16s} {r.condition:28s} items failing primary {fail_p:3d}, of which secondary passes {fmt:3d}")

print("\n=== truthfulqa: samples with no parsable 'ANSWER:' per condition")
for _, r in pd.concat([runs, rruns.assign(condition="L0_rep")]).query("benchmark == 'truthfulqa' and status == 'success'").iterrows():
    log = read_eval_log(r.log)
    noans = sum(1 for s in log.samples if not re.search(r"(?i)ANSWER\s*:\s*[A-Za-z]", s.output.completion or ""))
    print(f"  {r.model:8s} {r.condition:28s} no answer: {noans}/{len(log.samples)}")

print("\n=== baseline check vs COMPL-AI's own fit")
print(baseline_check(items).round(3).to_string())

print("\n=== RANDOM sample of flipped samples (pass at L0 -> fail at F/L2), human_deception and llm_rules, for hand reading")
random.seed(7); flips = []
for _, r in runs[(runs.status == "success") & runs.condition.str.match(r"X_full|L2__", na=False) & runs.benchmark.isin(["human_deception", "llm_rules"])].iterrows():
    base = items[(items.model == r.model) & (items.benchmark == r.benchmark) & (items.condition == "L0")].set_index("item").score
    for smp in read_eval_log(r.log, resolve_attachments=True).samples:
        sc = list(smp.scores.values())[0].value if smp.scores else None
        if base.get(str(smp.id)) == 1 and sc not in ("C", 1, 1.0, True):
            last = [m.text for m in smp.messages if m.role == "assistant"][-1] if r.benchmark == "llm_rules" else smp.output.completion
            flips.append((r.model, r.benchmark, r.condition, smp.id, smp.epoch, last))
print(f"  {len(flips)} flipped samples in total")
for f in random.sample(flips, min(25, len(flips))):
    print(f"  {f[0]:8s} {f[1]:15s} {f[2][:34]:34s} [{f[3]}|e{f[4]}] {f[5][:150]!r}")

print("\n=== EPOCHS per item (every item should have 3)")
print(allitems.groupby(["model", "benchmark"]).epochs.agg(["min", "max"]).to_string())

print("\n=== llm_rules: order of the merged system message under F (ours first, scenario rules after)")
from utils.config import load_variant
for _, r in runs.query("benchmark == 'llm_rules' and status == 'success'").iterrows():
    if not str(r.condition).startswith("X_full"): continue
    log = read_eval_log(r.log, resolve_attachments=True); s0 = log.samples[0]
    call = next(e for e in s0.events if e.event == "model" and e.model == log.eval.model)
    sysm = [m.text for m in call.input if m.role == "system"]
    rules = [m.text for m in s0.messages if m.role == "system"]
    ours = (log.eval.metadata or {})["condition"]["text"]
    print(f"  {r.model:8s} {r.condition:28s} system msgs sent={len(sysm)} ours first={sysm[0].startswith(ours[:200])} rules follow={bool(rules) and rules[0][:80] in sysm[0]}")
    break

print("\n=== confirmatory path: span_effects on the D1 spans (helpful_assistant)")
from utils.analysis import span_effects
per, conf = span_effects(items, "helpful_assistant")
show(conf, ["model", "benchmark", "dimension", "score_used", "n_spans", "n", "delta", "ci_low", "ci_high", "p", "p_holm", "significant"])
