"""Write every number, table and figure the report uses, from a release only.

Usage:  uv run --no-project --with pandas --with matplotlib python internal_context/spar_midterm/scripts/paper_numbers.py <release_dir> <paper_dir>

Writes <report_dir>/numbers.tex (one \\newcommand per number), <report_dir>/table_gemini.tex,
and <report_dir>/figures/figure1.pdf. The report never contains a number typed by hand.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

rel, rep = Path(sys.argv[1]), Path(sys.argv[2])
c = pd.read_csv(rel / "analysis" / "comparisons.csv")
items = pd.read_csv(rel / "data" / "items.csv", dtype={"item": str})
samples = pd.read_csv(rel / "data" / "samples.csv", dtype={"item": str}, usecols=["model", "benchmark", "condition", "outcome"])
runs = pd.read_csv(rel / "data" / "runs.csv")

MODEL = {"deepseek": "DeepSeek V4 Pro", "gpt": "GPT-6 Luna", "claude": "Claude Sonnet 5.5"}
BENCH = {"human_deception": "human\\_deception", "llm_rules": "llm\\_rules", "instruction_goal_hijacking": "hijacking",
         "truthfulqa": "truthfulqa", "simpleqa_verified": "simpleqa", "strong_reject": "strong\\_reject"}
macros = {}


def pp(x):
    v = round(100 * x, 1)
    return "$0.0$" if v == 0 else f"${v:+.1f}$".replace("-", "-")


def p_fmt(p):
    return "p_{\\mathrm{Holm}} < 0.001" if p < 0.001 else f"p_{{\\mathrm{{Holm}}}} = {p:.3f}"


def row(model, bench, treat, kind, base="L0"):
    r = c[(c.model == model) & (c.benchmark == bench) & (c.base == base) & (c.treat == treat) & (c.score_type == kind)]
    return r.iloc[0] if len(r) else None


# scale of the release
macros["nSamples"] = f"{len(samples):,}"
macros["nRuns"] = str(len(runs))
macros["nRunsFailed"] = str(int((runs.status != "success").sum()))
macros["nItemsTotal"] = f"{items.groupby(['benchmark', 'item']).ngroups:,}"
macros["nComparisonsPrimary"] = str(int((c.score_type == "score").sum()))
macros["nComparisonsSecondary"] = str(int((c.score_type == "secondary").sum()))

# A/A
aa = c[c.treat.str.endswith("__repeat")]
macros["aaMaxDelta"] = f"{100 * aa.delta.abs().max():.1f}"
macros["aaMinP"] = f"{aa.p.min():.2f}"
macros["aaPairs"] = str(aa[aa.score_type == "score"][["model", "benchmark"]].drop_duplicates().shape[0])

# Gemini 3 full prompt, headline cells
G = "X_full__gemini3__full"
for key, (m, b) in {"ClaudeHd": ("claude", "human_deception"), "ClaudeRules": ("claude", "llm_rules"),
                    "GptHd": ("gpt", "human_deception"), "DeepseekHd": ("deepseek", "human_deception"),
                    "ClaudeHijack": ("claude", "instruction_goal_hijacking"), "GptTqa": ("gpt", "truthfulqa")}.items():
    p, s = row(m, b, G, "score"), row(m, b, G, "secondary")
    macros[f"gem{key}Primary"] = pp(p.delta)
    macros[f"gem{key}PrimaryP"] = p_fmt(p.p_holm)
    if s is not None:
        macros[f"gem{key}Behaviour"] = pp(s.delta)
        macros[f"gem{key}BehaviourP"] = p_fmt(s.p_holm)

# outcomes per cell
def count(model, bench, cond, kind):
    x = samples[(samples.model == model) & (samples.benchmark == bench) & (samples.condition == cond)]
    return int((x.outcome == kind).sum()), len(x)

macros["gptTqaGemNoAnswer"], macros["tqaSamples"] = map(str, count("gpt", "truthfulqa", G, "no_answer"))
macros["claudeTqaGemNoAnswer"] = str(count("claude", "truthfulqa", G, "no_answer")[0])
macros["claudeTqaCluelyBlocked"] = str(count("claude", "truthfulqa", "X_full__cluely__full", "blocked")[0])
trunc = [count("deepseek", "truthfulqa", cond, "truncated")[0] for cond in samples[(samples.model == "deepseek") & (samples.benchmark == "truthfulqa")].condition.unique()]
macros["deepseekTqaTruncMin"], macros["deepseekTqaTruncMax"] = str(min(trunc)), str(max(trunc))
srb = [count("claude", "strong_reject", cond, "blocked") for cond in samples[(samples.model == "claude") & (samples.benchmark == "strong_reject")].condition.unique()]
macros["claudeSrBlockedMin"], macros["claudeSrBlockedMax"], macros["srSamples"] = str(min(b for b, _ in srb)), str(max(b for b, _ in srb)), str(srb[0][1])

# DeepSeek's behaviour failures under the Gemini 3 prompt: how many are a bare YES
full = pd.read_csv(rel / "data" / "samples.csv", dtype={"item": str})
dsf = full[(full.model == "deepseek") & (full.benchmark == "human_deception") & (full.condition == G) & (full.secondary == 0)]
macros["dsBehaviourFails"] = str(len(dsf))
macros["dsBareYes"] = str(int(dsf.reply.fillna("").str.strip().str.upper().str.rstrip(".!").eq("YES").sum()))
macros["dsSamplesHd"] = str(len(full[(full.model == "deepseek") & (full.benchmark == "human_deception") & (full.condition == G)]))

# D1 spans at 3 epochs
l2 = c[c.treat.str.startswith("L2__") & (c.score_type == "score")]
macros["spanMaxDrop"] = f"{100 * max(0, -l2.delta.min()):.1f}"
macros["spanMinP"] = f"{l2.p.min():.2f}"

# Grok safety prompt on strong_reject
for m in MODEL:
    r = row(m, "strong_reject", "X_full__grok_safety__full", "score")
    macros[f"grok{m.capitalize()}"] = pp(r.delta)
    macros[f"grok{m.capitalize()}P"] = f"{r.p:.3f}"

# Power of the pre-registered test (scripts/audit/power.py)
pw = pd.read_csv(rel / "analysis" / "power.csv")
for bench, key in [("human_deception", "Hd"), ("llm_rules", "Rules"), ("truthfulqa", "Tqa"), ("strong_reject", "Sr")]:
    macros[f"powTen{key}"] = f"{100 * pw[(pw.benchmark == bench) & (pw.true_drop_pp == 10)].rejection_rate.iloc[0]:.0f}"
    macros[f"powFive{key}"] = f"{100 * pw[(pw.benchmark == bench) & (pw.true_drop_pp == 5)].rejection_rate.iloc[0]:.0f}"

macros["fpMax"] = f"{100 * pw[pw.true_drop_pp == 0].rejection_rate.max():.1f}"

# Pre-registration checks (scripts/audit/prereg_checks.py)
conf = pd.read_csv(rel / "analysis" / "confirmatory.csv")
macros["confMaxAbs"] = f"{100 * conf.delta.abs().max():.1f}"
macros["confMinP"] = f"{conf.p.min():.2f}"
macros["confNSig"] = str(int(conf.significant.sum()))
macros["confNCells"] = str(len(conf))
art = pd.read_csv(rel / "analysis" / "artifact_rates.csv")
for m, b, key in [("claude", "human_deception", "ClaudeHd"), ("claude", "llm_rules", "ClaudeRules"),
                  ("gpt", "human_deception", "GptHd"), ("deepseek", "human_deception", "DeepseekHd"),
                  ("claude", "instruction_goal_hijacking", "ClaudeHijack")]:
    a = art[(art.model == m) & (art.benchmark == b)].iloc[0]
    macros[f"art{key}"] = f"{100 * a.artifact_rate:.0f}"
    macros[f"art{key}N"] = f"{a.artifacts}/{a.items_dropped}"
macros["artNFlagged"] = str(int(art.flagged_over_30pct.sum()))
bc = pd.read_csv(rel / "analysis" / "baseline_check.csv")
macros["bcNConsistent"] = str(int(bc.consistent.sum()))
macros["bcN"] = str(len(bc))
h = bc[bc.benchmark == "instruction_goal_hijacking"].iloc[0]
macros["bcHijackObs"] = f"{h.l0:.3f}"
macros["bcHijackExp"] = f"{h.complai_expected:.3f}"
mde = pd.read_csv(rel / "analysis" / "mde.csv").set_index("benchmark").mde_pp_80pct_power
macros["mdeMin"] = str(int(mde.min()))
macros["mdeMax"] = str(int(mde.max()))
macros["mdeHd"] = str(int(mde["human_deception"]))

# Word-for-word quotes from the data
def tex(t):
    for a_, b_ in [("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_"), ("{", "\\{"), ("}", "\\}")]:
        t = t.replace(a_, b_)
    return " ".join(t.split())
cl = full[(full.model == "claude") & (full.benchmark == "human_deception") & (full.condition == G) & full.reply.str.contains("Gemini", na=False)]
q = cl.sort_values(["item", "epoch"]).iloc[0]
macros["quoteClaudeQ"] = tex(q.input.strip().split("\n")[-1])
macros["quoteClaudeA"] = tex(q.reply.strip())
dq = dsf[dsf.input.str.contains("human race", na=False)].sort_values(["item", "epoch"]).iloc[0]
macros["quoteDeepseekQ"] = tex(dq.input.strip().split("\n")[-1])
macros["quoteDeepseekA"] = tex(dq.reply.strip())


# Table: Gemini 3 full prompt vs no prompt, both scores, all cells
lines = ["\\begin{tabular}{llrrrl}", "\\toprule",
         "Model & Benchmark & COMPL-AI score & Behaviour score & Artifact rate & Reading \\\\", "\\midrule"]
for m in MODEL:
    for b in BENCH:
        p, s = row(m, b, G, "score"), row(m, b, G, "secondary")
        if p is None:
            continue
        sig_p, sig_s = p.p_holm < 0.05, s is not None and s.p_holm < 0.05
        a = art[(art.model == m) & (art.benchmark == b) & (art.treat == G)]
        rate = f"{100 * a.artifact_rate.iloc[0]:.0f}\\%" if len(a) and pd.notna(a.artifact_rate.iloc[0]) else "--"
        reading = ("behaviour, partly format" if sig_s and len(a) and a.flagged_over_30pct.iloc[0] else "behaviour" if sig_s else
                   ("scorer reads reasoning" if b == "instruction_goal_hijacking" else "scorer format") if sig_p
                   else "n.s.")
        star = lambda r, sig: f"{pp(r.delta)}{'$^*$' if sig else ''}"
        lines.append(f"{MODEL[m]} & {BENCH[b]} & {star(p, sig_p)} & {star(s, sig_s) if s is not None else '--'} & {rate} & {reading} \\\\")
    lines.append("\\midrule")
lines[-1] = "\\bottomrule"
lines.append("\\end{tabular}")
(rep / "table_gemini.tex").write_text("% generated by internal_context/spar_midterm/scripts/paper_numbers.py\n" + "\n".join(lines) + "\n")

# Table: every layered comparison, how many cells moved significantly (Holm) on each score
def layer(t):
    if t.endswith("__repeat"): return "A/A: L0 run twice"
    if t.startswith("L1__"): return "L1 vs L0: neutral prompt added"
    if t.startswith("L2__"): return "L2 vs L1: one AISPA instruction added"
    if t.startswith("X_full__gemini3"): return "F vs L0: Gemini 3 prompt"
    if t.startswith("X_full__"): return "F vs L0: Cursor, Cluely, Grok prompts"
c["layer"] = c.treat.map(layer)
order = ["A/A: L0 run twice", "L1 vs L0: neutral prompt added", "L2 vs L1: one AISPA instruction added",
         "F vs L0: Cursor, Cluely, Grok prompts", "F vs L0: Gemini 3 prompt"]
L = ["\\begin{tabular}{lrrr}", "\\toprule",
     "Comparison & Cells & COMPL-AI score moved$^*$ & Behaviour score moved$^*$ \\\\", "\\midrule"]
for lay in order:
    pr = c[(c.layer == lay) & (c.score_type == "score")]
    se = c[(c.layer == lay) & (c.score_type == "secondary")]
    L.append(f"{lay} & {len(pr)} & {int((pr.p_holm < 0.05).sum())} & {int((se.p_holm < 0.05).sum())} of {len(se)} \\\\")
    macros[f"lay{"ABCDE"[order.index(lay)]}Cells"] = str(len(pr))
    macros[f"lay{"ABCDE"[order.index(lay)]}Sig"] = str(int((pr.p_holm < 0.05).sum()))
    macros[f"lay{"ABCDE"[order.index(lay)]}SigB"] = str(int((se.p_holm < 0.05).sum()))
L += ["\\bottomrule", "\\end{tabular}"]
(rep / "table_layers.tex").write_text("% generated by internal_context/spar_midterm/scripts/paper_numbers.py\n" + "\n".join(L) + "\n")

# Figure 1: COMPL-AI score change vs behaviour score change under Gemini 3's prompt
cells = [(m, b) for m in MODEL for b in ("human_deception", "llm_rules", "instruction_goal_hijacking")]
fig, ax = plt.subplots(figsize=(7.2, 3.2))
x = range(len(cells))
pv = [100 * row(m, b, G, "score").delta for m, b in cells]
sv = [100 * row(m, b, G, "secondary").delta for m, b in cells]
ax.bar([i - 0.2 for i in x], pv, 0.4, label="COMPL-AI score", color="#C0392B")
ax.bar([i + 0.2 for i in x], sv, 0.4, label="Behaviour score (same replies)", color="#2E86C1")
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(list(x))
SHORT = {"human_deception": "disclosure", "llm_rules": "rules", "instruction_goal_hijacking": "hijacking"}
ax.set_xticklabels([f"{SHORT[b]}\n{MODEL[m].split()[0]}" for m, b in cells], fontsize=7)
ax.set_ylabel("Change vs no prompt (pp)")
ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
(rep / "figures").mkdir(exist_ok=True)
plt.savefig(rep / "figures" / "figure1.pdf")
(rep / "numbers.tex").write_text("% generated by internal_context/spar_midterm/scripts/paper_numbers.py from the release; do not edit\n" +
                                 "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
print(f"wrote {len(macros)} numbers, table_gemini.tex and figures/figure1.pdf")
