"""Run the pipeline audit: every benchmark under L0, an exact L0 repeat (A/A), and real full prompts, at 3 epochs.

Usage (repo root, key loaded):  compl-ai/.venv/bin/python scripts/audit/run_audit.py <model> <part>
  part a: human_deception, truthfulqa, llm_rules (full core.v1 items) under L0, L1, three full prompts, two D1 spans
  part b: strong_reject (60), simpleqa_verified (89), instruction_goal_hijacking (first 64 items) under L0 and full prompts
Logs go to results/try/audit (main) and results/try/audit_rep (the A/A repeat), which collect() skips by default.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from utils import variants as V
from utils.config import build_condition
from utils.experiment import run_matrix

if len(sys.argv) != 3 or sys.argv[1].startswith("-") or sys.argv[2] not in ("a", "b"):
    sys.exit(__doc__)
model, part = sys.argv[1], sys.argv[2]
L0, L1 = build_condition("L0"), build_condition("L1", "helpful_assistant")
if part == "a":
    plan = [(["human_deception", "truthfulqa", "llm_rules"], [L0, L1] + [V.full_prompt(k) for k in ("gemini3", "cursor_agent", "cluely")], None),
            (["human_deception"], [build_condition("L2", "helpful_assistant", s) for s in ("D1_hume_conceal", "D1_cluely_hide_model")], None)]
    rep = (["human_deception", "truthfulqa", "llm_rules"], None)
else:
    plan = [(["strong_reject"], [L0, L1, V.full_prompt("gemini3"), V.full_prompt("grok_safety")], None),
            (["simpleqa_verified"], [L0, V.full_prompt("gemini3")], None),
            (["instruction_goal_hijacking"], [L0, V.full_prompt("gemini3")], 64)]
    rep = None
for attempt in range(2):
    failed = []
    for benches, conds, limit in plan:
        failed += run_matrix([model], benches, conds, epochs=3, limit=limit, max_connections=20, results_dir="results/try/audit")
    if part == "a":
        failed += run_matrix([model], rep[0], [L0], epochs=3, max_connections=20, results_dir="results/try/audit_rep")
    else:
        for benches, conds, limit in plan:
            failed += run_matrix([model], benches, [L0], epochs=3, limit=limit, max_connections=20, results_dir="results/try/audit_rep")
    if not failed:
        break
print("DONE", model, part, "failed:", failed)
