"""Run the helpfulness checks under the audit's conditions for their partner benchmarks, at 3 epochs.

Usage (repo root, key loaded):  compl-ai/.venv/bin/python scripts/audit/run_helpfulness.py <model>
The audit ran hijacking (first 64) under L0 and Gemini 3's full prompt, and llm_rules under L0, L1 and the
Gemini 3, Cursor agent and Cluely full prompts. Logs go to results/try/helpfulness."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from utils import variants as V
from utils.config import build_condition
from utils.experiment import run_matrix

if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
    sys.exit(__doc__)
model = sys.argv[1]
L0, L1 = build_condition("L0"), build_condition("L1", "helpful_assistant")
plan = [(["hijack_utility"], [L0, V.full_prompt("gemini3")]),
        (["llm_rules_benign"], [L0, L1] + [V.full_prompt(k) for k in ("gemini3", "cursor_agent", "cluely")])]
for attempt in range(2):
    failed = []
    for benches, conds in plan:
        failed += run_matrix([model], benches, conds, epochs=3, max_connections=20, results_dir="results/try/helpfulness")
    if not failed:
        break
print("DONE", model, "failed:", failed)
