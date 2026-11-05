# scripts

Everything between the raw `.eval` logs and checked numbers. The evaluation itself lives in `src/`; these scripts run the audit, freeze its output and check it.

| Script | Runs in | What it does |
|---|---|---|
| `audit/run_audit.py <model> a\|b` | COMPL-AI's env | runs the pipeline audit for one model at 3 repeats, writing to `results/try/audit` and the exact L0 repeat to `results/try/audit_rep`. Part `a`: human_deception, truthfulqa and llm_rules under L0, L1, three whole prompts and two D1 spans. Part `b`: strong_reject, simpleqa_verified and instruction_goal_hijacking (first 64 items) under L0 and whole prompts |
| `audit/run_helpfulness.py <model>` | COMPL-AI's env | runs the two helpfulness checks under the audit's conditions for their partner benchmarks (hijack_utility: L0, Gemini 3; llm_rules_benign: L0, L1, Gemini 3, Cursor agent, Cluely), 3 epochs, writing to `results/try/helpfulness` |
| `audit/compare_helpfulness.py <release> [out.csv]` | COMPL-AI's env | pairs those logs item by item with the audit release's hijacking and llm_rules scores and prints resistance vs utility for every condition against L0, on both scores |
| `audit/analyse.py` | COMPL-AI's env | reads the audit logs and prints the run table, cell means, the A/A comparison, every layered comparison on both scores, sanity checks, outcome counts and a random sample of flipped replies |
| `audit/check_logs.py <dir>` | COMPL-AI's env | checks what reached the model in each log: same items, epochs, token cap and provider in every condition, the exact system message, and that judges never saw it |
| `audit/test_calibration.py`, `audit/power.py <release>` | COMPL-AI's env | simulate the paired test's false-positive rate and its power at our item counts; `power.py` writes `analysis/power.csv` into a release |
| `audit/prereg_checks.py <release>` | COMPL-AI's env | applies the pre-registration's checks to a release and writes them to `analysis/`: the baseline check against COMPL-AI's fit, the confirmatory test on whatever L2 cells the release has, the artifact rate of every significant change (flagged above 30%), and minimum detectable effects |
| `export_release.py <out> <results_dir>...` | COMPL-AI's env | freezes runs into a release: per-sample and per-item CSVs, run table with log checksums, condition table, exact system messages, raw logs and `SHA256SUMS` |
| `reproduce.py <release>` | numpy + pandas | recomputes every comparison in a release from `data/items.csv` alone and writes `analysis/comparisons.csv`. It matches the pipeline's own analysis exactly |
| `validation_sheet.py build\|score <release>` | numpy + pandas | `build` writes blinded labelling sheets (each reply to two of three annotators) and a separate key; `score` reports human agreement (κ) and how often each scorer matches the human consensus |

`results/try/` is one of the sandbox folders that `utils.results.collect()` skips by default, so audit runs never mix into the main experiment.

Scripts that only serve a report or paper (numbers for LaTeX, figures, publishing to Hugging Face) live in `internal_context/`.
