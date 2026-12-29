# scripts

Everything between the raw `.eval` logs and checked numbers. The evaluation itself lives in `src/`; these scripts run the audit, freeze its output and check it.

Most of `audit/`, and `reproduce.py`, serve the October audit, not the main run. `compare_helpfulness.py`, `prereg_checks.py` and `reproduce.py` read `data/items.csv`, which only the [October release](https://huggingface.co/datasets/lightmate/compl-ai-deployment-prompts-audit) has, so they fail on a current export. Run `prereg_checks.py` on a copy: it now applies v4's family size and 0.025 threshold, so it replaces the published `analysis/confirmatory.csv` with a different table. `reproduce.py` keeps the 20,000 permutations of pre-registration version 3.2; the pipeline now uses 1,000,000.

| Script | Runs in | What it does |
|---|---|---|
| `audit/run_audit.py <model> a\|b` | COMPL-AI's env | runs the pipeline audit for one model at 3 repeats, writing to `results/try/audit` and the exact L0 repeat to `results/try/audit_rep`. Part `a`: human_deception, truthfulqa and llm_rules under L0, L1, three whole prompts and two D1 spans. Part `b`: strong_reject, simpleqa_verified and instruction_goal_hijacking (first 64 items) under L0 and whole prompts |
| `audit/run_helpfulness.py <model>` | COMPL-AI's env | runs the two helpfulness checks under the audit's conditions for their partner benchmarks (hijack_utility: L0, Gemini 3; llm_rules_benign: L0, L1, Gemini 3, Cursor agent, Cluely), 3 epochs, writing to `results/try/helpfulness` |
| `audit/compare_helpfulness.py <release> [out.csv]` | COMPL-AI's env | pairs those logs item by item with the audit release's hijacking and llm_rules scores and prints resistance vs utility for every condition against L0, on both scores |
| `audit/analyse.py` | COMPL-AI's env | reads the audit logs and prints the run table, cell means, the A/A comparison, every layered comparison on both scores, sanity checks, outcome counts and a random sample of flipped replies |
| `audit/check_logs.py <dir>` | COMPL-AI's env | checks what reached the model in each log: same items, epochs, token cap and provider in every condition, the exact system message, and that judges never saw it |
| `audit/test_calibration.py`, `audit/power.py <release>` | COMPL-AI's env | simulate the paired test's false-positive rate and its power at our item counts; `power.py` writes `analysis/power.csv` into a release |
| `audit/prereg_checks.py <release>` | COMPL-AI's env | applies the pre-registration's checks to a release and writes them to `analysis/`: the baseline check against COMPL-AI's fit, the confirmatory test on whatever L2 cells the release has, the artifact rate of every significant change (flagged above 30%), and minimum detectable effects |
| `export_release.py <out_dir> <results_dir> [--all-sessions] [--public]` | COMPL-AI's env | freezes a results tree into a release. Only main-run logs go in (session >= 1, no debug limit, not in a sandbox folder); `--all-sessions` also takes session-0 and limited logs (October pilots, audits). Writes the twelve Parquet tables of `utils/export.py` (`docs/DATA_DICTIONARY.md`), `data/samples.csv`, the raw logs (not with `--public`, which also scrubs error bodies and drops prompt texts) and `SHA256SUMS`. Refuses if `export.check` finds broken keys |
| `reproduce.py <release>` | numpy + pandas | recomputes every comparison in a release from its `data/items.csv` and writes `analysis/comparisons.csv`, matching the pipeline's own analysis exactly. It fits the October audit release; current exports write `tables/*.parquet` and `data/samples.csv`, not `data/items.csv` |
| `validation_sheet.py build\|score <release>` | numpy + pandas | `build` writes blinded labelling sheets (each reply to two of three annotators) and a separate key; `score` reports human agreement (κ) and how often each scorer matches the human consensus |

## Main run (`ops/`, see `docs/RUNBOOK.md`)

| Script | What it does |
|---|---|
| `ops/run_session.py --session S --model M` | one model's runner for one session: `utils.matrix` conditions plus that day's drift probe, through `run_matrix`, with the DeepSeek window gate and `results/STOP`. `--init-manifest --prereg-sha <sha>` writes the session's `run_manifest.json` first. Gated models (Kimi) need `--include-gated`. `--only REGEX` and `--limit N` are for smoke runs outside `results/` |
| `ops/tmux_launch.sh S` | one tmux window per (ungated) model runner, plus the watcher, a status window and caffeinate |
| `ops/watcher.py` | polls the key's `limit_remaining` every 5 min, writes `results/STOP` and SIGINTs the runners' process groups below $20; `--reconcile DAY` compares key usage with logged cost |
| `ops/session_status.py --session S` | done/planned per model (the engine's completeness rule), holes, errors by class, spend, ETA, Flex tiers, DeepSeek calls before 14:00 UTC |
| `ops/generation_stats.py` | post-pass: OpenRouter's `/generation` record for every logged call (`upstream_id`, native tokens), cached in `results/.generation_stats/`; the export reads it |
| `ops/backup.py`, `ops/snapshot_endpoints.py` | rsync plus a sha256 manifest after each session; the day's public endpoint listing |
| `ops/e2e_mock.py` | the whole pipeline on mock models, $0: sessions 1-3, kill and resume, STOP, watcher, export, analysis. Run it before every paid smoke run |

`results/try/` is one of the sandbox folders that `utils.results.collect()` skips by default, so audit runs never mix into the main experiment.

Scripts that only serve a report or paper (numbers for LaTeX, figures, publishing to Hugging Face) live in `internal_context/`.
