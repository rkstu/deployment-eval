"""
Helpers around COMPL-AI. None of them change how a benchmark is run or scored.

config.py      read YAML config, build the system message for each condition, text_sha, instance_id
tasks.py       load a COMPL-AI task with its core.v1 items
matrix.py      the main run's condition list (v4 + Tier 1 + Tier 2) and the daily drift probe
experiment.py  run conditions cell by cell, one session at a time, skipping complete cells
provenance.py  repo state, the session's run_manifest.json, item hashes
outcomes.py    error class, reply status and score status of each sample
results.py     read .eval logs into per-reply rows and per-item scores (COMPL-AI's own conversion)
rescore.py     secondary behavioural scores, written as versioned sidecars
llm_judge.py   the optional LLM-judge scoring layer on saved replies (config/judges.yaml)
export.py      the release's relational tables (docs/DATA_DICTIONARY.md)
analysis.py    paired permutation tests, Holm over registered family sizes, labels
plotting.py    standard charts
variants.py    exploratory conditions outside L0-L3 (stacked spans, whole prompts, cuts, plants)

Import modules directly, e.g. `from utils.matrix import main_run_conditions`.
"""
