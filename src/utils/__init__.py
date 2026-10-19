"""
Helpers around COMPL-AI. None of them change how a benchmark is run or scored.

config.py      read YAML config, build the system message for each condition
tasks.py       load a COMPL-AI task with its core.v1 items
experiment.py  build the condition matrix and run it cell by cell
results.py     read .eval logs into per-item scores (COMPL-AI's own conversion)
rescore.py     secondary behavioural score for human_deception
analysis.py    paired permutation tests and Holm correction
plotting.py    standard charts
variants.py    exploratory conditions outside L0-L3 (stacked spans, whole prompts, removals)

Import modules directly, e.g. `from utils.experiment import conditions, run_matrix`.
"""
