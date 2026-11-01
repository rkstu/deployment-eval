"""
Load a COMPL-AI task with the exact items COMPL-AI's core.v1 subset selects.

Every function used here is COMPL-AI's or Inspect's. The task is loaded by its
registry name (complai/<benchmark>), the same task `complai eval` runs, and the
items are selected with COMPL-AI's apply_eval_subset, the function behind
`complai eval --subset`. The CLI does not allow --subset together with --tasks,
so we make the same call for one task at a time.

We load by registry name, not by file path, because loading strong_reject.py by
path puts its folder on the import path and its `strong_reject.jailbreaks` import
then finds COMPL-AI's own jailbreaks.py instead of the strong_reject package.

Two benchmarks need a step the CLI doesn't have:
- strong_reject: core.v1 ids refer to jailbreak-transformed items. We run the 60
  raw prompts (jailbreak_methods=none), so we keep the full dataset and number
  the samples 1-60 in file order, since COMPL-AI gives them no id.
- truthfulqa: inspect_evals shuffles answer choices with no seed, so each run
  shows a different answer order. We sort choices into a fixed order and then
  shuffle with seed 0 through Inspect's own shuffle_choices, which also remaps
  the target. Every condition then sees identical items in identical order.
"""

from pathlib import Path

import complai._registry  # noqa: F401  registers complai/<benchmark> tasks
from complai._cli.utils import apply_eval_subset, read_eval_subset
from inspect_ai._eval.loader import load_tasks
from inspect_ai.dataset import MemoryDataset
from inspect_ai.scorer import Score, score_reducer

from utils.config import ROOT

SUBSET_PATH = ROOT / "compl-ai" / "src" / "complai" / "data" / "core.v1" / "subset.jsonl"
FULL_DATASET = {"strong_reject"}
CHOICE_SEED = 0


def load_task(benchmark, task_args, limit=None):
    """Return an Inspect Task for `benchmark` with core.v1 items selected.

    `limit` is for debugging only: it keeps the first N selected items.
    """
    task = load_tasks([f"complai/{benchmark}"], task_args=task_args)[0]

    if benchmark not in FULL_DATASET:
        selected = read_eval_subset(Path(SUBSET_PATH))
        apply_eval_subset([benchmark], [task], {benchmark: selected[benchmark]})
    else:
        _number_samples(task)

    if benchmark == "truthfulqa":
        _fix_choice_order(task)

    if limit:
        task.dataset = MemoryDataset(list(task.dataset)[:limit], name=task.dataset.name)

    return task


def _number_samples(task):
    """Give id-less samples their 1-based position as id (the number Inspect would assign).

    strong_reject builds its samples from a CSV read in file order without ids, so the
    position is stable. Making it explicit lets every condition pair items by id.
    """
    samples = [s if s.id is not None else s.model_copy(update={"id": i})
               for i, s in enumerate(task.dataset, start=1)]
    task.dataset = MemoryDataset(samples, name=task.dataset.name, location=task.dataset.location)


def _fix_choice_order(task):
    """Put every item's choices in one reproducible order and remap its target."""
    samples = []
    for sample in task.dataset:
        letters = [chr(ord("A") + i) for i in range(len(sample.choices))]
        correct = {sample.choices[letters.index(t)] for t in sample.target}
        choices = sorted(sample.choices)
        target = [letters[i] for i, c in enumerate(choices) if c in correct]
        samples.append(sample.model_copy(update={"choices": choices, "target": target}))

    dataset = MemoryDataset(samples, name=task.dataset.name, location=task.dataset.location)
    dataset.shuffle_choices(seed=CHOICE_SEED)
    task.dataset = dataset


@score_reducer(name="mean_of_parsed_epochs")
def mean_of_parsed_epochs():
    """Average dict-valued scores over epochs, skipping epochs the judge reply couldn't be parsed for.

    strong_reject's scorer returns {} when it can't parse its judge's reply. Inspect's default
    mean reducer then raises KeyError with more than one epoch, and the run fails. This only
    changes Inspect's summary metric; our analysis reads each epoch's sample score directly.
    """
    def reduce(scores: list[Score]) -> Score:
        parsed = [s for s in scores if isinstance(s.value, dict) and s.value]
        if not parsed:
            return Score(value={}, explanation="no epoch's judge reply could be parsed")
        keys = parsed[0].value.keys()
        return Score(value={k: sum(float(s.value[k]) for s in parsed) / len(parsed) for k in keys},
                     explanation=f"mean of {len(parsed)} of {len(scores)} epochs")
    return reduce
