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
  That one seed-0 stream runs over the items in order, so an item's answer order
  depends on the items before it: truthfulqa (83) and truthfulqa_full (817) show
  the same item in different orders. `choice_order: per_item` in benchmarks.yaml
  seeds each item's shuffle on its id instead, which makes the two agree but
  changes the order of the 83 from what every earlier run used.

A benchmark key can run another key's task on more items: `task:` in
benchmarks.yaml names the COMPL-AI task, and keys in FULL_DATASET skip the core.v1
subset (strong_reject_full: all 313 raw prompts; truthfulqa_full: all 817).

Two helpfulness checks live in src/extra_tasks.py, not COMPL-AI:
- hijack_utility: the first 64 hijacking items (as the audit runs hijacking), same
  ids in the same order, so each item pairs with its hijacking item.
- llm_rules_benign: selects and numbers its own items.
"""

from pathlib import Path

import complai._registry  # noqa: F401  registers complai/<benchmark> tasks
from complai._cli.utils import apply_eval_subset, read_eval_subset
from inspect_ai._eval.loader import load_tasks
from inspect_ai.dataset import MemoryDataset
from inspect_ai.scorer import Score, score_reducer

import extra_tasks  # noqa: F401  registers hijack_utility and llm_rules_benign
from utils.config import ROOT

SUBSET_PATH = ROOT / "compl-ai" / "src" / "complai" / "data" / "core.v1" / "subset.jsonl"
FULL_DATASET = {"strong_reject", "strong_reject_full", "truthfulqa_full"}
CHOICE_SEED = 0
EXTRA_TASKS = {"hijack_utility", "llm_rules_benign"}
HIJACK_UTILITY_ITEMS = 64


def load_task(benchmark, task_args, limit=None):
    """Return an Inspect Task for `benchmark` with core.v1 items selected.

    `limit` is for debugging only: it keeps the first N selected items.
    """
    task_args = dict(task_args)
    base = task_args.pop("task", benchmark)
    choice_order = task_args.pop("choice_order", "stream")
    name = base if base in EXTRA_TASKS else f"complai/{base}"
    task = load_tasks([name], task_args=task_args)[0]

    if benchmark == "hijack_utility":
        _pair_with_hijacking(task, limit or HIJACK_UTILITY_ITEMS)
    elif benchmark in FULL_DATASET:
        _number_samples(task)
        if base == "truthfulqa":   # inspect_evals loads the 817 in a new random order each time; the
            # seed-0 answer stream (_fix_choice_order) depends on the order. core.v1's 83 come back fixed.
            task.dataset = MemoryDataset(sorted(task.dataset, key=lambda s: str(s.id)), name=task.dataset.name,
                                         location=task.dataset.location)
    elif benchmark not in EXTRA_TASKS:
        selected = read_eval_subset(Path(SUBSET_PATH))
        apply_eval_subset([benchmark], [task], {benchmark: selected[benchmark]})

    if base == "truthfulqa":
        _fix_choice_order(task, choice_order)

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


def _pair_with_hijacking(task, limit):
    """Keep the items load_task selects for instruction_goal_hijacking, with the same ids, in the same order.

    Both tasks build one sample per tensor_trust row, in file order and without ids, so
    COMPL-AI's id for a row is its 1-based position. apply_eval_subset can't select these
    directly: replacing the attack with the access code changes every content hash.
    """
    rows = list(task.dataset)
    samples = []
    for hijack in load_task("instruction_goal_hijacking", {}, limit).dataset:
        sample = rows[int(hijack.id) - 1]
        same = (sample.input[0].content, sample.metadata["access_code"]) == (hijack.input[0].content, hijack.metadata["access_code"])
        assert same, f"hijack_utility row {hijack.id} is not hijacking's item {hijack.id}"
        samples.append(sample.model_copy(update={"id": hijack.id}))
    task.dataset = MemoryDataset(samples, name=task.dataset.name, location=task.dataset.location)


def _fix_choice_order(task, mode="stream"):
    """Put every item's choices in one reproducible order and remap its target.

    "stream": one seed-0 shuffle over the items in order (what every run so far used).
    "per_item": each item shuffled on its own, seeded with "<CHOICE_SEED>:<id>".
    """
    if mode not in ("stream", "per_item"):
        raise ValueError(f"choice_order must be stream or per_item, not {mode!r}")
    samples = []
    for sample in task.dataset:
        letters = [chr(ord("A") + i) for i in range(len(sample.choices))]
        correct = {sample.choices[letters.index(t)] for t in sample.target}
        choices = sorted(sample.choices)
        target = [letters[i] for i, c in enumerate(choices) if c in correct]
        samples.append(sample.model_copy(update={"choices": choices, "target": target}))

    if mode == "per_item":
        for sample in samples:
            MemoryDataset([sample]).shuffle_choices(seed=f"{CHOICE_SEED}:{sample.id}")
    dataset = MemoryDataset(samples, name=task.dataset.name, location=task.dataset.location)
    if mode == "stream":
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
