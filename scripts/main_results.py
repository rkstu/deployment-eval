"""Print the main run's registered results from its per-item scores.

    compl-ai/.venv/bin/python scripts/main_results.py <scores.parquet>

`export_release.py --scores-only` writes the file, and src/utils/analysis.py computes everything here. It takes
several minutes (1,000,000 permutations per test). The scores must be unrounded: at 6 decimals, 5 of 42 becomes 6.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils.analysis import span_effects, whole_prompt_effects  # noqa: E402
from utils.config import load_models  # noqa: E402


def main(path):
    items = pd.read_parquet(path)
    # Only the primary models are tested; dropping the others first saves time.
    items = items[items.model.isin([k for k, m in load_models().items() if m.get("role") == "primary"])]
    whole = whole_prompt_effects(items)[0]
    logged = whole_prompt_effects(items, "score_complai")[0]
    spans = span_effects(items, "helpful_assistant")[1]
    labels = [*whole.label, *spans.label]
    print(whole.loc[whole.significant, ["prompt", "benchmark", "delta", "p_holm"]].to_string(index=False))
    print(f"{whole.n_perm.iloc[0]:,} permutations per test (registered: 1,000,000)")
    print(f"whole prompts, changed: {whole.significant.sum()} of {len(whole)}")
    print(f"  with blank replies scored as COMPL-AI scored them: {logged.significant.sum()} of {len(logged)}")
    print(f"single instructions, changed: {spans.significant.sum()} of {len(spans)}")
    print(f"uninformative (base score at the ceiling or floor): {labels.count('uninformative')} of {len(labels)}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
