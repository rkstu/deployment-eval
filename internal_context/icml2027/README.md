# ICML 2027 draft

The draft of the full paper. It has the structure and argument of the final paper, the preliminary results we already have, and marked places for what the main run must supply.

The ICML 2027 style files are not out yet, so the draft uses ICML 2026's (8-page main body, an Impact Statement outside the limit, anonymous submission). Swap in `icml2027.sty` and `.bst` when they are released.

## How to read the draft

| Marker | Meaning |
|---|---|
| grey *prelim* | a real number from the 3-model audit (`release/prelim-v1`) |
| orange **[FILL: ...]** | a result the main run must supply, naming the experiment |
| blue **[Predicted: ...]** | the outcome we expect. These move into pre-registration v4 before the main run, so they are fixed in advance |

`PLAN.md` maps every section to its claim, the evidence we have, the experiment that fills it and the predicted result. It also lists the experiments in order and the repo work the paper depends on.

## Files

| Path | What it is |
|---|---|
| `PLAN.md` | section-by-section plan, value case for ICML and deployers, experiments and repo work in order |
| `paper/main.tex` | the draft. Edit the prose here |
| `paper/main.pdf` | the compiled draft |
| `paper/numbers.tex`, `paper/table_layers.tex`, `paper/table_gemini.tex`, `paper/figures/figure1.pdf` | **Generated** by `../spar_midterm/scripts/paper_numbers.py`, the same numbers as the midterm report |
| `paper/table_decomp.tex`, `paper/figures/forest.pdf` | **Generated** by `scripts/icml_assets.py` |
| `paper/references.bib` | bibliography; every entry checked against arXiv, the ACL Anthology or OpenReview |
| `paper/icml2026.sty`, `icml2026.bst`, `fancyhdr.sty`, `algorithm.sty`, `algorithmic.sty` | the ICML 2026 style files |
| `scripts/icml_assets.py` | writes the forest plot and the cause table from a release |
| `notes/icml_paper_learnings.md` | how comparable accepted papers are structured and what their reviewers rewarded |
| `notes/positioning_2026-11-01.md` | the closest prior work, what we can and cannot claim |
| `notes/repo_improvements.md` | review of this repo against the code repos of comparable papers |

## Rebuild the draft

From the repo root:

```bash
compl-ai/.venv/bin/python scripts/audit/prereg_checks.py release/prelim-v1   # pre-registration checks into analysis/, once per release
uv run --no-project --with pandas --with matplotlib \
    python internal_context/spar_midterm/scripts/paper_numbers.py release/prelim-v1 internal_context/icml2027/paper
uv run --no-project --with pandas --with matplotlib \
    python internal_context/icml2027/scripts/icml_assets.py release/prelim-v1 internal_context/icml2027/paper
cd internal_context/icml2027/paper && tectonic -X compile main.tex
```

On a shared LaTeX editor, upload the `paper/` folder as is and only edit `main.tex` and `references.bib`. After the main run, export a new release with `scripts/export_release.py`, point both scripts at it, and the generated files update together.

To check the preliminary numbers against the public dataset, follow "Verify the published results" in [`../spar_midterm/README.md`](../spar_midterm/README.md).
