# SPAR midterm report

The midterm report is a snapshot of the project on November 1, 2026: the pipeline audit on three models, six benchmarks and three repeats, and what it shows so far. Every number, table, figure and quote in it is generated from the frozen release `release/prelim-v1`, and none is typed by hand.

## Files

| Path | What it is |
|---|---|
| `paper/report.tex` | the report, following SPAR's "Midterm Report Outline: Empirical Research" (Abstract, Introduction, Related Work, Methods, Results, Discussion, Conclusion, References in IEEE style). Edit the prose here |
| `paper/report.pdf` | the compiled report |
| `paper/numbers.tex` | every number and quote, as LaTeX macros. **Generated, don't edit** |
| `paper/table_layers.tex`, `paper/table_gemini.tex` | the two results tables. **Generated** |
| `paper/figures/figure1.pdf` | Figure 1. **Generated** |
| `paper/references.bib` | bibliography; every entry checked against arXiv or the ACL Anthology |
| `paper/sparreport.cls` | the SPAR report class, copied from the template |
| `scripts/paper_numbers.py` | writes `numbers.tex`, both tables and Figure 1 from a release |
| `scripts/make_public.py` | makes the public copy of a release: leaves out AISPA prompt text and raw logs, redacts harmful replies, keeps every score |
| `scripts/push_hf.py` | uploads a release to Hugging Face (private first, public only after the file list checks out) |
| `scripts/hf_dataset_card.md` | the dataset card published as the Hugging Face README |

## Rebuild the report

From the repo root:

```bash
compl-ai/.venv/bin/python scripts/audit/prereg_checks.py release/prelim-v1   # pre-registration checks into analysis/, once per release
uv run --no-project --with pandas --with matplotlib \
    python internal_context/spar_midterm/scripts/paper_numbers.py release/prelim-v1 internal_context/spar_midterm/paper
cd internal_context/spar_midterm/paper && tectonic -X compile report.tex   # or pdflatex + bibtex, or Overleaf
```

On a shared LaTeX editor, upload the `paper/` folder as is. Only edit `report.tex` and `references.bib`. If the data changes, rerun `paper_numbers.py` and re-upload the generated files.

## Verify the published results

The data behind the report is public at https://huggingface.co/datasets/lightmate/compl-ai-deployment-prompts-audit. Anyone can check it without this repo:

```bash
pip install huggingface_hub numpy pandas
python -c "from huggingface_hub import snapshot_download; snapshot_download('lightmate/compl-ai-deployment-prompts-audit', repo_type='dataset', local_dir='audit')"
cd audit
shasum -a 256 -c SHA256SUMS                    # every file is as published
cp analysis/comparisons.csv /tmp/published.csv
python provenance/scripts/reproduce.py .       # recompute every comparison from data/items.csv
cmp analysis/comparisons.csv /tmp/published.csv && echo "all comparisons reproduce"
```

The paper's numbers then follow from that release with `paper_numbers.py`, as above.

## How the dataset was published

```bash
compl-ai/.venv/bin/python internal_context/spar_midterm/scripts/make_public.py release/prelim-v1 release/prelim-v1-public
HF_UPLOAD_KEY=... compl-ai/.venv/bin/python internal_context/spar_midterm/scripts/push_hf.py \
    release/prelim-v1-public lightmate/compl-ai-deployment-prompts-audit --make-public
```

The public copy leaves out the system-prompt text and raw logs, because AISPA's SystemPromptIndex has no licence, and redacts the 65 strong_reject replies the judge rated as giving help, plus 2 replies that quote their prompt. `conditions.csv` records each prompt's source file and checksums instead.
