# internal_context

Material for writing about the project, not for running it. Nothing in the pipeline (`src/`, `scripts/`, `config/`, `prompts/`) imports anything from here, and this folder is left out when the code is made public.

| Folder | What it holds |
|---|---|
| [`spar_midterm/`](spar_midterm/) | the SPAR midterm report, the scripts that turn the released data into its numbers, and the scripts that published the dataset on Hugging Face |
| [`icml2027/`](icml2027/) | the ICML 2027 draft, its plan, the script for its extra figure and table, and the literature and repo notes behind it |
| [`archive/`](archive/) | notes from earlier designs, kept for the record; they no longer describe the pipeline |

Both papers read their numbers from the same frozen release, `release/prelim-v1` (built by `scripts/export_release.py`), so a number in either paper can be traced to a script and a file.
