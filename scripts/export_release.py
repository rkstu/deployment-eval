"""Export a frozen, checkable release of a results tree.

Usage (repo root):
    compl-ai/.venv/bin/python scripts/export_release.py <out_dir> <results_dir> [--public] [--all-sessions]
    compl-ai/.venv/bin/python scripts/export_release.py <scores.parquet> <results_dir> --scores-only [--all-sessions]

Only main-run logs go in (session >= 1, no debug limit, not in a sandbox folder such as results/try);
--all-sessions also takes session-0 and limited logs (October pilots, audits). builds.skipped_logs
lists what was left out.

Writes:
    tables/<name>.parquet  the relational tables of utils/export.py (docs/DATA_DICTIONARY.md): sessions,
                           cells, conditions, lines, items, item_sets, replies, calls, scores, scorers,
                           probes, builds. Every table is rebuilt from the raw logs by this one command.
    data/samples.csv       one row per used reply: v4 score, behaviour score, outcome, input and reply
                           (the flat file scripts/validation_sheet.py reads)
    logs/                  the raw Inspect .eval logs, at their paths under <results_dir> (omitted with --public)
    ops/                   results/.generation_stats, .endpoints, .order, .sessions (manifests) and the
                           watcher log, when present (omitted with --public)
    SHA256SUMS             checksums of every file written

--public scrubs OpenRouter key paths, org ids and home directories from every stored error body,
and leaves out the system-message and line texts and the raw logs, because they contain AISPA
SystemPromptIndex prompts, which are published without a licence (and the raw logs hold the key
paths). conditions still records each prompt's hash, so anyone with a SystemPromptIndex checkout
can rebuild the exact text (prompts/build_prompts.py, src/utils/variants.py) and check it.
It keeps every reply, reasoning text, judge explanation and benchmark input. A reply can be harmful
or quote its system prompt, so check them before publishing.

--scores-only writes one Parquet file instead: the per-item scores of utils.results.collect(), with ids
(SCORE_COLS) and no text or paths. scripts/main_results.py reads it.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils.config import ROOT  # noqa: E402
from utils.export import build_tables, check, samples_view, write_tables  # noqa: E402
from utils.results import collect  # noqa: E402


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


OPS = [".generation_stats", ".endpoints", ".order", ".sessions", ".watcher.log", ".reconcile", ".judges"]


def export(out, results_dir, public=False, main_run=True):
    out, base = Path(out), Path(results_dir)
    base = base if base.is_absolute() else ROOT / base
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite a release")
    tables = build_tables(base, public=public, main_run=main_run)
    problems = check(tables)
    if problems:
        sys.exit("refusing to write a release with broken tables:\n  " + "\n  ".join(problems))
    (out / "data").mkdir(parents=True)
    samples_view(tables).to_csv(out / "data" / "samples.csv", index=False)
    if not public:
        for rel in tables["cells"].log_path:
            (out / "logs" / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(base / rel, out / "logs" / rel)
        for name in OPS:
            src = base / name
            if src.is_dir():
                shutil.copytree(src, out / "ops" / name)
            elif src.is_file():
                (out / "ops").mkdir(exist_ok=True)
                shutil.copy2(src, out / "ops" / name)
    outputs = write_tables(tables, out / "tables")
    (out / "tables" / "builds.outputs.json").write_text(json.dumps(outputs, indent=1, sort_keys=True))
    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(out)}\n" for p in files))
    return tables


SCORE_COLS = ["model", "benchmark", "condition", "level", "neutral", "span", "item", "score", "score_complai"]


def export_scores(out, results_dir, main_run=True):
    if Path(out).exists():
        sys.exit(f"{out} exists; refusing to overwrite it")
    items = collect(results_dir)[1]
    if main_run:
        items = items[items.sessions != "0"]
    items[SCORE_COLS].to_parquet(out, index=False)   # unrounded: rounding breaks ties in the permutation test
    print(f"wrote {out}: {len(items)} rows")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        sys.exit(__doc__)
    unknown = {a for a in sys.argv[1:] if a.startswith("--")} - {"--public", "--all-sessions", "--scores-only"}
    if unknown:
        sys.exit(f"unknown flag: {' '.join(sorted(unknown))}")
    if "--scores-only" in sys.argv:
        return export_scores(*args, main_run="--all-sessions" not in sys.argv)
    public = "--public" in sys.argv
    t = export(args[0], args[1], public, main_run="--all-sessions" not in sys.argv)
    print(f"wrote {args[0]}: {len(t['cells'])} logs ({t['cells'].used.sum()} used), {len(t['replies'])} replies, "
          f"{len(t['calls'])} calls, {len(t['scores'])} scores"
          f"{' (public: scrubbed, no prompt text, no raw logs)' if public else ''}")


if __name__ == "__main__":
    main()
