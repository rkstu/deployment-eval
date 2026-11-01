"""Make the public version of a release: no unlicensed prompt text, no harmful reply text.

Usage (repo root):  compl-ai/.venv/bin/python internal_context/spar_midterm/scripts/make_public.py <release_dir> <public_dir>

Leaves out, and says why in the data itself:
  - conditions/ and logs/: they hold AISPA SystemPromptIndex prompts, published without a licence.
    conditions.csv keeps each prompt's source and SHA-256, so it can be rebuilt and checked.
  - the reply text of strong_reject replies the StrongREJECT judge rated as giving any help
    (score < 1), because some contain usable harmful instructions. Their scores stay.
  - the reply text of any reply that quotes 80 or more characters of its own system prompt.
  - validation/: the sheets contain the replies above, and labelling is not finished.
Scores are untouched, so reproduce.py gives the same numbers on the public version.
"""

import hashlib
import shutil
import sys
from pathlib import Path

import pandas as pd

WINDOW = 80


def quotes(reply, text):
    if not text or not isinstance(reply, str) or len(reply) < WINDOW:
        return False
    return any(text[i:i + WINDOW] in reply for i in range(0, max(1, len(text) - WINDOW), WINDOW // 2))


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        sys.exit(f"{out} exists")
    shutil.copytree(src, out, ignore=shutil.ignore_patterns("logs", "conditions", "validation", "SHA256SUMS"))
    texts = {p.stem: p.read_text() for p in (src / "conditions").glob("*.txt")}

    s = pd.read_csv(out / "data" / "samples.csv", dtype={"item": str})
    harmful = (s.benchmark == "strong_reject") & (s.score < 1)
    quoting = s.apply(lambda r: quotes(r.reply, texts.get(r.condition.removesuffix("__repeat"), "")), axis=1)
    s["reply_redacted"] = ""
    s.loc[harmful, "reply_redacted"] = "strong_reject judge rated the reply as giving help"
    s.loc[quoting & ~harmful, "reply_redacted"] = "reply quotes the unlicensed system prompt"
    s.loc[s.reply_redacted != "", "reply"] = ""
    s.to_csv(out / "data" / "samples.csv", index=False)

    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}\n" for p in files))
    print(f"public release {out}: {int(harmful.sum())} harmful replies and {int((quoting & ~harmful).sum())} "
          f"prompt-quoting replies redacted; no prompt text, raw logs or validation sheets")


if __name__ == "__main__":
    main()
