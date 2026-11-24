"""Copy results/ to a second disk and check every .eval of a session against a sha256 manifest.

Usage (repo root, after the session's runners have all exited):
    compl-ai/.venv/bin/python scripts/ops/backup.py --session 1 --target /Volumes/Backup/deployment-eval
    compl-ai/.venv/bin/python scripts/ops/backup.py --session 1 --target <dir> --verify-only

The first run writes results/.sessions/session-<S>/SHA256SUMS (sha256 and path relative
to results/ for every .eval of that session). Later runs check results/ against it first,
so a log that changed after the session closed is reported, not silently re-copied.
Then `rsync -a` (no --delete) copies results/ to <target>/ and the copy is checked too.
"""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ops import RESULTS, session_logs  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_file(results, session):
    return Path(results) / ".sessions" / f"session-{session}" / "SHA256SUMS"


def write_manifest(results, session):
    results = Path(results)
    out = manifest_file(results, session)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{sha256(p)}  {p.relative_to(results)}\n" for p in session_logs(results, session)))
    return out


def verify(manifest, root):
    """Problems ('changed <path>' / 'missing <path>') of root's files against the manifest."""
    problems = []
    for line in Path(manifest).read_text().splitlines():
        digest, rel = line.split("  ", 1)
        path = Path(root) / rel
        if not path.exists():
            problems.append(f"missing {rel}")
        elif sha256(path) != digest:
            problems.append(f"changed {rel}")
    return problems


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--session", type=int, required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args(argv)
    results, target = Path(args.results), Path(args.target)
    manifest = manifest_file(results, args.session)

    if not args.verify_only:
        if manifest.exists():
            bad = verify(manifest, results)
            if bad:
                print("results/ no longer matches the session manifest:", *bad, sep="\n  ")
                return 1
        else:
            write_manifest(results, args.session)
            print(f"wrote {manifest} ({len(manifest.read_text().splitlines())} logs)")
        target.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-a", f"{results}/", f"{target}/"], check=True)

    if not manifest.exists():
        sys.exit(f"no manifest at {manifest}; run without --verify-only first")
    bad = verify(manifest, target)
    print(f"{target}: " + ("all logs match" if not bad else "\n  ".join(["MISMATCH"] + bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
