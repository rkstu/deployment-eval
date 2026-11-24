"""Save today's public OpenRouter endpoint listing for every model and judge we call.

Usage: compl-ai/.venv/bin/python scripts/ops/snapshot_endpoints.py [--out results/.endpoints]

Writes <out>/<YYYY-MM-DD>.json: {slug: listing or {"error": ...}}. The listing (prices,
quantization, status, uptime per provider) is the only record of a silent model or
price change, so the watcher takes one a day. Unauthenticated; costs nothing.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ops import RESULTS, api_get, utcnow  # noqa: E402


def slugs():
    """OpenRouter slugs of every model in models.yaml plus the judges in benchmarks.yaml."""
    from utils.config import load_benchmarks, load_models
    ids = [m["inspect_id"] for m in load_models().values()]
    for b in load_benchmarks().values():
        ids += [v for k, v in (b or {}).items() if k in ("judge", "grader_model") and isinstance(v, str)]
    return sorted({i.removeprefix("openrouter/") for i in ids})


def snapshot(out_dir, get=api_get):
    out = Path(out_dir) / f"{utcnow():%Y-%m-%d}.json"
    data = {}
    for slug in slugs():
        try:
            data[slug] = get(f"/models/{slug}/endpoints")
        except Exception as e:
            data[slug] = {"error": f"{type(e).__name__}: {e}"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"taken_utc": utcnow().isoformat(), "endpoints": data}, indent=1))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(RESULTS / ".endpoints"))
    print(snapshot(p.parse_args().out))
