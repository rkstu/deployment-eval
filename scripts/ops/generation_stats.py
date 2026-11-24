"""Post-pass: fetch OpenRouter's per-generation record for every call in the logs.

Usage (repo root, key loaded):
    compl-ai/.venv/bin/python scripts/ops/generation_stats.py [--session S] [--rps 10] [--workers 8]

`GET /api/v1/generation?id=gen-...` is the only per-call source of `upstream_id` (the
provider's own generation id), native token counts and the billed provider. Targets
and judges both. Everything goes to results/.generation_stats/:
    ids.jsonl          one row per call found: id, log, sample, epoch, model, role
    scanned.json       logs already scanned, by size and mtime (changed logs are rescanned)
    generations.jsonl  one row per fetched id: {"id", "data"}; ids already here are never refetched
Stop it any time; rerunning resumes. Ids the API doesn't know yet (404) are retried next run.
"""

import argparse
import json
import sys
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ops import RESULTS, api_get, api_key, append_jsonl, call_response, model_calls, read_jsonl, read_log  # noqa: E402


def collect(results, cache, session="*"):
    """Scan new or changed logs for generation ids. Returns how many id rows were added."""
    cache = Path(cache)
    scanned_file = cache / "scanned.json"
    scanned = json.loads(scanned_file.read_text()) if scanned_file.exists() else {}
    added = 0
    try:
        for path in sorted(Path(results).glob(f"*/*/*/session-{session}/*.eval")):
            st = path.stat()
            if scanned.get(str(path)) == [st.st_size, st.st_mtime]:
                continue
            log = read_log(path)
            if log is None:
                continue
            for s, ev in model_calls(log):
                gid = call_response(ev).get("id")
                if isinstance(gid, str) and gid.startswith("gen-"):
                    append_jsonl(cache / "ids.jsonl", {
                        "id": gid, "log": str(path), "sample_id": s.id, "epoch": s.epoch, "model": ev.model,
                        "role": "target" if ev.model == log.eval.model else "judge"})
                    added += 1
            scanned[str(path)] = [st.st_size, st.st_mtime]
    finally:  # a rescanned log may repeat ids in ids.jsonl; fetch() dedupes
        cache.mkdir(parents=True, exist_ok=True)
        scanned_file.write_text(json.dumps(scanned))
    return added


def fetch(cache, key, get=api_get, rps=10, workers=8, tries=4, backoff=5):
    """Fetch every collected id not yet in generations.jsonl. Returns (fetched, failed)."""
    cache = Path(cache)
    have = {r["id"] for r in read_jsonl(cache / "generations.jsonl")}
    todo = sorted({r["id"] for r in read_jsonl(cache / "ids.jsonl")} - have)
    lock, next_slot = threading.Lock(), [0.0]

    def throttle():
        with lock:
            now = time.monotonic()
            wait = next_slot[0] - now
            next_slot[0] = max(now, next_slot[0]) + 1 / rps
        if wait > 0:
            time.sleep(wait)

    def one(gid):
        for attempt in range(tries):
            throttle()
            try:
                return gid, get(f"/generation?id={gid}", key)["data"]
            except urllib.error.HTTPError as e:
                if e.code != 429 and e.code < 500:
                    return gid, None   # 404: not known yet; retried on the next run
            except Exception:
                pass                   # timeout, network: back off and retry
            time.sleep(backoff * 2 ** attempt)
        return gid, None

    fetched = failed = 0
    with ThreadPoolExecutor(workers) as pool:
        for fut in as_completed([pool.submit(one, g) for g in todo]):
            gid, data = fut.result()
            if data is None:
                failed += 1
            else:
                append_jsonl(cache / "generations.jsonl", {"id": gid, "data": data})
                fetched += 1
    return fetched, failed


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--session", default="*")
    p.add_argument("--rps", type=float, default=10)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--collect-only", action="store_true")
    args = p.parse_args(argv)
    cache = Path(args.results) / ".generation_stats"
    print(f"{collect(args.results, cache, args.session)} new call ids")
    if not args.collect_only:
        fetched, failed = fetch(cache, api_key(), rps=args.rps, workers=args.workers)
        print(f"fetched {fetched}, failed {failed} (rerun to retry)")


if __name__ == "__main__":
    sys.exit(main())
