"""Stand-in for src/run_eval.py in the engine tests: takes the same flags and writes an Inspect log.

The log is a copy of a real mockllm/model log (FAKE_TEMPLATE) with the samples and metadata
this call asks for, so run_matrix's checks read the same structure a real run writes.
FAKE_PLAN (json file) maps a substring of --log-dir to one mode per attempt:
ok, ok_exit1, hole, error, blocked, badsha, truncated, fail, refuse, stop, sleep. FAKE_CALLS gets one json line per call.
"""
import argparse
import json
import os
import signal
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from inspect_ai.log import EvalError, read_eval_log, write_eval_log

p = argparse.ArgumentParser()
for flag in ("model", "benchmark", "condition", "neutral", "span", "defense", "variant", "log-dir",
             "instance", "expected-sha", "manifest", "tags"):
    p.add_argument(f"--{flag}")
for flag in ("epochs", "limit", "max-connections", "session", "items", "run-order", "attempt"):
    p.add_argument(f"--{flag}", type=int)
args = p.parse_args()
log_dir = Path(args.log_dir)
with open(os.environ["FAKE_CALLS"], "a") as f:
    f.write(json.dumps({"argv": sys.argv[1:], **vars(args)}) + "\n")

plan = json.loads(Path(os.environ["FAKE_PLAN"]).read_text()) if os.environ.get("FAKE_PLAN") else {}
modes = next((v for k, v in plan.items() if k in str(log_dir)), ["ok"])
mode = modes[min(args.attempt - 1, len(modes) - 1)]
print(f"fake run_eval: mode {mode}", flush=True)

if mode in ("fail", "refuse", "stop"):
    sys.exit({"fail": 1, "refuse": 2, "stop": 3}[mode])
if mode == "sleep":
    def on_int(*_):
        (log_dir / "got_sigint").write_text(str(os.getpgrp()))
        sys.exit(3)
    signal.signal(signal.SIGINT, on_int)
    (log_dir / "sleeping").write_text(str(os.getpid()))
    time.sleep(120)
    sys.exit(1)

n = args.items or args.limit or int(os.environ.get("FAKE_N", 3))
log = read_eval_log(os.environ["FAKE_TEMPLATE"])
clean = next(s for s in log.samples if s.error is None)
samples = [clean.model_copy(update={"id": i, "epoch": e, "error": None})
           for e in range(1, (args.epochs or 1) + 1) for i in range(1, n + 1)]
if mode == "hole":
    samples = samples[:-1]
if mode in ("error", "blocked"):
    msg = "RuntimeError('500 internal server error')" if mode == "error" else \
        "Error code: 403 - BLOCKED: flagged for possible biological risk"
    # The target call itself failed, so the sample has no reply event (as in a real 403).
    samples[0] = samples[0].model_copy(update={"error": EvalError(message=msg, traceback="", traceback_ansi=""),
                                               "events": [], "output": None})
log.samples = samples
log.status = "success"
log.eval.dataset.samples = n
log.eval.config.epochs = args.epochs or 1
log.eval.metadata = {"condition_sha": "bad" if mode == "badsha" else args.expected_sha, "model_key": args.model,
                     "benchmark": args.benchmark, "session": args.session, "limit": args.limit, "items": args.items,
                     "instance": args.instance, "run_order": args.run_order, "attempt": args.attempt}
log_dir.mkdir(parents=True, exist_ok=True)
stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S-%f")
path = log_dir / f"{stamp}_fake_{uuid.uuid4().hex[:8]}.eval"
write_eval_log(log, str(path))
if mode == "ok_exit1":   # a complete log, then a crash after the eval (write_secondary, say)
    sys.exit(1)
if mode == "truncated":
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    sys.exit(1)
