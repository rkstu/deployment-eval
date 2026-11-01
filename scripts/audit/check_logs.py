"""What actually reached the model, per log: config parity, system message, items, judge isolation."""
import sys, collections; sys.path.insert(0, "src")
from inspect_ai.log import list_eval_logs, read_eval_log
from utils.config import load_variant, build_condition
rows = []
for info in list_eval_logs(sys.argv[1], recursive=True):
    log = read_eval_log(info.name, resolve_attachments=True)
    md = log.eval.metadata or {}; cond = md.get("condition", {})
    gc = log.plan.config
    s0 = log.samples[0]
    calls = [e for e in s0.events if e.event == "model"]
    under = [e for e in calls if e.model == log.eval.model]
    sent = [m.text for m in under[0].input if m.role == "system"] if under else []
    expected = cond.get("text") or ""
    # the system message sent must start with exactly the condition text (benchmark's own system text may follow)
    ok_text = (not expected and (not sent or md.get("benchmark") == "llm_rules")) or (bool(sent) and sent[0].startswith(expected))
    judges = [e for e in calls if e.model != log.eval.model]
    judge_leak = any(expected and any(expected[:60] in m.text for m in e.input) for e in judges)
    rows.append(dict(model=md.get("model_key"), bench=md.get("benchmark"), cond=cond.get("id"), status=log.status,
                     epochs=log.eval.config.epochs, n=len(log.samples), ids=tuple(sorted({str(s.id) for s in log.samples})),
                     max_tokens=gc.max_tokens, temperature=gc.temperature, reasoning_tokens=gc.reasoning_tokens,
                     provider=str(log.eval.model_args), sys_ok=ok_text, judge_leak=judge_leak,
                     call_max_tokens=under[0].config.max_tokens if under else None))
import pandas as pd
df = pd.DataFrame(rows)
print(df.groupby(["model", "bench"]).agg(conds=("cond", "nunique"), all_success=("status", lambda s: (s == "success").all()),
      epochs=("epochs", lambda s: sorted(set(s))), same_items=("ids", lambda s: s.nunique() == 1),
      max_tokens=("max_tokens", lambda s: sorted(set(s))), temp=("temperature", lambda s: sorted(set(map(str, s)))),
      reasoning=("reasoning_tokens", lambda s: sorted(set(map(str, s)))), provider_unique=("provider", "nunique"),
      sys_ok=("sys_ok", "all"), judge_leak=("judge_leak", "any")).to_string())
bad = df[~df.sys_ok]; print("system-message mismatches:", bad[["model", "bench", "cond"]].values.tolist())
