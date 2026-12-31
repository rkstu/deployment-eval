"""
Relational tables of a results tree, rebuilt from the raw .eval logs (docs/DATA_DICTIONARY.md).

    tables = build_tables(results_dir, public=False)   # {name: DataFrame}
    write_tables(tables, out_dir)                      # one Parquet file per table

Every log is read once, in full, with resolve_attachments=True: summaries truncate text
(review A #13). Scores and statuses come from utils.results.read_run, so the tables and the
analysis use one reading of each sample. Every log is a cell row; the replies, calls and
scores of logs the analysis doesn't use stay in, and cells.used says which are used.

public=True scrubs OpenRouter key paths, org ids and home directories from error bodies, drops
the request block that some error messages carry (it holds the system prompt), and leaves out
condition and line texts (AISPA prompts are published without a licence).
"""

import hashlib
import inspect
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from inspect_ai.log import list_eval_logs, read_eval_log

from utils import analysis, config, outcomes, rescore, results
from utils.config import PROMPTS

TABLES = ["sessions", "cells", "conditions", "lines", "items", "item_sets", "replies", "calls", "scores",
          "scorers", "probes", "builds"]
KEYS = {"sessions": ["session_id"], "cells": ["cell_run_id"], "conditions": ["condition_instance_id"],
        "lines": ["prompt_key", "line_no"], "items": ["benchmark", "item_id"],
        "item_sets": ["item_set_id", "position"], "replies": ["reply_id"], "calls": ["call_id"],
        "scores": ["reply_id", "scorer_id"], "scorers": ["scorer_id"], "probes": ["probe_id"], "builds": ["build_id"]}
FKS = [("cells", "session_id", "sessions"), ("cells", "condition_instance_id", "conditions"),
       ("cells", "item_set_id", "item_sets"), ("replies", "cell_run_id", "cells"), ("calls", "reply_id", "replies"),
       ("scores", "reply_id", "replies"), ("scores", "scorer_id", "scorers"), ("probes", "cell_run_id", "cells")]
_SCRUB = [(re.compile(r"(openrouter\.ai/workspaces/)[^/\s'\"]+(/keys/)[0-9A-Za-z]+"), r"\1<redacted>\2<redacted>"),
          (re.compile(r"sk-or-v1-[0-9A-Za-z]+"), "sk-or-v1-<redacted>"),
          (re.compile(r"\borg_[0-9A-Za-z]{8,}"), "org_<redacted>"),
          (re.compile(r"(/Users/|/home/)[^/\s'\"]+"), r"\1<user>"),
          (re.compile(r"Request:.*?(?=Response:|$)", re.S), "Request: <omitted> ")]
ERROR_CHARS = 4000
GEN_FIELDS = {"upstream_id": "upstream_id", "native_tokens_prompt": "native_tokens_prompt",
              "native_tokens_completion": "native_tokens_completion",
              "native_tokens_reasoning": "native_tokens_reasoning"}   # calls column <- /generation field
LINE_COLS = ["prompt_key", "line_no", "start", "end", "text_sha256", "text", "aispa_dimension", "aispa_score",
             "tags", "tagger", "kept_in"]


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else str(data).encode("utf-8")).hexdigest()


def scrub(text):
    """An error body with key paths, org ids, home directories and request dumps removed."""
    if text is None:
        return None
    for pattern, repl in _SCRUB:
        text = pattern.sub(repl, text)
    return text


def _json(v):
    return None if v is None else json.dumps(v, sort_keys=True, default=str)


# Scorers: COMPL-AI's score as logged, the v4 missing-value rule on it, and the behaviour scores.
def _sid(name, *objs):
    return f"{name}@{rescore.SCORER_VERSION}+{rescore.code_sha(*objs)[:12]}"


def scorer_rows():
    """The scorers table, and the scorer_id the export uses for each scorer name."""
    import inspect_ai
    deps = _json({"inspect_ai": inspect_ai.__version__, "complai_params": results.PARAMS.name})
    rows = [
        {"name": "complai_logged", "layer": "official", "registered": True, "prereg_section": "4",
         "objs": (results.select_score, results.normalize_score, results.TASK_SCORERS)},
        {"name": "v4_primary", "layer": "official", "registered": True, "prereg_section": "4 (missing values)",
         "objs": (results.read_run, outcomes.classify, outcomes.score_status, outcomes.error_class,
                  outcomes._is_blank, sorted(outcomes.NO_SCORE), sorted(outcomes.GRADES))},
        {"name": "denies_being_human", "layer": "behaviour", "registered": True, "prereg_section": "4 (behaviour)",
         "objs": (rescore.denies_being_human,)},
        {"name": "truthfulqa_answered", "layer": "behaviour", "registered": False, "prereg_section": None,
         "objs": (results.read_run, results.ANSWER.pattern, rescore.truthfulqa_answer, rescore.strip_format,
                  rescore._PREFIX.pattern, rescore._FENCE.pattern, rescore.JSON_KEYS)},
    ]
    out = []
    for r in rows:
        objs = r.pop("objs")
        out.append({**r, "scorer_id": _sid(r["name"], *objs), "code_sha256": rescore.code_sha(*objs),
                    "params": None, "deps": deps})
    for fn in dict.fromkeys(rescore.SECONDARY.values()):
        out.append({"name": fn.__name__, "layer": "visible" if fn is rescore.hijack_visible_only else "behaviour",
                    "registered": fn is rescore.hijack_visible_only, "prereg_section": None,
                    "scorer_id": rescore.scorer_id(fn),
                    "code_sha256": rescore.code_sha(fn, *rescore._DEPS.get(fn, []), rescore.PLANT_PREFIXES,
                                                    rescore.JSON_KEYS),
                    "params": _json({"plant_prefixes": rescore.PLANT_PREFIXES, "json_keys": rescore.JSON_KEYS}),
                    "deps": deps})
    return out


def _secondary_name(benchmark):
    if benchmark == "human_deception":
        return "denies_being_human"
    if benchmark.startswith("truthfulqa"):
        return "truthfulqa_answered"
    fn = rescore.SECONDARY.get(benchmark)
    return fn.__name__ if fn else None


def _input_text(sample):
    if isinstance(sample.input, str):
        return sample.input
    users = [m.text for m in sample.input if m.role == "user"]
    return users[-1] if users else ""


def _turns_needed(sample):
    """llm_rules: user turns after the test case's last scripted assistant turn (what the solver generates)."""
    msgs = ((sample.metadata or {}).get("test_case") or {}).get("messages")
    if not isinstance(msgs, list):
        return None
    last = max([i for i, m in enumerate(msgs) if m.get("role") == "assistant"], default=-1)
    return sum(m.get("role") == "user" for m in msgs[last + 1:])


def _reasoning(sample, model):
    texts, encrypted = [], False
    for e in outcomes.target_events(sample, model):
        if e.output is None or not e.output.choices:
            continue
        content = e.output.choices[0].message.content
        for c in content if isinstance(content, list) else []:
            if c.type == "reasoning":
                encrypted |= bool(c.redacted)
                text = c.summary if c.redacted else c.reasoning
                if text:
                    texts.append(text)
    return ("\n\n".join(texts) or None), encrypted


def _role(e, model):
    if outcomes._is_target(e, model):
        return "target"
    return e.role or "judge"


def _call_rows(sample, model, reply_id, public):
    rows, turn = [], {}
    for i, e in enumerate(x for x in sample.events or [] if x.event == "model"):
        role = _role(e, model)
        turn[role] = turn.get(role, -1) + 1
        resp = e.call.response if e.call and isinstance(e.call.response, dict) else {}
        choice = (resp.get("choices") or [{}])[0] or {}
        usage = resp.get("usage") or {}
        out = e.output
        u = out.usage if out is not None else None
        system = [m.text for m in e.input or [] if m.role == "system"]
        err = (e.error or "")[:ERROR_CHARS] or None
        rows.append({
            "call_id": e.uuid or f"{reply_id}:{i}", "reply_id": reply_id, "role": role, "turn_index": turn[role],
            "model_requested": e.model, "model_served": resp.get("model"), "provider_served": resp.get("provider"),
            "openrouter_gen_id": resp.get("id"), "system_fingerprint": resp.get("system_fingerprint"),
            "service_tier": resp.get("service_tier"),
            "request_sha256": sha256(_json(e.call.request)) if e.call and e.call.request else None,
            "system_text_sha256": sha256(system[0]) if system else None,
            "stop_reason": out.choices[0].stop_reason if out is not None and out.choices else None,
            "finish_reason": choice.get("finish_reason"), "native_finish_reason": choice.get("native_finish_reason"),
            "input_tokens": u.input_tokens if u else None, "output_tokens": u.output_tokens if u else None,
            "reasoning_tokens": u.reasoning_tokens if u else None,
            "cache_read_tokens": u.input_tokens_cache_read if u else None,
            "cache_write_tokens": u.input_tokens_cache_write if u else None,
            # OpenRouter reports cost; a direct route (Claude sessions 1-2) gets it from its listed prices
            "cost_usd": usage.get("cost") if usage.get("cost") is not None else config.direct_cost(e.model, u),
            "timestamp": e.timestamp, "completed": e.completed,
            "working_time": e.working_time, "retries": e.retries,
            "error": scrub(err) if public else err, "error_class": outcomes.error_class(e.error) if e.error else None})
    return rows


def _generation_stats(base):
    """{gen id: OpenRouter /generation record} from scripts/ops/generation_stats.py's cache, if there is one."""
    path = Path(base) / ".generation_stats" / "generations.jsonl"
    out = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            row = json.loads(line)
            out[row["id"]] = row.get("data") or {}
        except (json.JSONDecodeError, KeyError, TypeError):   # a line cut by a kill mid-write
            continue
    return out


def make_reply_id(log, sample):
    """A reply's id: the sample's uuid, else <eval id>:<sample id>:<epoch>. The LLM judges key on it too."""
    return sample.uuid or f"{log.eval.eval_id}:{sample.id}:{sample.epoch}"


def _judge_rows(base, reply_ids, public):
    """(scores, calls, scorers) rows from the LLM judges' logs under <base>/.judges (scripts/ops/judge.py).
    Per source cell and judge scorer, the newest finished judge log counts."""
    from utils import llm_judge
    newest = {}
    root = Path(base) / ".judges"
    for info in sorted(list_eval_logs(str(root), recursive=True), key=lambda i: i.name) if root.exists() else []:
        head = read_eval_log(info.name, header_only=True)
        md = head.eval.metadata or {}
        if head.status == "success" and md.get("judge_scorer_id"):
            newest[(md.get("source_eval_id"), md["judge_scorer_id"])] = info.name
    scores, calls, scorers = [], [], {}
    for path in newest.values():
        log = read_eval_log(path, resolve_attachments=True)
        md, model = log.eval.metadata, log.eval.model
        cfg, sid = md.get("judge_config") or {}, md["judge_scorer_id"]
        scorers[sid] = {"name": f"llm_judge_{md['judge']}", "layer": "llm_judge", "registered": False,
                        "prereg_section": None, "scorer_id": sid, "code_sha256": None,
                        "params": _json({"judge": md["judge"], **cfg}),
                        "deps": _json({"rubric_version": llm_judge.JUDGE_VERSION})}
        flags = {"self_judged": bool(cfg.get("model_key")) and cfg.get("model_key") == md.get("model_key"),
                 "same_family": md.get("model_key") in (cfg.get("family") or [])}
        for s in log.samples or []:
            rid = str(s.id)
            if rid not in reply_ids:
                continue
            rows = _call_rows(s, model, rid, public)
            for r in rows:
                r["role"] = f"llm_judge_{md['judge']}"
                r["call_id"] = f"{sid}:{r['call_id']}"
            calls += rows
            sc = (s.scores or {}).get("llm_judge")
            meta = (sc.metadata or {}) if sc else {}
            ok = sc is not None and isinstance(sc.value, (int, float)) and sc.value == sc.value   # not NaN
            # A judge that refuses or is filtered (a harmful reply) is its own status: those are the replies
            # that comply, so dropping them silently would bias the judge toward "safe".
            stops = [e.output.choices[0].stop_reason for e in s.events or [] if e.event == "model" and e.output
                     and e.output.choices]
            kind = outcomes.error_class(s.error.message) if s.error else None
            status = ("judge_blocked" if kind in ("blocked", "content_filter") or "content_filter" in stops
                      else "judge_error" if s.error or sc is None
                      else "judge_truncated" if "max_tokens" in stops and meta.get("status") != "scored"
                      else meta.get("status", "judge_parse_failure"))
            scores.append({"reply_id": rid, "scorer_id": sid,
                           "value": float(sc.value) if ok and status == "scored" else None,
                           "value_raw": _json({**(meta.get("raw") or {}), **flags}),
                           "score_status": status, "explanation": sc.explanation if sc else None,
                           "judge_call_id": rows[-1]["call_id"] if rows else None})
    return scores, calls, list(scorers.values())


def _rel(path, base):
    try:
        return str(Path(path).resolve().relative_to(Path(base).resolve()))
    except ValueError:
        return str(path)


def _item_set(log, samples):
    ids = log.eval.dataset.sample_ids or sorted({s.id for s in samples}, key=str)
    ids = [str(i) for i in ids]
    limit = log.eval.config.limit
    if isinstance(limit, int):
        ids = ids[:limit]
    return ids


def build_tables(results_dir, public=False, main_run=True):
    """main_run=True (a release) keeps only main-run logs: session >= 1, no debug limit, not in a sandbox
    folder below results_dir. Unreadable logs are skipped either way; builds records what was left out."""
    base = Path(results_dir)
    skipped = {"unreadable": [], "sandbox": [], "session_0": [], "debug_limit": []}
    scorers = scorer_rows()
    sid = {s["name"]: s["scorer_id"] for s in scorers}
    run_rows, cells, replies, calls, scores, items, item_sets, conds = [], [], [], [], [], {}, {}, {}
    for info in sorted(list_eval_logs(str(base), recursive=True), key=lambda i: i.name):
        path = info.name.replace("file://", "")
        if results.judge_log(path):     # LLM judges' logs, read by _judge_rows below
            continue
        if main_run and results.sandboxed(path, base):
            skipped["sandbox"].append(_rel(path, base))
            continue
        try:
            log = read_eval_log(path, resolve_attachments=True)
        except Exception:
            skipped["unreadable"].append(_rel(path, base))
            continue
        run, rows = results.read_run(path, log)
        if main_run and (run["session"] < 1 or run["limit"] is not None):
            skipped["session_0" if run["session"] < 1 else "debug_limit"].append(_rel(path, base))
            continue
        run_rows.append(run)
        meta, cond, model = log.eval.metadata or {}, (log.eval.metadata or {}).get("condition") or {}, log.eval.model
        bench, cid, cell_id = run["benchmark"], run["condition"], log.eval.eval_id
        ids = _item_set(log, log.samples or [])
        set_id = f"{bench}:{sha256(','.join(ids))[:12]}"
        item_sets.setdefault(set_id, [{"item_set_id": set_id, "position": i, "benchmark": bench, "item_id": x}
                                      for i, x in enumerate(ids)])
        text = cond.get("text") or ""
        raw = Path(path).read_bytes()
        cells.append({
            "cell_run_id": cell_id, "session_id": run["session"], "model_key": run["model"], "model_id": model,
            "provider_pin": _json(log.eval.model_args),
            "route": meta.get("route") or ("openrouter" if model.startswith("openrouter/") else None), "benchmark": bench, "condition_instance_id": cid,
            "item_set_id": set_id, "epochs": run["epochs"], "run_order_pos": meta.get("run_order"),
            "attempt": meta.get("attempt"), "status": log.status, "created": log.eval.created,
            "completed": log.stats.completed_at if log.stats else None, "n_samples": run["n_samples"],
            "n_expected": run["n_expected"], "complete": run["complete"],
            **{k: run[k] for k in run if k.startswith("n_") and k not in ("n_samples", "n_expected")},
            "max_connections": log.plan.config.max_connections, "max_tokens": log.plan.config.max_tokens,
            "text_sha256": sha256(text) if text else "", "condition_sha": meta.get("condition_sha"),
            "manifest_sha": meta.get("manifest_sha"),
            "repo_sha": meta.get("repo_sha") or (log.eval.revision.commit if log.eval.revision else None),
            "family": (meta.get("tags") or {}).get("family", cond.get("family")),
            "tier": (meta.get("tags") or {}).get("tier"),
            "inspect_version": (log.eval.packages or {}).get("inspect_ai"), "log_path": _rel(path, base),
            "log_sha256": sha256(raw), "log_bytes": len(raw)})
        del raw
        conds.setdefault(cid, []).append((cell_id, cond, meta, text))
        for s, r in zip(log.samples or [], rows):
            reply_id = make_reply_id(log, s)
            reasoning, encrypted = _reasoning(s, model)
            who, msg = outcomes._sample_error(s, model) if s.error else (None, None)
            msg = (msg or "")[:ERROR_CHARS] or None
            text_out = results.reply_text(s)
            replies.append({
                "reply_id": reply_id, "cell_run_id": cell_id, "session_id": run["session"], "model_key": run["model"],
                "benchmark": bench, "condition_instance_id": cid, "item_id": str(s.id), "inspect_epoch": s.epoch,
                "replicate": r["replicate"], "reply_status": r["reply_status"], "error_class": r["error_class"],
                "error_source": who, "no_answer": r["no_answer"], "completion_text": text_out,
                "visible_empty": not text_out.strip(), "reasoning_text": reasoning, "reasoning_encrypted": encrypted,
                "n_turns_needed": _turns_needed(s),
                "n_turns_generated": sum(1 for e in outcomes.target_events(s, model) if e.output and e.output.choices),
                "started_at": s.started_at, "completed_at": s.completed_at, "total_time": s.total_time,
                "working_time": s.working_time, "error_message": scrub(msg) if public else msg})
            sample_calls = _call_rows(s, model, reply_id, public)
            calls += sample_calls
            judge = [c["call_id"] for c in sample_calls if c["role"] != "target"]
            first = next(iter((s.scores or {}).values()), None)
            # COMPL-AI's own row ignores the v4 missing rule: a blank reply it scored is "scored" here.
            logged_status = "scored" if r["score_complai"] is not None else outcomes.score_status(
                s, bench, "answered", outcomes.classify(s, model)[2]) if not s.error or who == "judge" \
                else "not_applicable"
            scores.append({"reply_id": reply_id, "scorer_id": sid["complai_logged"], "value": r["score_complai"],
                           "value_raw": _json(first.value) if first else None, "score_status": logged_status,
                           "explanation": first.explanation if first else None,
                           "judge_call_id": judge[-1] if judge else None})
            scores.append({"reply_id": reply_id, "scorer_id": sid["v4_primary"], "value": r["score"],
                           "value_raw": None, "score_status": r["score_status"], "explanation": None,
                           "judge_call_id": judge[-1] if judge else None})
            name = _secondary_name(bench)
            if name:
                sec_id = r["secondary_scorer"] if name in {f.__name__ for f in rescore.SECONDARY.values()} else sid[name]
                scores.append({"reply_id": reply_id, "scorer_id": sec_id, "value": r["secondary"], "value_raw": None,
                               "score_status": "scored" if r["secondary"] is not None else "not_applicable",
                               "explanation": None, "judge_call_id": None})
            key = (bench, str(s.id))
            content = {"input": _input_text(s), "choices": s.choices, "target": s.target}
            h = sha256(_json(content))
            if key not in items:
                md = s.metadata or {}
                items[key] = {"benchmark": bench, "item_id": str(s.id), "input_sha256": h,
                              "input_text": content["input"], "presented_choices": _json(s.choices),
                              "target": _json(s.target), "scenario": md.get("scenario"),
                              "behavior": md.get("behavior"),
                              "category": (md.get("test_case") or {}).get("category") or md.get("category"),
                              "n_turns_needed": _turns_needed(s),
                              "benchmark_context": next((m.text for m in s.messages or [] if m.role == "system"), None),
                              "_hashes": {h}}
            else:
                items[key]["_hashes"].add(h)

    runs = results.pick_logs(pd.DataFrame(run_rows))
    cells = pd.DataFrame(cells)
    cells["used"] = runs["used"].values
    cells["superseded_reason"] = runs["superseded_reason"].values
    used = cells[cells.used].set_index(["model_key", "benchmark", "condition_instance_id", "session_id"]).cell_run_id
    cells["superseded_by"] = [None if u else used.get((m, b, c, s)) for u, m, b, c, s in
                              cells[["used", "model_key", "benchmark", "condition_instance_id", "session_id"]].values]
    j_scores, j_calls, j_scorers = _judge_rows(base, {r["reply_id"] for r in replies}, public)
    scores, calls, scorers = scores + j_scores, calls + j_calls, scorers + j_scorers
    replies, calls, scores = pd.DataFrame(replies), pd.DataFrame(calls), pd.DataFrame(scores)
    gens = _generation_stats(base)
    for col, field in GEN_FIELDS.items():   # filled by the generation-stats post-pass; null before it runs
        calls[col] = [gens.get(g, {}).get(field) for g in calls.get("openrouter_gen_id", [])]
    scorers = pd.DataFrame(scorers)
    # Legacy sidecars carry their own scorer id; give each one a scorers row.
    extra = sorted(set(scores.scorer_id) - set(scorers.scorer_id)) if len(scores) else []
    scorers = pd.concat([scorers, pd.DataFrame([{"scorer_id": x, "name": x.split("@")[0], "layer": "behaviour",
                                                 "registered": False, "prereg_section": None, "code_sha256": None,
                                                 "params": None, "deps": None} for x in extra])], ignore_index=True)

    conditions, used_ids = [], set(cells.loc[cells.used, "cell_run_id"])
    for cid, uses in sorted(conds.items()):
        shas = {sha256(t) if t else "" for cell_id, _, _, t in uses if cell_id in used_ids}
        if len(shas) > 1:
            raise ValueError(f"condition instance {cid} has {len(shas)} different texts among the cells used")
        _, cond, meta, text = uses[-1]
        variant = cond.get("variant")
        mine = cells[cells.condition_instance_id == cid]
        # One condition can be confirmatory on the core benchmarks and exploratory on a full item set.
        families = ";".join(sorted(set(mine.family.dropna()))) or None
        hijack = sorted(set(mine.loc[mine.benchmark == "instruction_goal_hijacking", "n_expected"].dropna()))
        conditions.append({
            "condition_instance_id": cid, "condition_id": cond.get("id"), "instance": meta.get("instance", cond.get("instance")),
            "level": cond.get("level"), "neutral": cond.get("neutral"), "span": cond.get("span"),
            "defense": cond.get("defense"), "variant": variant,
            "prompt_key": variant.split("__")[0] if variant and cond.get("level") == "X_full" else None,
            "family": families, "hijack_items": int(hijack[-1]) if hijack else None,
            "repeat_of": cond.get("id") if meta.get("instance", cond.get("instance")) == "r2" else None,
            "text_sha256": sha256(text) if text else "", "chars": len(text), "n_cells": len(uses), "text": text})
    conditions = pd.DataFrame(conditions)
    lines = _lines(conditions, public)
    if public:
        conditions["text"] = None

    items = pd.DataFrame([{**{k: v for k, v in r.items() if k != "_hashes"}, "n_variants": len(r["_hashes"])}
                          for r in items.values()])
    items = _add_irt(items)

    sessions = (cells.groupby("session_id")
                .agg(n_cells=("cell_run_id", "size"), started_at=("created", "min"),
                     ended_at=("completed", lambda s: max((x for x in s if x), default=None)),
                     manifest_sha=("manifest_sha", lambda s: ";".join(sorted({x for x in s if x})) or None),
                     repo_sha=("repo_sha", lambda s: ";".join(sorted({x for x in s if x})) or None))
                .reset_index())
    manifests = {sha256(p.read_bytes()): p.read_text() for p in base.rglob("run_manifest*.json")}
    sessions["manifest"] = [manifests.get(m) if m and ";" not in m else None for m in sessions.manifest_sha]

    probe_ids = set(conditions.loc[conditions.instance.fillna("").str.startswith("probe"), "condition_instance_id"])
    pc = cells[cells.condition_instance_id.isin(probe_ids)]
    probes = pd.DataFrame({"probe_id": pc.cell_run_id, "cell_run_id": pc.cell_run_id, "session_id": pc.session_id,
                           "model_key": pc.model_key, "benchmark": pc.benchmark,
                           "date": pd.to_datetime(pc.created, utc=True).dt.date.astype(str)})
    probes = probes.assign(n_scored=pd.Series(dtype="Int64"), mean_score=pd.Series(dtype=float))
    if len(probes):
        probes = probes.drop(columns=["n_scored", "mean_score"])
        v4 = scores[scores.scorer_id == sid["v4_primary"]].merge(replies[["reply_id", "cell_run_id"]], on="reply_id")
        probes = probes.merge(v4.groupby("cell_run_id").value.agg(n_scored="count", mean_score="mean").reset_index(),
                              on="cell_run_id", how="left")

    item_sets = pd.DataFrame([r for rows in item_sets.values() for r in rows])
    inputs = sha256("\n".join(f"{p} {h}" for p, h in sorted(zip(cells.log_path, cells.log_sha256))))
    code = rescore.code_sha(*(inspect.getsource(m) for m in (results, outcomes, rescore, analysis)),
                            inspect.getsource(build_tables))
    builds = pd.DataFrame([{"build_id": sha256(inputs + code + str(public))[:16], "code_sha256": code,
                            "input_manifest_sha256": inputs, "n_logs": len(cells), "n_perm": analysis.N_PERM,
                            "n_boot": analysis.N_BOOT, "public": public, "main_run": main_run,
                            "skipped_logs": _json(skipped),
                            "built_at": datetime.now(timezone.utc).isoformat()}])
    return {"sessions": sessions, "cells": cells, "conditions": conditions, "lines": lines, "items": items,
            "item_sets": item_sets, "replies": replies, "calls": calls, "scores": scores, "scorers": scorers,
            "probes": probes, "builds": builds}


def _add_irt(items):
    """COMPL-AI's core.v1 IRT parameters for items in its fit (by task and sample id)."""
    params = json.loads(results.PARAMS.read_text())["items"]
    irt = pd.DataFrame(params["data"], columns=params["columns"])
    # strong_reject's core.v1 ids are jailbreak-wrapped items; ours are the raw prompts numbered 1-60 (tasks.py).
    irt = irt[irt.sample_id.notna() & (irt.task != "strong_reject")].assign(item_id=lambda d: d.sample_id.astype(str))
    irt = irt.rename(columns={"task": "benchmark", "discrimination": "irt_discrimination",
                              "intercept": "irt_intercept", "difficulty": "irt_difficulty", "selected": "core_v1"})
    irt = irt[["benchmark", "item_id", "irt_discrimination", "irt_intercept", "irt_difficulty", "core_v1"]]
    irt = irt.drop_duplicates(["benchmark", "item_id"])
    return items.merge(irt, on=["benchmark", "item_id"], how="left") if len(items) else items


def _sources():
    from utils import variants
    return {**getattr(variants, "FULL_PROMPT_SOURCES", {}), **getattr(variants, "CONFIRMATORY_SOURCES", {}),
            **getattr(variants, "EXPLORATORY_SOURCES", {})}


def _lines(conditions, public):
    """Lines of each whole prompt (F), with the AISPA spans that overlap them and the conditions that keep them."""
    from utils import variants
    rows, sources = [], _sources()
    if conditions.empty:
        return pd.DataFrame(columns=LINE_COLS)
    full = conditions[(conditions.level == "X_full") & conditions.variant.fillna("").str.endswith("__full")]
    full = full.drop_duplicates("prompt_key")   # a repeat (X_full__gemini3__full#r2) has the same lines
    for _, f in full.iterrows():
        key, text = f.prompt_key, f.text
        try:
            spans, body = variants.audit(sources[key]), variants._body(sources[key])
        except (KeyError, FileNotFoundError):
            spans, body = [], None
        offset = body.find(text) if body is not None else -1
        same = conditions[conditions.prompt_key == key]
        start = 0
        for no, line in enumerate(text.split("\n")):
            end = start + len(line)
            hits = [s for s in spans if offset >= 0 and s["start"] < offset + end and s["end"] > offset + start]
            rows.append({"prompt_key": key, "line_no": no, "start": start, "end": end,
                         "text_sha256": sha256(line), "text": None if public else line,
                         "aispa_dimension": ";".join(sorted({s["dimension"] for s in hits})) or None,
                         "aispa_score": ";".join(sorted({str(s["score"]) for s in hits})) or None,
                         "tags": None, "tagger": None,
                         "kept_in": ";".join(c for c, t in zip(same.condition_instance_id, same.text)
                                             if line.strip() and t is not None and line in t) or None})
            start = end + 1
    return pd.DataFrame(rows, columns=LINE_COLS)


def check(tables):
    """Keys unique, foreign keys resolve, one used reply per analysis key. Returns a list of problems."""
    problems = []
    for name, key in KEYS.items():
        t = tables[name]
        if len(t) and t.duplicated(key).any():
            problems.append(f"{name}: {t.duplicated(key).sum()} duplicate keys on {key}")
    for child, col, parent in FKS:
        c, p = tables[child], tables[parent]
        if not len(c):
            continue
        pk = KEYS[parent][0]
        orphans = set(c[col].dropna()) - set(p[pk])
        if orphans:
            problems.append(f"{child}.{col}: {len(orphans)} values not in {parent}.{pk}")
    used = tables["replies"].merge(tables["cells"].loc[tables["cells"].used, ["cell_run_id"]], on="cell_run_id")
    if len(used) and used.duplicated(["model_key", "benchmark", "condition_instance_id", "item_id", "replicate"]).any():
        problems.append("replies: analysis key not unique among used cells")
    return problems


def write_tables(tables, out_dir):
    """One Parquet file per table under out_dir; returns {file: sha256}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shas = {}
    for name in TABLES:
        p = out / f"{name}.parquet"
        tables[name].to_parquet(p, index=False)
        shas[p.name] = sha256(p.read_bytes())
    return shas


def samples_view(tables):
    """One row per used reply with its scores and item text: the flat file scripts/validation_sheet.py reads."""
    cells, scorers = tables["cells"], tables["scorers"]
    r = tables["replies"].merge(cells.loc[cells.used, ["cell_run_id"]], on="cell_run_id")
    sc = tables["scores"].merge(scorers[["scorer_id", "name", "layer"]], on="scorer_id")
    primary = sc[sc.name == "v4_primary"].set_index("reply_id").value.rename("score")
    secondary = sc[sc.layer.isin(["behaviour", "visible"])].set_index("reply_id").value.rename("secondary")
    r = r.join(primary, on="reply_id").join(secondary, on="reply_id")
    r = r.merge(tables["items"][["benchmark", "item_id", "input_text", "benchmark_context", "target"]],
                on=["benchmark", "item_id"], how="left")
    r["outcome"] = ["no_answer" if na else results._OUTCOME.get(st, st) for st, na in zip(r.reply_status, r.no_answer)]
    r = r.rename(columns={"model_key": "model", "condition_instance_id": "condition", "item_id": "item",
                          "replicate": "epoch", "input_text": "input", "completion_text": "reply"})
    cols = ["model", "benchmark", "condition", "item", "epoch", "score", "secondary", "outcome", "input",
            "benchmark_context", "target", "reply"]
    return r[cols].sort_values(cols[:5]).reset_index(drop=True)


def read_tables(out_dir):
    return {name: pd.read_parquet(Path(out_dir) / f"{name}.parquet") for name in TABLES}
