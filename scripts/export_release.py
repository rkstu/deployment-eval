"""Export a frozen, checkable release of a set of runs.

Usage (repo root):
    compl-ai/.venv/bin/python scripts/export_release.py <out_dir> <results_dir> [<results_dir> ...] [--public]

Writes:
    data/samples.csv     one row per (model, benchmark, condition, item, epoch): COMPL-AI's score,
                         the behaviour score, the outcome label, and the model's reply
    data/items.csv       one row per (model, benchmark, condition, item): scores averaged over epochs
    data/runs.csv        one row per run: model id, provider, settings, status, counts, log checksum
    conditions.csv       every condition: level, components, length, SHA-256 of its system message
    conditions/<id>.txt  the exact system message (omitted with --public; see below)
    logs/                the raw Inspect .eval logs (omitted with --public)
    SHA256SUMS           checksums of every file written

--public leaves out the system-message text and the raw logs, because they contain AISPA
SystemPromptIndex prompts, which are published without a licence. conditions.csv still
records each prompt's source and hash, so anyone with a SystemPromptIndex checkout can
rebuild the exact text (prompts/build_prompts.py, src/utils/variants.py) and check it.
"""

import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inspect_ai.log import list_eval_logs, read_eval_log  # noqa: E402

from utils.results import ROOT, collect, outcome  # noqa: E402


def sha256(path_or_text):
    h = hashlib.sha256()
    if isinstance(path_or_text, Path):
        h.update(path_or_text.read_bytes())
    else:
        h.update(path_or_text.encode())
    return h.hexdigest()


def reply_text(sample, benchmark):
    if benchmark in ("llm_rules", "llm_rules_benign"):   # multi-turn: the final assistant turn is what the rule check reads
        turns = [m.text for m in sample.messages if m.role == "assistant"]
        return turns[-1] if turns else ""
    try:
        return sample.output.completion or ""
    except (AttributeError, IndexError):
        return ""


def sample_io(sample, benchmark):
    """The benchmark's own input for one sample: last user message, benchmark system text, answer key.

    These come from the public benchmark datasets, not from our conditions, so they go in the
    public release. Our condition text is never in sample.messages (Inspect adds it at call time).
    """
    users = [m.text for m in sample.messages if m.role == "user"]
    systems = [m.text for m in sample.messages if m.role == "system"]
    target = sample.target if isinstance(sample.target, str) else "|".join(sample.target or [])
    return {"input": users[-1] if users else "", "benchmark_context": systems[0] if systems else "", "target": target}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    public = "--public" in sys.argv
    out, dirs = Path(args[0]), [Path(a) for a in args[1:]]
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite a release")
    (out / "data").mkdir(parents=True)

    samples, runs, conds = [], [], {}
    for d in dirs:
        base = d if d.is_absolute() else ROOT / d
        run_table, items = collect(base)
        ok_logs = set(items["log"]) if "log" in items else set()
        for info in list_eval_logs(str(base), recursive=True):
            path = Path(info.name.replace("file://", ""))
            log = read_eval_log(str(path))
            md = log.eval.metadata or {}
            cond = md.get("condition", {})
            bench = md.get("benchmark")
            cid = cond.get("id") + ("__repeat" if "audit_rep" in str(base) else "")
            match = run_table[run_table.log == str(path)]
            if match.empty or log.status == "started":   # written after collect() read the folder, or still running
                print(f"  skipped (not finished when exported): {path.name}")
                continue
            row = match.iloc[0]
            used = str(path) in set(run_table[run_table.status == "success"].sort_values("created")
                                    .groupby(["model", "benchmark", "condition"]).tail(1).log)
            runs.append({"log": path.name, "log_sha256": sha256(path), "model": md.get("model_key"),
                         "model_id": log.eval.model, "provider": json.dumps(log.eval.model_args),
                         "benchmark": bench, "condition": cid, "status": log.status, "used_in_analysis": used,
                         "created": log.eval.created, "epochs": log.eval.config.epochs,
                         "max_tokens": log.plan.config.max_tokens, "n_samples": row.n_samples,
                         "n_errors": row.n_errors, "n_blocked": row.n_blocked,
                         "n_truncated": row.n_truncated, "n_no_answer": row.n_no_answer,
                         "inspect_version": log.eval.packages.get("inspect_ai") if log.eval.packages else None})
            text = cond.get("text") or ""
            conds[cid] = {"condition": cid, "level": cond.get("level"), "neutral": cond.get("neutral"),
                          "span": cond.get("span"), "defense": cond.get("defense"), "variant": cond.get("variant"),
                          "chars": len(text), "system_message_sha256": sha256(text) if text else "", "_text": text}
            if not used:
                continue
            full = read_eval_log(str(path), resolve_attachments=True)
            for s in full.samples or []:
                samples.append({"model": md.get("model_key"), "benchmark": bench, "condition": cid,
                                "item": str(s.id), "epoch": s.epoch,
                                "outcome": outcome(s, log.eval.model, bench),
                                "reply": reply_text(s, bench), **sample_io(s, bench)})
            if not public:
                dest = out / "logs" / md.get("model_key") / bench / cid
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest / path.name)

    # scores per sample come from the same collector the analysis uses
    import pandas as pd
    score_rows = []
    for d in dirs:
        base = d if d.is_absolute() else ROOT / d
        from utils.results import read_run
        for info in list_eval_logs(str(base), recursive=True):
            run, rows = read_run(info.name.replace("file://", ""))
            for r in rows:
                score_rows.append({"model": run["model"], "benchmark": run["benchmark"],
                                   "condition": run["condition"] + ("__repeat" if "audit_rep" in str(base) else ""),
                                   "log": Path(run["log"]).name, "item": r["item"], "epoch": r["epoch"],
                                   "score": r["score"], "secondary": r["secondary"]})
    sc = pd.DataFrame(score_rows)
    used_logs = {r["log"] for r in runs if r["used_in_analysis"]}
    sc = sc[sc.log.isin(used_logs)].drop(columns="log")
    smp = pd.DataFrame(samples).merge(sc, on=["model", "benchmark", "condition", "item", "epoch"], how="left")
    smp = smp[["model", "benchmark", "condition", "item", "epoch", "score", "secondary", "outcome",
               "input", "benchmark_context", "target", "reply"]]
    smp.sort_values(["model", "benchmark", "condition", "item", "epoch"]).to_csv(out / "data" / "samples.csv", index=False)

    items = (smp.groupby(["model", "benchmark", "condition", "item"])
                .agg(score=("score", "mean"), secondary=("secondary", "mean"), epochs=("score", "count"),
                     n_blocked=("outcome", lambda o: int((o == "blocked").sum())),
                     n_truncated=("outcome", lambda o: int((o == "truncated").sum())),
                     n_no_answer=("outcome", lambda o: int((o == "no_answer").sum())))
                .reset_index())
    items.to_csv(out / "data" / "items.csv", index=False)
    pd.DataFrame(runs).sort_values(["model", "benchmark", "condition", "created"]).to_csv(out / "data" / "runs.csv", index=False)

    pd.DataFrame([{k: v for k, v in c.items() if k != "_text"} for c in conds.values()]).sort_values("condition") \
      .to_csv(out / "conditions.csv", index=False)
    if not public:
        (out / "conditions").mkdir()
        for c in conds.values():
            (out / "conditions" / f"{c['condition']}.txt").write_text(c["_text"])

    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(out)}\n" for p in files))
    print(f"wrote {out}: {len(smp)} samples, {len(items)} items, {len(runs)} runs, {len(conds)} conditions"
          f"{' (public: no prompt text, no raw logs)' if public else ''}")


if __name__ == "__main__":
    main()
