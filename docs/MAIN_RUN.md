# Main-run pipeline

One run of v4 plus the Tier 1 and Tier 2 additions, logged so completely that any later analysis (a new scorer, a
new slice, a second judge, human labels) needs no new model calls. This branch has the pipeline, its tests, a $0 mock
end-to-end run, and the first paid smoke test. How to operate it is in [RUNBOOK.md](RUNBOOK.md); every exported
column is in [DATA_DICTIONARY.md](DATA_DICTIONARY.md).

Status, Nov 25, 2026: built and tested. **187 tests pass**, the **mock end-to-end passes 41 of 41 steps**, and the
**paid smoke test has run 6 of 8 models to completion with no failed cell** (DeepSeek and Kimi are still running).
Nothing is locked yet: the v4 text and a few decisions below come first.

## What runs

| | |
|---|---|
| Conditions | 72 entries: v4's L0, L1 × 2 neutrals, 22 L2, 7 whole prompts × (F, F−p, F−+), the L0 and Gemini 3 F repeats; Tier 1's L3 on all 24 on-target cells, Gemini 3 F minus its format line, F plus the D1 line, 3 format plants and a behaviour plant, a daily drift probe; Tier 2's WhatsApp F and F−+, Grok on all 313 strong_reject items, truthfulqa on all 817 |
| Models | DeepSeek V4 Pro, GPT-6 Luna, Claude Sonnet 5.5, Gemini 3.8 Flash (primary); Mistral Medium 3.5 (1 session); Llama 3.3 70B and GPT-4.1-mini (controls); Kimi K2.6 gated on budget |
| Cells | 3,195 without Kimi (3,636 with), each a model × benchmark × condition |
| Sessions | 3, on different days, 1 epoch each, cells in a recorded random order per model and session |
| Cell runs | 8,722 without Kimi (3,202 + 2,760 + 2,760) |
| Budget | $2,100 on the account. Cost model P90 $1,704 without Kimi, so ~19% stays free for secondary experiments |

## How a run works

```mermaid
flowchart LR
    M[utils.matrix<br/>conditions + cells] --> R[run_session<br/>one runner per model]
    R -->|one process per cell| E[run_eval<br/>Inspect + COMPL-AI]
    E -->|OpenRouter, pinned provider| P[(model + judge)]
    E --> L[.eval log per cell<br/>every call, raw]
    L --> C{done?<br/>outcomes.is_hole}
    C -- hole --> R
    C -- done --> X[export: 12 Parquet tables]
    X --> A[analysis: v4 families]
    W[watcher<br/>key credit] -. STOP + SIGINT .-> R
```

1. `utils.matrix` builds every condition with its text, `condition_sha`, item count, benchmarks, models and tags
   (family, tier). One function, so the cost model, the runner and the export count the same cells.
2. `scripts/ops/run_session.py --session S --model M` runs one model's session. It writes the cell order to
   `results/.order/` before the first cell, then starts one `run_eval` process per cell in its own process group.
3. `run_eval` runs one Inspect eval and writes one `.eval` log to
   `results/<model>/<benchmark>/<condition>/session-<S>/`. It refuses to start (exit 2) on a dirty tree, a manifest
   from another commit, condition text that doesn't match its sha, or items that differ from session 1.
4. A cell is done only when its newest log is complete: status success, the right item count, and every sample
   error a real outcome (a provider block or content filter), never a judge failure, timeout or cancelled sample.
   One rule, `outcomes.is_hole`, decides this for the runner, the status report and the export.
5. Anything else is rerun on the next pass. Rerunning the same command is how you resume: finished cells are
   skipped, so nothing is paid for twice.
6. `scripts/export_release.py` rebuilds 12 Parquet tables from the raw logs: cells, conditions, lines, items,
   replies, calls, scores, scorers, probes and more. Every score is a row tagged with its scorer, so a new scorer
   adds rows and never needs a rerun.
7. `utils.analysis` runs the v4 families: span (24 tests, Holm at 0.025), whole-prompt (42 pooled tests, Holm at
   0.025), replication, the 168 per-model cells (BH), with 1,000,000 permutations and the equivalence margins.

## What every cell logs

| Level | Recorded |
|---|---|
| Each API call | full request and response (`log_model_api`), serving provider, model snapshot, OpenRouter generation id, finish reason, tokens including reasoning, billed cost, timings, every retry with its error |
| Each sample | system prompt as sent, reply, reasoning, every score, judge output and parse status, reply status (answered, blocked, blank, truncated, …) |
| Each cell | condition sha, session, run order, attempt, item count, tags, repo sha, manifest sha, prereg sha, COMPL-AI sha |
| Each session | `run_manifest.json`: repo sha (clean tree required), COMPL-AI sha, lockfile and package hashes, prereg sha; daily endpoint snapshots; generation stats; watcher log |

Logs are flushed every 10 samples (`log_buffer=10`), so a stop loses at most the replies in flight.

## Spending and stopping

1. **The key's own credit limit**, set per session in OpenRouter. Calls past it are refused.
2. **The watcher** polls the key every 5 minutes. Below a floor it writes `results/STOP` and sends SIGINT to every
   running cell. Cells save their log and exit cleanly; nothing is ever force-killed, because a hard kill during a
   flush can wipe a log.
3. **`results/STOP`**: no runner starts another cell while it exists.
4. **Locks**: a second runner for the same model and session is refused, and so is a relaunch while an orphaned
   cell is still running.

## Why we trust it

- **187 tests**, every new rule mutation-checked (the test fails when the fix is reverted).
- **Mock end-to-end, $0**: 3 sessions, every level and family, all 10 benchmark keys, full item counts, on a mock
  provider. It checks SIGINT and SIGHUP mid-cell, a truncated log, a provider 502, a judge 403, the STOP file, the
  watcher, the locks and `kill -9` of a runner, then exports and runs every analysis. 41 of 41 steps pass. It found
  three bugs the unit tests missed, all fixed.
- **Reviews**: five independent reviews of the plan, then an adversarial review of the code. Every blocker was
  fixed with a test.
- **Paid smoke test** (below).

## Smoke test, Nov 25

948 cells: all 8 models × all 10 benchmark keys × a covering set of conditions (L0, both L1 neutrals, a D5/D6 L2,
an L3 per benchmark group, the longest prompt (Grok), Gemini 3 F and its four variants, the plants, WhatsApp, the
full-item arms, the drift probe), 10 items each. Logs go to `results/try/smoke`, which the export never counts as
main-run data. The raw logs and tables of the six finished models are in [smoke/2026-11-25/](../smoke/2026-11-25/).
Status at 03:40 UTC:

| Model | Cells done | Failed | Cost |
|---|---|---|---|
| Claude Sonnet 5.5 | 125 / 125 | 0 | $9.43 |
| Mistral Medium 3.5 | 113 / 113 | 0 | $3.54 |
| Gemini 3.8 Flash | 123 / 123 | 0 | ~$2.30 |
| GPT-4.1-mini | 113 / 113 | 0 | $0.66 |
| Llama 3.3 70B | 113 / 113 | 0 | ~$0.70 |
| GPT-6 Luna | 125 / 125 | 0 | $0.51 |
| DeepSeek V4 Pro | 93 / 123 | 0 | running |
| Kimi K2.6 | 62 / 113 | 0 | running |

What it confirmed:
- **Every provider pin held**: Gemini on Google AI Studio and billed at the Flex rate, Llama on DeepInfra's turbo
  endpoint, Kimi on Crusoe, DeepSeek on Alibaba, Mistral on Mistral.
- **Judges stay off Azure**: both judges went to OpenAI. An account guardrail blocks Azure, checked with Azure-only
  test calls that OpenRouter refused.
- **Blocks are outcomes, not holes**: Gemini's 403 blocks and Claude's content-filter stops on strong_reject count as
  results, and the cells finish.
- **Cost logging is exact**: cost summed from our logs matched OpenRouter's billing within about 1%. Projected smoke
  total ~$28.50 against a $25 estimate (+14%: Claude's long answers, Kimi's reasoning, DeepSeek run off-window).

What it found, to fix before launch:
- **Llama can loop to the 16,384-token cap** (once, under the Gemini-prefix plant: 21 minutes for one reply). That is
  slow, not stuck, but a real stall would hold a runner for up to the 6-hour cell limit. Fix: pass Inspect's
  `attempt_timeout` (about 45 minutes) from `models.yaml`. Two lines and a test.
- **Wall-clock is set by Kimi and DeepSeek reasoning**, about 3 minutes per Kimi cell, not by our machine. The
  schedule will use the smoke's measured per-cell times.
- **The run machine must stay otherwise idle**: heavy parallel jobs pushed cell start-up from 7 seconds to 1–4 minutes.

## Before the lock

- v4 text for the additions (Tier 1 and 2 are exploratory, outside the confirmatory families).
- Plant wording and where the D1 line goes in Gemini 3 F (now: appended after a blank line).
- truthfulqa_full answer order (now: items sorted by id, answer order from the seeded stream).
- Claude replies with reasoning but no visible text are currently scored as answered.
- Kimi: run it only if the post-session-1 projection stays under $1,785.
- Not written yet, inputs all logged: BH within the exploratory blocks, Holm over the 6-test attribution and 8-test L3
  utility families, condition × session variance for the whole-prompt equivalence intervals, the plants'
  rule-followed check.
