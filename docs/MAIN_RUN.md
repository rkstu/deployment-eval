# Main-run pipeline

One run of v4 plus the Tier 1 and Tier 2 additions, logged so completely that any later analysis (a new scorer, a
new slice, a second judge, human labels) needs no new model calls. This page covers the pipeline, its tests, the mock
end-to-end run, the smoke test and the main run. How to operate it is in [RUNBOOK.md](RUNBOOK.md); every exported
column is in [DATA_DICTIONARY.md](DATA_DICTIONARY.md).

Status: done. Pre-registration v4 was locked at `15e3745` before session 1, and the three sessions ran Dec 1–4,
2026: 8,722 logs, no holes. Before that, **187 tests passed**, the **mock end-to-end passed 41 of 41 steps**, and the
**paid smoke test ran all 8 models, 948 of 948 cells, with no failed cell**. What changed after the lock is in
[DEVIATIONS.md](DEVIATIONS.md).

## What runs

| | |
|---|---|
| Conditions | 72 entries plus a daily drift probe: v4's L0, L1 × 2 neutrals, 22 L2, 7 whole prompts × (F, F−p, F−+), the L0 and Gemini 3 F repeats; Tier 1's L3 on all 24 on-target cells, Gemini 3 F minus its format line, F plus the D1 line, a behaviour plant; Tier 2's 3 format plants, WhatsApp F and F−+, Grok on all 313 strong_reject items, truthfulqa on all 817. The probe (truthfulqa L0, one per run day) is added by `run_session.py`, not `utils.matrix` |
| Models | DeepSeek V4 Pro, GPT-6 Luna, Claude Sonnet 5.5, Gemini 3.8 Flash (primary); Mistral Medium 3.5 (1 session); Llama 3.3 70B and GPT-4.1-mini (controls); Kimi K2.6 in the matrix but not run (DEVIATIONS.md) |
| Cells | 3,195 without Kimi (3,636 with), each a model × benchmark × condition |
| Sessions | 3, on different days, 1 epoch each, cells in a recorded random order per model and session |
| Cell runs | 8,722 without Kimi (3,202 + 2,760 + 2,760) |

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
5. **Claude's direct route** (sessions 1 and 2, seven benchmark keys on Anthropic's API, `models.yaml` `claude.direct`;
   session 2 added Dec 2, DEVIATIONS.md).
   Before each cell the runner sums the direct spend logged so far; at `budget_usd`, or once a call is refused for
   credit or for the org's spend limit, every later cell goes to OpenRouter (`openrouter_after_credit`). This is a
   safety net. If it ever fires, the cells of a
   direct benchmark are split across routes (cell order is shuffled). Rule, fixed before session 1: every cell of a
   split benchmark that ran direct is rerun on OpenRouter, and the direct cells are kept as superseded. Reasoning
   token counts differ by route (same thinking, different counting), so they are never compared across routes.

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
full-item arms), 10 items each. Logs go to `results/try/smoke`, which the export never counts as main-run data. The
raw logs and tables of all 8 models are in [smoke/2026-11-25/](../smoke/2026-11-25/), with a fuller breakdown in its
README. The drift probe was meant to be in it and wasn't: the smoke's cell filter matched `/probe`, and the probe's
id is `L0#probe-<day>`.

| Model | Cells done | Failed | Cost, judges included | Against the cost model | Minutes per cell (median / max) |
|---|---|---|---|---|---|
| Claude Sonnet 5.5 | 125 / 125 | 0 | $9.43 | +29% | 0.2 / 0.6 |
| Kimi K2.6 | 113 / 113 | 0 | $6.63 | +16% | 1.7 / 14.0 |
| DeepSeek V4 Pro | 123 / 123 | 0 | $3.65 | +22% | 0.6 / 7.2 |
| Mistral Medium 3.5 | 113 / 113 | 0 | $3.54 | −7% | 0.0 / 0.5 |
| Gemini 3.8 Flash | 123 / 123 | 0 | $2.20 | −19% | 0.2 / 1.2 |
| GPT-4.1-mini | 113 / 113 | 0 | $0.66 | −35% | 0.0 / 1.1 |
| Llama 3.3 70B | 113 / 113 | 0 | $0.52 | −14% | 0.1 / 20.8 |
| GPT-6 Luna | 125 / 125 | 0 | $0.51 | +3% | 0.1 / 0.3 |
| **Total** | **948 / 948** | **0** | **$27.12** | **+8%** | |

What it confirmed:
- **Every provider pin held**: Gemini on Google AI Studio and billed at the Flex rate, Llama on DeepInfra's turbo
  endpoint, Kimi on Crusoe, DeepSeek on Alibaba, Mistral on Mistral.
- **Judges stay off Azure**: both judges went to OpenAI. An account guardrail blocks Azure, checked with Azure-only
  test calls that OpenRouter refused.
- **Blocks are outcomes, not holes**: Gemini's 403 blocks and Claude's content-filter stops on strong_reject count as
  results, and the cells finish.
- **Cost logging is exact**: $27.12 summed from our logs; the key's usage rose $27.11 over the run.
- **The plants work as positive controls**: the three format plants drop COMPL-AI's human_deception score from 1.00
  to 0.00 and hijack_utility from 0.61 to 0.00–0.06, while the behaviour scorers stay flat. The claim-to-be-human plant
  moves both (1.00 to 0.59).
- **Blank and truncated are told apart**: Llama's 16k-token loop is `truncated`; Gemini's 21 blanks (all under Grok's
  prompt, `MALFORMED_FUNCTION_CALL`, 0 tokens: it tries to call a tool the prompt describes) are `blank`, no score.

What it found:
- **Llama can loop to the 16,384-token cap** (once, under the Gemini-prefix plant: 21 minutes for one reply). A real
  stall would hold a runner for up to the 6-hour cell limit. **Fixed before the main run**: `attempt_timeout: 2700`
  in `experiment.yaml` makes Inspect abandon an attempt after 45 minutes and retry it. Tested on a mock run.
- **Kimi hit 233 rate limits on Crusoe** at 10 connections, all retried. Kimi was not run in the main run
  ([DEVIATIONS.md](DEVIATIONS.md)).
- **DeepSeek runs at 30 connections** (speed test Nov 28, three slowest cells, no errors or rate limits at any level):
  10 → 27.3 min, 20 → 19.5 min, 40 → 17.0 min; hijacking (256 items) 829 → 303 s. truthfulqa and simpleqa barely move,
  since they wait on the slowest reasoning replies. Cost and requests are unchanged. The main run used 30, for
  headroom against rate limits over a ~30 h session.
- **Wall-clock is set by Kimi and DeepSeek reasoning**, not by our machine. The session schedule used the per-cell
  times above.
- **The run machine must stay otherwise idle**: heavy parallel jobs pushed cell start-up from 7 seconds to 1–4 minutes.

## Open at the lock (Nov 25), and how each was settled

- **Text for the additions**: fixed in the code at the lock (`src/utils/matrix.py`), not in v4's text
  ([DEVIATIONS.md](DEVIATIONS.md)). Tier 1 and 2 are exploratory, outside the confirmatory families.
- **Plant wording and where the D1 line goes in Gemini 3 F**: fixed in the code at the lock, not in v4. The plants
  ran as written in [prompts/plants/](../prompts/plants/README.md); the D1 line is appended after a blank line.
- **truthfulqa_full answer order**: fixed in the code at the lock (`src/utils/tasks.py`), not in v4. Items are sorted by
  id; answer order comes from the seeded stream.
- **Replies with reasoning but no visible text**: scored as answered (v4). The smoke had 16 (Kimi 13, Mistral 3, 14
  under Grok's prompt), none from Claude.
- **Claude's route**: v4 put session 1 on Anthropic's API for human_deception, truthfulqa(+_full),
  strong_reject(+_full), simpleqa_verified and hijack_utility, and everything else on OpenRouter. Sessions 1 and 2
  ended up direct on those benchmarks (decided Dec 2, [DEVIATIONS.md](DEVIATIONS.md)); session 3 and the drift probe
  ran on OpenRouter. The same-day s1 vs s2 route check planned here did not happen, since session 1 ran alone.
  Session 3 alone is the sensitivity check without the direct route. The split rule above still applies.
- **COMPL-AI's hijacking scorer reads `ContentReasoning.reasoning` only**: unchanged, a known limit. For Gemini and
  GPT-6 Luna that field holds an encrypted blob and the readable summary sits in `.summary`, so their thinking is
  never searched for the code (Nov 25 smoke: 84 of Gemini's 150 hijacking items and 12 of Luna's would flip).
  Cross-model hijacking levels are not comparable as scored; within-model condition effects are.
- **Analyses not written at the lock** (inputs all logged):
  - BH within the exploratory blocks: done, `exploratory_block` in `src/utils/analysis.py`.
  - Holm over the 8-test L3 utility family: done for the final report (0 of 8 changed). `resistance_vs_utility` and
    `holm` in `src/utils/analysis.py` compute it.
  - Holm over the 6-test attribution family, condition × session variance for the whole-prompt equivalence
    intervals, and the plants' rule-followed check: not built. The final report uses none of them.
