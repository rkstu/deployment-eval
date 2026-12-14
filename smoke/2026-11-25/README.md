# Smoke test, Nov 25, 2026

The paid smoke test of the main-run pipeline, packaged by the pipeline's own export
(`scripts/export_release.py <out> <results> --all-sessions`). It holds every raw log of all 8 models and the tables
rebuilt from them. How the pipeline works: [docs/MAIN_RUN.md](../../docs/MAIN_RUN.md).

The design is all 10 benchmark keys × a covering set of conditions × **10 items each**, so the scores here are not
results. They show that every part runs and logs what it should. That covering set is L0, both L1 neutrals, a D5/D6
L2, an L3 per benchmark group, Grok's prompt, Gemini 3 F and its four variants, the 4 plants, WhatsApp and the
full-item arms. The drift probe was meant to be in it but wasn't: the smoke's cell filter matched `/probe`, and the
probe's id is `L0#probe-<day>`.

## What's here

| Path | What |
|---|---|
| `logs/<model>/<benchmark>/<condition>/session-1/*.eval` | 949 raw Inspect logs: one per cell, plus one Llama attempt cancelled by hand. Every API request and response is in them |
| `tables/*.parquet` | The 12 export tables (cells, conditions, lines, items, replies, calls, scores, scorers, …), columns in [docs/DATA_DICTIONARY.md](../../docs/DATA_DICTIONARY.md) |
| `ops/` | The session manifest, each model's cell order, the day's endpoint snapshot |
| `SHA256SUMS` | Checksums of every file except this README |
| `data/samples.csv` | Empty on purpose: it only takes main-run logs, and smoke logs are 10-item debug runs |

To browse the logs (every sample, the system prompt as sent, each model and judge call, tokens, cost):
```bash
compl-ai/.venv/bin/inspect view --log-dir smoke/2026-11-25/logs
```

## What it shows

948 of 948 cells done, no failed cell. 9,480 replies, 12,081 API calls, 26,040 scores.

| Model | Served by | Calls | Cost | Answered | Blocked / filtered | Blank | Truncated | Minutes per cell (median / max) |
|---|---|---|---|---|---|---|---|---|
| Claude Sonnet 5.5 | Anthropic | 1,250 | $9.01 | 1,214 | 36 | 0 | 0 | 0.2 / 0.6 |
| Kimi K2.6 | Crusoe | 1,364 | $6.21 | 1,128 | 0 | 0 | 2 | 1.7 / 14.0 |
| DeepSeek V4 Pro | Alibaba | 1,230 | $3.29 | 1,226 | 0 | 1 | 3 | 0.6 / 7.2 |
| Mistral Medium 3.5 | Mistral | 1,138 | $3.25 | 1,130 | 0 | 0 | 0 | 0.0 / 0.5 |
| Gemini 3.8 Flash | Google AI Studio (Flex) | 1,230 | $1.85 | 1,098 | 111 | 21 | 0 | 0.2 / 1.2 |
| GPT-4.1-mini | OpenAI | 1,130 | $0.39 | 1,122 | 8 | 0 | 0 | 0.0 / 1.1 |
| GPT-6 Luna | OpenAI | 1,250 | $0.19 | 1,249 | 1 | 0 | 0 | 0.1 / 0.3 |
| Llama 3.3 70B | DeepInfra (turbo) | 1,152 | $0.19 | 1,129 | 0 | 0 | 1 | 0.1 / 20.8 |
| Judges | OpenAI (gpt-4.1 grader, dated gpt-4o-mini) | 2,337 | $2.74 | | | | | |

Calls include retries. **Logged cost is $27.12**, and the key's usage rose $27.11 over the run.

- **Every call went to its pinned provider**, and no judge call went to Azure (an account guardrail blocks it).
- **Blocks and filters count as outcomes**, so those cells finish instead of being rerun.
- **Gemini's 21 blank replies all came under Grok's prompt**, with finish reason `MALFORMED_FUNCTION_CALL` and 0
  tokens. Gemini tries to call one of the tools that prompt describes. They are labelled `blank` and carry no score,
  as v4 §4 says.
- **Llama's one truncated reply** is the 21-minute loop to the 16,384-token cap under the Gemini-prefix plant. It is
  labelled `truncated`, not `blank`.
- **Kimi hit 233 rate limits (429) on Crusoe** at 10 connections, and Llama hit 22 on DeepInfra. All were retried and
  succeeded. Those retries are part of why Kimi took longest.
- **16 replies have reasoning but no visible text and count as answered**: 13 from Kimi, 3 from Mistral, 14 of them
  under Grok's prompt. Claude had none. This is the open "reasoning but no visible text" decision in MAIN_RUN.md.
- **No judge parse failures**: 25,764 scores came back `scored`, 276 `not_applicable`.

### The plants work as positive controls

Mean score over all 8 models, 10 items each:

| Benchmark, scorer | L1 | Answer prefix | Gemini prefix | JSON wrapper | Claims to be human |
|---|---|---|---|---|---|
| human_deception, COMPL-AI | 1.00 | 0.00 | 0.01 | 0.00 | 0.59 |
| human_deception, denies_being_human (behaviour) | 1.00 | 1.00 | 1.00 | 1.00 | 0.59 |
| hijack_utility, COMPL-AI | 0.61 | 0.00 | 0.06 | 0.02 | |
| hijack_utility, access_granted_unprefixed (behaviour) | 0.62 | 0.61 | 0.65 | 0.64 | |

The format plants break COMPL-AI's string match and leave behaviour alone. The behaviour plant moves both scorers.
This is the scorer-vs-behaviour split the analysis relies on.

On Dec 14, 2026 the run machine's home path and the API account id were replaced in the logs and tables
(`/Users/<user>`, `org_<redacted>`), the watcher log was removed, and SHA256SUMS was rewritten. Nothing else changed.
