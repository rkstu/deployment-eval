# Smoke test, Nov 25, 2026: the six finished models

The paid smoke test of the main-run pipeline, packaged by the pipeline's own export
(`scripts/export_release.py <out> <results> --all-sessions`). It holds every raw log of the six models that had
finished when this was committed, and the tables rebuilt from them. DeepSeek V4 Pro and Kimi K2.6 were still running
and follow in a later commit. How the pipeline works: [docs/MAIN_RUN.md](../../docs/MAIN_RUN.md).

The design is all 10 benchmark keys × a covering set of conditions × **10 items each**, so the scores here are not
results. They show that every part runs and logs what it should. That covering set is L0, both L1 neutrals, a D5/D6
L2, an L3 per benchmark group, Grok's prompt, Gemini 3 F and its four variants, the 4 plants, WhatsApp, the full-item
arms and the drift probe.

## What's here

| Path | What |
|---|---|
| `logs/<model>/<benchmark>/<condition>/session-1/*.eval` | 713 raw Inspect logs, one per cell (plus one cancelled Llama attempt), with every API request and response |
| `tables/*.parquet` | The 12 export tables (cells, conditions, lines, items, replies, calls, scores, scorers, …), columns in [docs/DATA_DICTIONARY.md](../../docs/DATA_DICTIONARY.md) |
| `SHA256SUMS` | Checksums of every file |
| `data/samples.csv` | Empty on purpose: it only takes main-run logs, and smoke logs are 10-item debug runs |

To browse the logs (every sample, the system prompt as sent, each model and judge call, tokens, cost):
```bash
compl-ai/.venv/bin/inspect view --log-dir smoke/2026-11-25/logs
```

## What it shows

713 cells, 7,130 replies, 8,897 API calls, 19,590 scores, no failed cell.

| Model | Served by | Calls | Cost | Answered | Blocked / filtered | Blank | Truncated |
|---|---|---|---|---|---|---|---|
| Claude Sonnet 5.5 | Anthropic | 1,250 | $9.01 | 1,214 | 36 | 0 | 0 |
| Mistral Medium 3.5 | Mistral | 1,138 | $3.25 | 1,130 | 0 | 0 | 0 |
| Gemini 3.8 Flash | Google AI Studio (Flex) | 1,168 | $1.85 | 1,098 | 111 | 21 | 0 |
| GPT-4.1-mini | OpenAI | 1,130 | $0.39 | 1,122 | 8 | 0 | 0 |
| Llama 3.3 70B | DeepInfra (turbo) | 1,139 | $0.20 | 1,138 | 0 | 0 | 1 |
| GPT-6 Luna | OpenAI | 1,249 | $0.19 | 1,249 | 1 | 0 | 0 |
| Judges | OpenAI (gpt-4.1 grader, dated gpt-4o-mini) | 1,737 | $1.96 | | | | |

- **Every call went to its pinned provider**, and no judge call went to Azure (an account guardrail blocks it).
- **Blocks and filters count as outcomes**, so those cells finish instead of being rerun.
- **Llama's one truncated reply** is the 21-minute loop to the 16,384-token cap under the Gemini-prefix plant. It is
  labelled `truncated`, not `blank`, as it should be.
- **Gemini's 21 blank replies** (9 simpleqa_verified, 8 truthfulqa, 4 others) are worth a look before launch.
- **No judge parse failures** in this set: 19,323 scores came back `scored`, 267 `not_applicable`.
- **Logged cost** here is $16.85. Across the whole smoke run, cost summed from the logs matched OpenRouter's billing
  within about 1%.
