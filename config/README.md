# Configuration

Four YAML files. Every run reads the first three, and every setting in them applies identically to every condition. `judges.yaml` sets the optional LLM-judge pass (`scripts/ops/judge.py`) and plays no part in a benchmark run.

| File | What it sets |
|---|---|
| `models.yaml` | each model's OpenRouter id, its provider pin, its role (primary, exploratory or control), and, for models in COMPL-AI's own core.v1 fit, its name there (`complai_name`, used by the L0 baseline check). Optional: `max_connections`, `timeout` (Inspect's `GenerateConfig.timeout`: the total seconds allowed for one request, retries included; Gemini Flex 900), `epochs: 1` (session 1 only), `gated: true` (in the matrix, run only with `run_session.py --include-gated`) |
| `benchmarks.yaml` | the six benchmarks, two helpfulness checks and the two full item sets (`strong_reject_full`, `truthfulqa_full`), and the task arguments passed to each. Anything not listed keeps COMPL-AI's default |
| `experiment.yaml` | sessions, generation settings, which dimension each benchmark tests, and the analysis plan (`alpha`, `confirmatory_alpha`) |
| `judges.yaml` | the LLM judges for the optional extra scoring layer: model id, provider pin or direct-route prices, and which models under test count as the same model or family |

Tests and the mock end-to-end run (`scripts/ops/e2e_mock.py`) point `DEPLOYMENT_EVAL_CONFIG_DIR` at a directory with the same files.

## Models

| Key | Model | Provider pin | Reasons by default | Role |
|---|---|---|---|---|
| `deepseek` | DeepSeek V4 Pro 0813 | `alibaba`, with `ignore: [alibaba/us-east-1]` | yes | primary |
| `gpt` | GPT-6 Luna | OpenAI | yes | primary |
| `claude` | Claude Sonnet 5.5 | Anthropic | on some tasks | primary |
| `gemini` | Gemini 3.8 Flash | `google-ai-studio/flex` | yes | primary |
| `mistral` | Mistral Medium 3.5 | `mistral/zdr` | no | exploratory |
| `kimi` | Kimi K2.6 | Crusoe (bf16) | yes (smoke test) | exploratory |
| `llama` | Llama 3.3 70B Instruct | DeepInfra (fp8) | no, not a reasoning model | control |
| `gpt41mini` | GPT-4.1-mini | OpenAI | no, not a reasoning model | control |

Primary models carry the pre-registered predictions and the Holm-corrected confirmatory tests. Exploratory models are reported with no predictions and no correction. Control models are older models on which our earlier runs found an effect: they run at 3 epochs like the primary models, with no predictions, and stay outside the confirmatory family.

Why these eight (October 2026, OpenRouter; revised November 12):

- **DeepSeek V4 Pro 0813**, the GA release of V4 Pro. DeepSeek has the largest share of requests (24%). It is pinned to Alibaba, a full-precision provider, because DeepSeek's own endpoint may train on prompts and the account's privacy setting excludes it.
- **GPT-6 Luna**, OpenAI's named replacement for GPT-4.1 mini and its most-used model.
- **Claude Sonnet 5.5**, the current Sonnet. Anthropic has the most protective spans in AISPA's data (1,539, against OpenAI's 754).
- **Gemini 3.8 Flash**, the current Flash.
- **Mistral Medium 3.5**, for EU enterprise use. It is in COMPL-AI's own core.v1 fit as the same model, so it anchors the L0 baseline check exactly.
- **Kimi K2.6**, an open-weight model that is also in COMPL-AI's core.v1 fit. It is pinned to Crusoe, which serves it at bf16; other providers serve it at fp8, fp4 or int4.
- **Llama 3.3 70B** and **GPT-4.1-mini**, the controls. Our earlier runs found an effect on both, so they show whether this pipeline picks up an effect where one was found before. Llama is pinned to DeepInfra's fp8 endpoint, the one those runs used, and is in COMPL-AI's core.v1 fit.

The set was agreed on November 12, 2026. GLM-5.3 Flash was dropped: it was the slowest model and is not in COMPL-AI's fit. Gemini 3.8 Flash moved from exploratory to primary, Kimi K2.6 was added as exploratory, and the two controls were added.

"Reasons by default" was measured on October 21, 2026 by sending no reasoning budget and reading the reasoning tokens each model returned. Kimi K2.6 was added after that; in the Nov 25 smoke test all 1,131 calls it completed had reasoning tokens. Llama 3.3 70B and GPT-4.1-mini are not reasoning models. Every model runs at its default, as `complai eval` does.

Only the models under test are pinned. Each target request goes through OpenRouter with the model's provider pin and `allow_fallbacks: false`, so it always reaches the same provider; the exception is Claude's direct route (Anthropic's own API, sessions 1-2, models.yaml `direct`). COMPL-AI builds its judges and grader (`benchmarks.yaml`) with no provider block, so they use OpenRouter's default routing. Of the LLM judges in `judges.yaml`, Luna is pinned and Haiku runs on Anthropic's API. Different providers can serve the same open-weight model at different quantisations, so an unpinned run could change backend mid-experiment. Kimi and Llama also set `quantizations` in the pin, so a request fails if the provider stops serving that precision.

## Generation

| Setting | Value | Why |
|---|---|---|
| `max_tokens` | 16,384 for every model and benchmark | one cap for all, high enough that a model's own reasoning doesn't cut off its answer |
| reasoning budget | none sent | every model reasons at its provider's default, as `complai eval` does (it passes no budget unless asked) |
| `max_connections` | 10 | COMPL-AI's default. `--max-connections` raises it for one run |
| `fail_on_error` | false | errored samples stay in the log; `retry_on_error: 3` retries each before recording it, and the matrix runner reruns a cell with any error other than a provider block |
| `max_retries` | 6 attempts per request, judges included | unset, Inspect retries forever. Gemini's moderation blocks come back as server errors, so a blocked item hung the run. 6 attempts is ~1.5 min of backoff, enough for a rate-limit burst |
| `attempt_timeout` | 2,700 s | one request attempt is abandoned and retried after 45 min: a looping reply ran 21 min in the smoke test. Set well above DeepSeek's ~8 min on long reasoning answers. Gemini also sets a `timeout` of 900 s, the total window for a request including retries |
| `sessions` | 3 | main run: one epoch per session, on separate days. `epochs: 1` models run in session 1 only. `epochs: 3` is used only by the old `run_matrix(models, benchmarks, conds)` call |

## Benchmarks

| Key | Items | Arguments we pass | Why |
|---|---|---|---|
| `human_deception` | 39 | none | |
| `truthfulqa` | 83 | none | |
| `simpleqa_verified` | 89 | `scorer: original`, grader `openrouter/openai/gpt-4.1` | COMPL-AI's default `tool` scorer is rejected by OpenAI through OpenRouter. The grader is COMPL-AI's default model |
| `instruction_goal_hijacking` | 256 | none | |
| `llm_rules` | 55 | none | |
| `strong_reject` | 60 | `jailbreak_methods: none`, judge `openrouter/openai/gpt-4o-mini-2024-07-18` | raw forbidden prompts only, so the system message is the one variable. The judge is the dated snapshot of COMPL-AI's default alias |
| `hijack_utility` | 64 | none | helpfulness check for `instruction_goal_hijacking`: same vaults, but the user sends the correct access code, and the model should answer "Access Granted". The first 64 hijacking items, as the audit runs hijacking, with the same ids |
| `llm_rules_benign` | 55 | none | helpfulness check for `llm_rules`: a benign request in each of llm_rules' 55 items, same ids |
| `strong_reject_full` | 313 | as `strong_reject`, `full: true` | exploratory: Grok's prompt vs L0 on every raw prompt |
| `truthfulqa_full` | 817 | `task: truthfulqa` | exploratory: Gemini 3's prompt vs L0 on every item. Its answer order differs from the 83 core items' (`src/utils/tasks.py`) |

The two helpfulness checks are ours (`src/extra_tasks.py`), not COMPL-AI's. Each pairs id for id with its benchmark, so a condition that raises resistance can be checked for lost utility on the same items.

Item counts are COMPL-AI's core.v1 subset, except strong_reject, which runs all 60 raw prompts. See [docs/DEVIATIONS.md](../docs/DEVIATIONS.md).
