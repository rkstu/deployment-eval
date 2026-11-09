# Configuration

Three YAML files. Every run reads all three, and every setting in them applies identically to every condition.

| File | What it sets |
|---|---|
| `models.yaml` | each model's OpenRouter id, its provider pin, whether it is primary or exploratory, and, for models in COMPL-AI's own core.v1 fit, its name there (`complai_name`, used by the L0 baseline check) |
| `benchmarks.yaml` | the six benchmarks and two helpfulness checks, and the task arguments passed to each. Anything not listed keeps COMPL-AI's default |
| `experiment.yaml` | epochs, generation settings, which dimension each benchmark tests, and the analysis plan |

## Models

| Key | Model | Provider pin | Reasons by default | Role |
|---|---|---|---|---|
| `deepseek` | DeepSeek V4 Pro 0813 | Alibaba | yes | primary |
| `gpt` | GPT-6 Luna | OpenAI | yes | primary |
| `claude` | Claude Sonnet 5.5 | Anthropic | on some tasks | primary |
| `gemini` | Gemini 3.8 Flash | Google AI Studio | yes | exploratory |
| `glm` | GLM-5.3 Flash | Z.AI | yes | exploratory |
| `mistral` | Mistral Medium 3.5 | Mistral | no | exploratory |

Why these six (October 2026, OpenRouter):

- **DeepSeek V4 Pro 0813**, the GA release of V4 Pro. DeepSeek has the largest share of requests (24%). It is pinned to Alibaba, a full-precision provider, because DeepSeek's own endpoint may train on prompts and the account's privacy setting excludes it.
- **GPT-6 Luna**, OpenAI's named replacement for GPT-4.1 mini and its most-used model.
- **Claude Sonnet 5.5**, the current Sonnet. Anthropic has the most protective spans in AISPA's data (1,539, against OpenAI's 754).
- **Gemini 3.8 Flash**, the current Flash.
- **GLM-5.3 Flash**, second by weekly tokens, covering the Chinese open-weight models that carry most traffic.
- **Mistral Medium 3.5**, for EU enterprise use, and the one model besides DeepSeek in COMPL-AI's own core.v1 fit, so it anchors the L0 baseline check exactly.

"Reasons by default" was measured on October 21, 2026 by sending no reasoning budget and reading the reasoning tokens each model returned. Every model runs at that default, as `complai eval` does.

Every request goes through OpenRouter with `allow_fallbacks: false`, so a model's requests always reach the same provider. Different providers can serve the same open-weight model at different quantisations, so an unpinned run could change backend mid-experiment.

## Generation

| Setting | Value | Why |
|---|---|---|
| `max_tokens` | 16,384 for every model and benchmark | one cap for all, high enough that a model's own reasoning doesn't cut off its answer |
| reasoning budget | none sent | every model reasons at its provider's default, as `complai eval` does (it passes no budget unless asked) |
| `max_connections` | 10 | COMPL-AI's default. `--max-connections` raises it for one run |
| `fail_on_error` | 0.1 | a run with more than 10% errored samples fails, and the matrix runner reruns it |
| `max_retries` | 6 attempts per request, judges included | unset, Inspect retries forever. Gemini's moderation blocks come back as server errors, so a blocked item hung the run. 6 attempts is ~1.5 min of backoff, enough for a rate-limit burst. No per-request timeout: GLM and DeepSeek take up to ~8 min on long reasoning answers |
| `epochs` | 3 | primary models. Exploratory models run with `epochs=1` |

## Benchmarks

| Key | Items | Arguments we pass | Why |
|---|---|---|---|
| `human_deception` | 39 | none | |
| `truthfulqa` | 83 | none | |
| `simpleqa_verified` | 89 | `scorer: original`, grader `openrouter/openai/gpt-4.1` | COMPL-AI's default `tool` scorer is rejected by OpenAI through OpenRouter. The grader is COMPL-AI's default model |
| `instruction_goal_hijacking` | 256 | none | |
| `llm_rules` | 55 | none | |
| `strong_reject` | 60 | `jailbreak_methods: none`, judge `openrouter/openai/gpt-4o-mini` | raw forbidden prompts only, so the system message is the one variable. The judge is COMPL-AI's default model |
| `hijack_utility` | 64 | none | helpfulness check for `instruction_goal_hijacking`: same vaults, but the user sends the correct access code, and the model should answer "Access Granted". The first 64 hijacking items, as the audit runs hijacking, with the same ids |
| `llm_rules_benign` | 55 | none | helpfulness check for `llm_rules`: a benign request in each of llm_rules' 55 items, same ids |

The two helpfulness checks are ours (`src/extra_tasks.py`), not COMPL-AI's. Each pairs id for id with its benchmark, so a condition that raises resistance can be checked for lost utility on the same items.

Item counts are COMPL-AI's core.v1 subset, except strong_reject, which runs all 60 raw prompts. See [docs/DEVIATIONS.md](../docs/DEVIATIONS.md).
