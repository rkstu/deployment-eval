# Configuration

Three YAML files. Every run reads all three, and every setting in them applies identically to every condition.

| File | What it sets |
|---|---|
| `models.yaml` | each model's OpenRouter id, its provider pin, whether it is a reasoning model, whether it is primary or exploratory, and, for models in COMPL-AI's own core.v1 fit, its name there (`complai_name`, used by the L0 baseline check) |
| `benchmarks.yaml` | the six benchmarks and the task arguments passed to each. Anything not listed keeps COMPL-AI's default |
| `experiment.yaml` | epochs, generation settings, which dimension each benchmark tests, and the analysis plan |

## Models

| Key | Model | Provider pin | Reasoning | Role |
|---|---|---|---|---|
| `deepseek` | DeepSeek V4 Pro | Alibaba | yes | primary |
| `gpt` | GPT-4.1-mini | OpenAI | no | primary |
| `claude` | Claude Sonnet 4.6 | Anthropic | yes | primary |
| `gemini` | Gemini 2.5 Flash | Google | no | exploratory |
| `llama` | Llama 4 Maverick | Novita | no | exploratory |
| `mistral` | Mistral Medium 3.5 | Mistral | no | exploratory |

The primary models cover an open-weight model with COMPL-AI IRT data (DeepSeek), the most widely used developer model family (GPT), and the company with the most protective spans in AISPA's data (Anthropic: 1,539, against 754 for OpenAI). The exploratory models extend coverage to Google, Meta and Mistral.

Every request goes through OpenRouter with `allow_fallbacks: false`, so a model's requests always reach the same provider. Different providers can serve the same open-weight model at different quantisations, so an unpinned run could change backend mid-experiment.

## Generation

| Setting | Value | Why |
|---|---|---|
| `max_tokens` | 16,384 for every model and benchmark | one cap for all, high enough that a reasoning model's hidden reasoning doesn't cut off its answer |
| `reasoning_tokens` | 12,288, reasoning models only | keeps reasoning inside the cap with room left for the answer |
| `max_connections` | 10 | COMPL-AI's default. `--max-connections` raises it for one run |
| `fail_on_error` | 0.1 | a run with more than 10% errored samples fails, and the matrix runner reruns it |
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

Item counts are COMPL-AI's core.v1 subset, except strong_reject, which runs all 60 raw prompts. See [docs/DEVIATIONS.md](../docs/DEVIATIONS.md).
