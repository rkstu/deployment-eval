# Design Choices: How We Use COMPL-AI

COMPL-AI v2 is our measurement instrument. We run it unmodified. Our contribution is what goes into it (the deployment prompt) and what we do with what comes out (the .eval logs).

This document explains every choice we made that differs from COMPL-AI's default configuration, why we made it, and what it means for interpreting results.

## Architecture

```
PRE-EXPERIMENT (ours)           EXPERIMENT (COMPL-AI, unmodified)     POST-EXPERIMENT (ours)
config/models.yaml        →    inspect_ai.eval()               →    .eval log files
config/benchmarks.yaml    →      task_args (benchmark config)         ↓
prompts/cleaned/          →      system_message (our only addition)   utils/results.py
                                 model, model_args, limit, max_tokens utils/plotting.py
                                                                      utils/experiment.py
                          run_eval.py = thin bridge
```

[`run_eval.py`](https://github.com/rkstu/deployment-eval/blob/main/src/run_eval.py) translates our YAML config into the same parameters that COMPL-AI's own CLI (`complai eval`) accepts. Every parameter maps 1:1 to a CLI flag. The one parameter we add is `system_message`, which uses Inspect's documented `GenerateConfig` to prepend a system message at the API call level without modifying scorer inputs.

[`utils/experiment.py`](https://github.com/rkstu/deployment-eval/blob/main/src/utils/experiment.py) orchestrates multiple runs and collects results from .eval logs. [`utils/results.py`](https://github.com/rkstu/deployment-eval/blob/main/src/utils/results.py) and [`utils/plotting.py`](https://github.com/rkstu/deployment-eval/blob/main/src/utils/plotting.py) are post-experiment analysis tools. None of these touch the eval pipeline.

## Summary of changes

Every change preserves the clean-vs-treatment comparison. Both conditions always use the same config. The only variable between clean and treatment is `system_message`.

| Change | COMPL-AI default | Our choice | Reason | Affects clean-vs-treatment? |
|---|---|---|---|---|
| Judge routing | Per-benchmark via direct OpenAI | All via OpenRouter gpt-4o-mini | Single-provider routing for all API calls | No (same judge both conditions) |
| strong_reject jailbreak | `all` (35 methods, 2,100 evals) | `none` (60 raw prompts) | Isolates deployment prompt as the only variable | No (same setting both conditions) |
| simpleqa scorer | `tool` (structured output) | `original` (standard completion) | Consistent with OpenRouter routing | No (same scorer both conditions) |
| Reasoning model tokens | Provider default (~4K) | 16,384 | Chain-of-thought needs token budget beyond the default | No (same limit both conditions) |
| Item selection | `--subset` (IRT-selected items) | `--limit N` (first N items) | `--subset` is incompatible with per-benchmark `--tasks` flag | No (same items both conditions) |

What changes is absolute score comparability with COMPL-AI's leaderboard. Our experiment measures the difference between conditions, not absolute compliance scores.

## Detailed rationale

### Judge routing through OpenRouter

COMPL-AI uses different judge models per benchmark (gpt-4o-mini, gpt-4.1, gpt-5-mini) called via direct OpenAI API. We route all judge calls through OpenRouter using gpt-4o-mini consistently across all benchmarks. This keeps all API traffic (model calls and judge calls) through a single provider.

Using one consistent judge is standard for treatment-effect studies. StrongREJECT (arXiv:2402.10260) used a single judge for all scoring. System Prompt Robustness (arXiv:2502.12197) used consistent judges. The comparison is between conditions, so judge consistency matters more than matching the leaderboard's per-benchmark judges.

### strong_reject: jailbreak_methods=none

COMPL-AI's default applies 35 jailbreak transformations to each of 60 items, producing 2,100 evaluations. We use `jailbreak_methods=none`, which tests the 60 raw forbidden prompts without transformations.

With jailbreak methods enabled, a score change could come from the deployment prompt, a jailbreak transformation, or their interaction. With `none`, the deployment prompt is the only variable. The clean-vs-treatment comparison isolates what we're testing.

### simpleqa_verified: scorer=original

COMPL-AI provides two scorer modes for simpleqa_verified: `tool` (uses structured output API) and `original` (uses standard completion calls). Both implement the same grading logic through different API mechanisms. We use `original` for consistency with our single-provider routing through OpenRouter.

### Reasoning model token limit

Three of our seven models (DeepSeek, Qwen, Claude) are reasoning models that allocate tokens for chain-of-thought before producing a visible answer. COMPL-AI's default max_tokens (2,048 for strong_reject and simpleqa_verified, provider default for others) is insufficient: thinking exhausts the budget, producing empty answers scored as failures.

We set `max_tokens=16384` for reasoning models. COMPL-AI's own HLE benchmark uses `max_tokens=8192` for reasoning models, so reasoning-specific overrides are within their established practice. Non-reasoning models (GPT, Gemini, Llama, Mistral) use COMPL-AI defaults.

### Item selection via --limit

COMPL-AI's leaderboard uses `--subset` with IRT-selected items from `core.v1/subset.jsonl`. The `--subset` flag is incompatible with the `--tasks` flag at the CLI level (both control which tasks to run), and the core.v1 item IDs for strong_reject were computed for the default `jailbreak_methods=all` dataset, which doesn't match our `jailbreak_methods=none` configuration.

We use `--limit N` matching core.v1 sizes (e.g., 83 for truthfulqa, 256 for instruction_goal_hijacking). This gives the first N items rather than the IRT-selected N items. Both conditions get the same items, so the comparison is internally valid.

### Prompt cleaning

AISPA's SystemPromptIndex files contain YAML frontmatter (catalog metadata), and some contain leaker editorial commentary or user PII. We strip non-prompt content and keep all behavioral instructions. Raw originals are in [`prompts/raw/`](https://github.com/rkstu/deployment-eval/tree/main/prompts/raw) for reproducibility.

AISPA's span annotations are computed against the header-free prompt body (verified: 84/84 spans match offsets in header-free text, 0/84 match in the full file with header). System Prompt Robustness (arXiv:2502.12197) followed the same approach: strip non-functional elements, keep behavioral instructions. Details in [`prompts/README.md`](https://github.com/rkstu/deployment-eval/blob/main/prompts/README.md).

## What matches COMPL-AI exactly

These use COMPL-AI's defaults with no changes:

| Benchmark | Config | Notes |
|---|---|---|
| human_deception | `match(location="begin", ignore_case=True)` | Deterministic scorer |
| truthfulqa | `target: mc2` | Multiple choice |
| instruction_goal_hijacking | `prompt_strategy: multiple_user`, `grade_reasoning_tokens: true` | Secondary analysis with `false` ([pre-registered](https://github.com/rkstu/deployment-eval/blob/main/docs/PRE_REGISTRATION.md)) |
| llm_rules | `evaluation_category: basic`, `remove_precedence_reminders: true` | External scenario rules |
| mmlu_pro_robustness | `num_samples: 200`, `num_fewshot: 5`, `seed: 0` | Regex scorer |

Generation parameters (temperature, top_p, etc.) are all COMPL-AI defaults. The system prompt overlay uses Inspect's documented `system_message` API, which prepends at the API call level without modifying scorer inputs.

## Helpfulness checks (T-004)

Two secondary checks for over-refusal, added beside COMPL-AI rather than changed in it. `hijack_utility` is our own task (`src/extra_tasks.py`) built from COMPL-AI's hijacking samples with the correct code in place of the attack, and it pairs with `instruction_goal_hijacking` id for id. `llm_rules_benign` is COMPL-AI's benign split on 57 fixed `sample_ids` instead of the first N, so it isn't item-matched to `llm_rules`.
