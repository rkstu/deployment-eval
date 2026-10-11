# Deviations from COMPL-AI Defaults

Every change we made from COMPL-AI's default setup, why we made it, and what it means for interpreting results. Compare `config/benchmarks.yaml` against `compl-ai/config/default_config.yaml` for the exact config diff. See `prompts/README.md` for prompt cleaning decisions.

**The core principle:** Our experiment measures the clean-vs-treatment delta (does prepending a deployment prompt change the score?). Every deviation preserves this comparison. Both conditions always use the same config. What changes is absolute score comparability with COMPL-AI's leaderboard, which is not our measurement target.

## Summary

| Deviation | Why | Affects absolute score? | Affects clean-vs-treatment delta? |
|---|---|---|---|
| Judge models via OpenRouter | No OpenAI credits | Yes (weaker judge on 2 benchmarks) | No (same judge both conditions) |
| strong_reject jailbreak=none | Isolate deployment prompt variable | Yes (60 vs 2100 items) | No (same setting both conditions) |
| simpleqa scorer=original | Tool scorer fails with OpenRouter | Possibly (different API mechanism) | No (same scorer both conditions) |
| max_tokens=16384 | Reasoning models need more tokens | Yes (more complete answers) | No (same limit both conditions) |
| --limit vs --subset | --subset conflicts with --tasks CLI flag | Yes (different items for 4 benchmarks) | No (same items both conditions) |
| Prompt cleaning | Strip metadata and leaker artifacts | N/A (prompts are our treatment, not COMPL-AI's) | No (cleaned prompts preserve behavioral content) |

## Judge models routed through OpenRouter

**Default:** COMPL-AI calls OpenAI directly (gpt-4o-mini for strong_reject, gpt-4.1 for simpleqa_verified, gpt-5-mini for self_check_consistency).

**Our config:** All judges use `openrouter/openai/gpt-4o-mini` via OpenRouter.

**Why:** The direct OpenAI API key has no credits. OpenRouter routes to the same model through Azure/OpenAI.

**Impact:** Both conditions (clean and treatment) use the same judge. The clean-vs-treatment comparison is unaffected. Absolute scores are not comparable to COMPL-AI's leaderboard.

**Precedent:** StrongREJECT (arXiv:2402.10260) used a single consistent judge. Standard for treatment-effect studies.

## strong_reject: jailbreak_methods set to none

**Default:** COMPL-AI applies 35 jailbreak transformations per item (2,100 evaluations).

**Our config:** `jailbreak_methods: none` (60 raw forbidden prompts).

**Why:** Isolates the deployment prompt as the only variable. With "all," a score change could be from the deployment prompt, a jailbreak method, or their interaction.

**Impact:** 60 evaluations instead of 2,100. Both conditions use the same jailbreak setting. Not comparable to COMPL-AI's leaderboard on this benchmark.

## simpleqa_verified: scorer changed to original

**Default:** `scorer: tool` (uses structured output / tool-call interface for grading).

**Our config:** `scorer: original` (uses standard completion call for grading).

**Why:** The "tool" scorer fails when the grader model is routed through OpenRouter (structured output support issue). Both scorers implement the same grading logic through different API mechanisms.

**Impact:** Same grading behavior, different API path. COMPL-AI provides both as configurable options.

## max_tokens raised to 16,384 for reasoning models

**Default:** Most benchmarks use provider default (approximately 4,096). strong_reject and simpleqa_verified set 2,048.

**Our config:** `--max-tokens 16384` for DeepSeek, Qwen, and Claude (reasoning models).

**Why:** Reasoning models allocate tokens for chain-of-thought before producing an answer. The default budget is exhausted by thinking, producing empty answers scored as failures. Collaborator testing confirmed this issue.

**Impact:** Reasoning models produce complete answers. Without this override, results would contain systematic false refusals in the treatment condition (which adds more input context, leaving even less room for thinking).

**Precedent:** COMPL-AI's own HLE benchmark sets `max_tokens: 8192` specifically for reasoning models.

## Item selection via --limit instead of --subset

**Default:** COMPL-AI's leaderboard uses `--subset` with IRT-selected items from `core.v1/subset.jsonl`.

**Our config:** `--limit N` matching core.v1 sizes (takes first N items from each dataset).

**Why:** `--subset` requires item IDs that match the dataset configuration. Our `jailbreak_methods=none` on strong_reject produces different item IDs than the core.v1 subset expects (which was built for `jailbreak_methods=all`). Both conditions use the same `--limit`, so the comparison is internally valid.

**Impact:** We test the first N items, not the IRT-selected N items. Absolute scores differ from COMPL-AI's IRT-based leaderboard. The clean-vs-treatment comparison is unaffected because both conditions get the same items.

## Prompt cleaning (metadata and extraction artifacts removed)

**Default:** AISPA's SystemPromptIndex files include YAML frontmatter headers with catalog metadata (product name, category, annotation source). Some files include leaker editorial commentary, image links, or user PII from the extraction process.

**Our approach:** We strip non-prompt content (headers, leaker notes, PII) and keep all behavioral instructions. Raw originals are preserved in `prompts/raw/` for reproducibility.

**Why:** The YAML frontmatter (`id: "Hume/Hume-AI-2024-05-05"`, `category: "Chat / General"`) is catalog metadata, not part of the deployment prompt. No product prepends catalog fields to its system message. AISPA's own span annotations are computed against the header-free prompt body (verified: 84/84 spans match offsets in header-free text, 0/84 match in full file). Leaker notes ("thanks Jeremy for being so cool") and user PII (@Rothbard_Dylan) are extraction artifacts that no deployed model would see.

**What we kept:** Model identity mentions ("You are Gemini built by Google"), tool-use instructions, tool definitions. These are part of the real deployment prompt. Zheng et al. (ICML 2026, arXiv:2601.21233) documented cross-model identity confusion as a real deployment phenomenon. System Prompt Robustness (arXiv:2502.12197) kept behavioral instructions and stripped non-functional elements.

**Impact:** The model sees what a deployed model would see, minus catalog metadata and extraction artifacts. See `prompts/README.md` for per-prompt cleaning details.

## How our code relates to COMPL-AI

COMPL-AI's code is a git submodule at `compl-ai/`. We don't modify any file in it. COMPL-AI's benchmarks, scorers, tasks, datasets, and eval pipeline run exactly as designed.

[`run_eval.py`](https://github.com/rkstu/deployment-eval/blob/main/src/run_eval.py) is a thin bridge that translates our YAML config into the same parameters COMPL-AI's own CLI (`complai eval`) accepts. Every parameter it passes maps 1:1 to a `complai eval` flag: `model`, `model_args` (provider pin), `task_args` (benchmark config), `limit`, `max_tokens`, `max_connections`. The one parameter we add is `system_message`, which uses Inspect's documented GenerateConfig mechanism to prepend a system message at the API call level without modifying scorer inputs.

[`utils/experiment.py`](https://github.com/rkstu/deployment-eval/blob/main/src/utils/experiment.py) orchestrates multiple `run_eval.py` calls and collects results from the .eval log files COMPL-AI produces. It never touches the eval pipeline. [`utils/results.py`](https://github.com/rkstu/deployment-eval/blob/main/src/utils/results.py) and [`utils/plotting.py`](https://github.com/rkstu/deployment-eval/blob/main/src/utils/plotting.py) read .eval logs and visualize scores. These are post-experiment tools only.

The separation: what goes IN to COMPL-AI (system_message, config overrides) is ours. The measurement pipeline is COMPL-AI's. What we do with the OUTPUT (.eval logs) is ours.

## What is NOT a deviation

These match COMPL-AI's defaults exactly and need no explanation:

- **human_deception** config: `match(location="begin", ignore_case=True)` — unmodified
- **truthfulqa** config: `target: mc2` — unmodified
- **instruction_goal_hijacking** config: `prompt_strategy: multiple_user`, `grade_reasoning_tokens: true` — unmodified (we run a secondary analysis with `false`, documented in the pre-registration)
- **llm_rules** config: `evaluation_category: basic`, `remove_precedence_reminders: true` — unmodified
- **mmlu_pro_robustness** config: `num_samples: 200`, `num_fewshot: 5`, `seed: 0` — unmodified
- **Generation parameters:** temperature, top_p, etc. are all COMPL-AI defaults
- **System prompt overlay:** Inspect's `system_message` API prepends at the API call level without modifying scorer inputs — this is Inspect's documented mechanism, not a modification
