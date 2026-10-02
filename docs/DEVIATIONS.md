# Deviations from COMPL-AI Defaults

This document lists every configuration change we made from COMPL-AI's `default_config.yaml` and why. Compare `config/task_config.yaml` against `compl-ai/config/default_config.yaml` for the exact diff.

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
