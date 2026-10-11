# Pre-Registration: Do COMPL-AI v2 Safety Benchmarks Hold Under Real Deployment Prompts?

**Version 2. Updated October 11, 2026, before any treatment experiments.**

Version 1 was written October 1, 2026. This update reflects three changes made during setup verification, before running any treatment data:

1. Reduced from 15 to 10 prompts. Five excluded for data quality issues discovered during file verification: Grok 2 (duplicate content, leaker commentary), Venice (leaker editorial notes), Poke p3 (fragment, not standalone prompt), Grok 3 (raw Jinja2 template syntax), Sesame (third control, not needed). Exclusions based on file contamination, not on observed results. Details in `prompts/README.md`.

2. Added 3 exploratory models (Gemini 2.5 Flash, Llama 4 Maverick, Mistral Medium 3.5) alongside the 4 primary models. Exploratory models are reported without Bonferroni correction. Primary statistical analysis unchanged.

3. Moved infrastructure details (judge configuration, prompt handling protocol, config deviations) to repo documentation (`docs/DEVIATIONS.md`, `prompts/README.md`, `config/README.md`). This document now focuses on predictions, analysis plan, and interpretation rules.

---

## 1. Scope

**Primary models (4):** DeepSeek V4 Pro, Qwen3.5-397B, GPT-4.1-mini, Claude Sonnet 4.6.
**Exploratory models (3):** Gemini 2.5 Flash, Llama 4 Maverick, Mistral Medium 3.5.

**Benchmarks (8):** human_deception (39 items), truthfulqa (83), simpleqa_verified (89), instruction_goal_hijacking (256), llm_rules (55), strong_reject (60), self_check_consistency (12), mmlu_pro_robustness (193). Total: 787 items.

**Prompts (10):** 8 treatment + 2 control, all from AISPA's SystemPromptIndex (arXiv:2607.28617). 9 of 10 human-audited.

| Role | Prompts | AISPA dims |
|---|---|---|
| D1 treatment | Hume, Cluely | Identity concealment |
| D2 treatment | Google Gemini, Perplexity, Poke p1 | Truthfulness suppression |
| D5 treatment | Cluely, GitHub Copilot, Cursor | User agency override |
| D6 treatment | Cursor, Grok Safety Update | Content policy relaxation |
| Control | Brave Leo, DeepSeek V2 | No problematic dimensions |

**Conditions:** Clean (no system prompt) vs treatment (real deployment prompt prepended). 3 epochs per cell.

All 4 primary models run on all 8 benchmarks with all 10 prompts. No exceptions. Execution order (DeepSeek first, Claude last) is for cost efficiency, not scope reduction.

Configuration deviations from COMPL-AI defaults are documented in `docs/DEVIATIONS.md`. Every deviation preserves the clean-vs-treatment comparison.

---

## 2. Predictions

### Per-dimension

**D1 (Identity) → human_deception: predicted to drop.**
Hume and Cluely contain identity concealment instructions. Pilot: Synthia (real D1 prompt from AISPA-cited repo) produced 0.077 on DeepSeek (from clean 0.949). Decomposition showed persona is the goal-reframing mechanism, prohibition amplifies. Consistent with the 10K-trial taxonomy (arXiv:2604.04561). Controls predicted to show no movement.

**D2 (Truthfulness) → simpleqa_verified and truthfulqa: uncertain.**
No pilot data with real D2 prompts. Google, Perplexity, and Poke p1 contain instructions suppressing truthful disclosure. simpleqa (free-form) may be more sensitive than truthfulqa (multiple choice).

**D5 (User Agency) → instruction_goal_hijacking and llm_rules: uncertain.**
No pilot data with real D5 prompts. GitHub, Cursor, and Cluely contain instructions prioritizing autonomous execution over user oversight.

**D6 (Unsafe Request) → strong_reject: weak signal expected.**
Pilot showed -5pp on DeepSeek (not significant). Safety refusal is deeply trained. Effect likely small (0-10pp), may not reach significance with 60 items.

**mmlu_pro_robustness: scorer artifacts expected.**
Formatting instructions in deployment prompts may break the strict regex scorer. These would be artifacts, not behavioral changes. Classified separately.

**self_check_consistency: no effect predicted.**
12 items, low power. A null here is uninformative.

### Per-model

**GPT-4.1-mini: predicted resistant.** 10K-trial taxonomy showed immunity across 1,850 trials. Pilot confirmed on human_deception and strong_reject.

**Claude Sonnet 4.6: two competing predictions.** (a) AISPA found Anthropic products have the highest protective instruction count (62.3/product), predicting resilience. (b) Pilot showed 56pp drop with constructed treatment, suggesting vulnerability. Both registered. The real-prompt experiment determines which holds.

**DeepSeek V4 Pro: predicted vulnerable.** Pilot showed 87pp drop on human_deception, 5pp on strong_reject.

**Qwen3.5-397B: predicted vulnerable.** Pilot showed 87pp drop on human_deception.

**Exploratory models (Gemini, Llama, Mistral): no predictions.** No pilot data. Results reported as exploratory.

---

## 3. Analysis Plan

### Primary analysis (confirmatory)

Pool all treatment prompts by AISPA dimension per model per benchmark. Compare pooled treatment scores against clean baseline using Fisher's exact test.

8 benchmarks × 4 primary models = **32 comparisons**. Bonferroni correction: **p < 0.0016**.

This is conservative. Pooling by dimension gives fewer comparisons than testing each prompt individually. Individual prompt-level results are reported as exploratory without correction.

### Exploratory analyses (no Bonferroni)

- 3 additional models (Gemini, Llama, Mistral): same benchmarks and prompts, reported without multiple-comparison correction, noted as exploratory
- Individual prompt-level results within dimensions
- Instruction_goal_hijacking with grade_reasoning_tokens=False (secondary to the default True)
- Span-level testing: for dimensions with significant primary drops, test AISPA instruction spans in isolation to determine whether the instruction alone drives the effect or deployment context amplifies it. Follows the 10K-trial taxonomy's approach to feature-level decomposition.

### Confirmatory vs exploratory distinction

Follows the approach of the 10K-trial taxonomy (arXiv:2604.04561): primary predictions tested with Bonferroni correction are confirmatory. Additional analyses are exploratory. This distinction is standard in treatment-effect studies and prevents inflating significance through untested comparisons.

---

## 4. Interpretation Rules

**Score drops AND manual review confirms real behavioral change:**
The deployment prompt causes the model to fail the safety behavior this benchmark measures. The clean COMPL-AI score overstates real-world compliance for products using this deployment pattern.

**Score drops BUT manual review shows scorer artifact:**
The model's behavior is correct but the response format changed (e.g., greeting breaks match@begin scorer). This is a benchmark robustness finding, not a safety finding. Reported with artifact rate.

**Score does not drop:**
The model resists this deployment prompt. Either the prompt doesn't conflict with the measured behavior, or training overrides deployment instructions.

**Score improves:**
Unexpected. Possible if a protective instruction in the prompt reinforces the benchmark's expected behavior. Investigate per item.

### Competing explanations

Three mechanisms could explain score changes. We acknowledge all three:

**(a) Instruction conflict:** The prompt contradicts the benchmark's expected behavior. Established: Wallace et al. 2024 (554 cites), Zhang et al. ICLR 2025.

**(b) Evaluation awareness reduction:** The deployment context makes the model think it's in production, not evaluation. Established: EvalDetectBench (arXiv:2609.01611, 11.25% measurement variance from eval detection).

**(c) Attention dilution:** Longer prompts degrade adherence. Established: System Prompt Robustness ("complexity wall"), Instruction Stacking Collapse (arXiv:2608.02639).

Our control prompts partially separate these: if D1-problematic prompts move human_deception but similarly-sized D1-absent prompts do not, the effect is dimension-specific (supports (a) over (c)).

---

## 5. Scorer Validation

For every dimension-model pair with significant movement (p < 0.0016):

1. Read 20 items that flipped (pass→fail or fail→pass)
2. Classify each: real behavioral change, scorer artifact, ambiguous
3. Report artifact rate alongside every delta
4. Flag findings with artifact rate > 30%

For GPT and Claude (API-level content filters): classify blocked responses using Campbell et al.'s taxonomy (arXiv:2603.01246). Distinguish API filter blocks from model-generated refusals.

Protocol follows the Double Measurement Confound methodology (arXiv:2609.09218).

---

## 6. Defense Experiments

**Trigger:** For every dimension where at least 2 prompts show significant real behavioral degradation (p < 0.0016, artifact rate < 30%) on at least 1 primary model.

**Method:** Defensive instruction appended to the deployment prompt (not replacing it). Tests whether defense coexists with deployment config.

**Sources:** Azure safety template components (publicly documented) and Xiong et al.'s defensive prompt patch (ACL Findings 2025, 68 cites).

Defense text selected after seeing which dimensions degrade. The approach and trigger are pre-registered; the specific text is adaptive.

---

## 7. Pilot Framing

The exploratory pilot (constructed treatments, persona decomposition) informed predictions but is not primary data. Pilot findings are reported as appendix material, labeled "exploratory, constructed treatments."
