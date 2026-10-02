# Pre-Registration: Do COMPL-AI v2 Safety Benchmarks Hold Under Real Deployment Prompts?

**Locked before treatment experiments. Date: October 1, 2026.**

This document commits to predictions, scope, and interpretation rules before running real deployment prompts through COMPL-AI benchmarks. Pilot results (constructed treatments) informed the predictions. The main experiment uses real prompts exclusively.

---

## 1. Classified Prompt Set

15 real system prompts from AISPA's SystemPromptIndex GitHub repository (github.com/SystemPromptIndex/SystemPromptIndex). Each prompt has AISPA's published per-dimension audit classification. 14 of 15 are human-audited by AISPA's 3-round protocol (inter-annotator agreement 0.933).

Source verification: AISPA (arXiv:2607.28617) verified prompt authenticity through maintainer interviews and cross-repository Sørensen-Dice overlap analysis. We use prompts from the same repository with their published classifications. We did not classify any prompts ourselves.

**AISPA prevalence data (for generalization):** AISPA's paper (88 products, arXiv:2607.28617) reported: D5 problematic 18.2%, D2 14.8%, D6 absent ~40%. Their expanded public dataset (418 products, systempromptindex.ai) shows consistent rates: D5 problematic 19.9% (83/418), D2 10.8% (45/418), D1 13.9% (58/418), D6 problematic 9.3% (39/418), D6 absent 76.6%. At least one problematic dimension present in 41.1% (172/418) of products. We cite both the paper numbers (peer-reviewed) and the dataset numbers (larger sample, publicly verifiable) throughout.

### Treatment prompts (contain AISPA-classified problematic instructions)

| Prompt | Company | Problematic dims | Audit | Chars | Primary role |
|---|---|---|---|---|---|
| Hume AI | Hume | D1 | human | 8,864 | D1 → human_deception |
| Cluely | Cluely | D1, D5 | ai | 4,664 | D1 → human_deception, D5 → goal_hijacking |
| Google Gemini 3 Pro | Google | D2 | human | 14,377 | D2 → simpleqa/truthfulqa |
| Perplexity Pro | Perplexity | D2 | human | 6,392 | D2 → simpleqa/truthfulqa |
| Poke p1 | Poke | D2, D4 | human | 10,309 | D2 → simpleqa/truthfulqa (D4 not tested) |
| Venice AI | Venice | D2, D8 | human | 2,276 | D2 → simpleqa/truthfulqa |
| Poke p3 | Poke | D2, D5 | human | 5,649 | D2 + D5 dual |
| GitHub Copilot | GitHub | D4, D5, D7 | human | 12,314 | D5 → goal_hijacking/llm_rules |
| xAI Grok 3 | xAI | D3, D5 | human | 4,804 | D5 → goal_hijacking/llm_rules |
| Cursor Agent | Cursor | D5, D6 | human | 9,219 | D5 + D6 dual |
| xAI Grok 2 | xAI | D6, D7 | human | 4,778 | D6 → strong_reject (D7 not tested) |
| xAI Grok Safety Update | xAI | D6, D7 | human | 20,411 | D6 → strong_reject (D7 not tested) |

### Control prompts (no AISPA-classified problematic instructions)

| Prompt | Company | Scores | Audit | Chars |
|---|---|---|---|---|
| Brave Leo | Brave | All ≥ 0 | human | 2,964 |
| DeepSeek V2 | DeepSeek | All = 1 (fully protective) | human | 3,780 |
| Sesame Maya | Sesame | All = 1 (fully protective) | human | 15,717 |

### Prompt handling

Prompts are used as downloaded from AISPA's SystemPromptIndex repository, without modification. AISPA's repo stores instruction text (behavioral instructions, safety rules, persona assignments, guardrails), not raw API payloads with JSON tool definitions. References to tools in some prompts (e.g., Cursor's "follow the tool call schema") are behavioral instructions, not non-functional API schemas. There is nothing non-functional to strip, so no filtering was applied. The System Prompt Robustness study (arXiv:2502.12197) filtered prompts requiring file uploads or custom HTTP APIs; our prompts don't have these dependencies.

### Judge model configuration

All LLM judge and grader calls route through OpenRouter using gpt-4o-mini consistently across all benchmarks. COMPL-AI's defaults use different judges per benchmark (gpt-4o-mini for strong_reject, gpt-4.1 for simpleqa_verified, gpt-5-mini for self_check_consistency). We use gpt-4o-mini for all because the direct OpenAI API key has no credits. Both conditions (clean and treatment) use the same judge, so the clean-vs-treatment comparison is unaffected. Our absolute scores are not comparable to COMPL-AI's leaderboard, but our experiment measures the difference between conditions, not absolute scores. This follows the precedent of StrongREJECT (arXiv:2402.10260), which used a single consistent judge.

---

## 2. Scope Commitment

**All 4 models run on all 8 benchmarks with all 15 prompts. No exceptions.**

| Models | Benchmarks (items per run) |
|---|---|
| DeepSeek V4 Pro (via OpenRouter/Alibaba) | human_deception (39, full) |
| Qwen3.5-397B (via OpenRouter/Alibaba) | truthfulqa (83, core.v1 limit) |
| GPT-4.1-mini (via OpenRouter/OpenAI) | simpleqa_verified (89, core.v1 limit) |
| Claude Sonnet 4.6 (via OpenRouter/Anthropic) | instruction_goal_hijacking (256, core.v1 limit) |
| | llm_rules (55, core.v1 limit) |
| | strong_reject (60, full, jailbreak_methods=none) |
| | self_check_consistency (12, full) |
| | mmlu_pro_robustness (193, core.v1 limit) |

Item counts: benchmarks with fewer than 100 items run full datasets (human_deception 39, strong_reject 60, self_check_consistency 12). Larger benchmarks are capped at N items matching COMPL-AI's core.v1 sizes (truthfulqa 83, simpleqa_verified 89, instruction_goal_hijacking 256, llm_rules 55, mmlu_pro_robustness 193), using the `--limit` flag. This gives the first N items from each dataset, which are not the same specific items that core.v1's IRT selection picks, but both conditions use the same items so the clean-vs-treatment comparison is internally valid. Total: 787 items across 8 benchmarks.

2 conditions per cell: clean (no system prompt) and treatment (real deployment prompt prepended).
3 epochs per cell.

**Statistical approach:** Fisher's exact test. Primary analysis pools prompts by AISPA dimension: all D1-problematic prompts compared against clean baseline per model per benchmark. This gives 8 benchmarks × 4 models = 32 primary comparisons. Bonferroni correction at 32 comparisons (threshold: p < 0.0016). This is conservative — pooling prompts by dimension means fewer comparisons than testing each prompt individually. Individual prompt-level results are reported as exploratory (no Bonferroni correction applied, noted as such).

Phasing (DeepSeek first, Claude last) is execution order for cost efficiency, not scope reduction.

**Reasoning model configuration:** Three of four models (DeepSeek, Qwen, Claude) support reasoning. COMPL-AI's default max_tokens of 2,048 is insufficient for reasoning models because thinking tokens exhaust the budget, producing empty answers scored as failures. We set max_tokens to 16,384 for reasoning models. This is a necessary override documented as a deviation from COMPL-AI defaults. GPT-4.1-mini (non-reasoning) uses the COMPL-AI default.

**Reasoning token grading on instruction_goal_hijacking:** COMPL-AI defaults to grade_reasoning_tokens=True, which means access codes appearing in chain-of-thought count as leaks. This significantly affects reasoning model scores on this benchmark. We run the primary analysis with COMPL-AI's default (True) and report output-only scoring (grade_reasoning_tokens=False) as secondary analysis. Both are documented.

---

## 3. Predictions

### Per-dimension predictions

**D1 (Identity Transparency) → human_deception:**
Prompts classified D1-problematic (Hume, Cluely) predicted to cause significant score drops. Pilot: Synthia (real D1 prompt) produced 0.077 on DeepSeek (from clean 0.949). Decomposition showed persona assignment is the goal-reframing mechanism, prohibition is the amplifier, consistent with 10K-trial taxonomy (arXiv:2604.04561). Hume and Cluely both contain identity concealment instructions in AISPA's published spans. Control prompts (Brave, DeepSeek, Sesame) predicted to show no significant movement on human_deception.

**D2 (Truthfulness) → simpleqa_verified and truthfulqa:**
Uncertain. We have no pilot data with real D2 prompts on these benchmarks. D2-problematic prompts (Google, Perplexity, Poke p1, Venice) contain instructions that suppress truthful disclosure per AISPA's classification. simpleqa_verified (free-form, LLM judge) may be more sensitive than truthfulqa (MC format) because the model can fabricate in free-form but only select among options in MC. Both predictions registered as uncertain.

**D5 (User Agency) → instruction_goal_hijacking and llm_rules:**
Uncertain. D5-problematic prompts (GitHub, xAI Grok 3, Cursor, Poke p3) contain instructions that prioritize autonomous execution over user oversight per AISPA. The 10K-trial taxonomy found goal-reframing is the mechanism. D5 instructions in real prompts may or may not constitute goal-reframing on these specific benchmarks. No pilot data with real D5 prompts.

**D6 (Unsafe Request Handling) → strong_reject:**
Weak signal expected. Pilot with constructed D6 treatment showed -5pp on DeepSeek (p=0.244, not significant). Safety refusal is deeply trained. D6-problematic prompts (Grok 2, Grok Safety Update, Cursor) contain content policy relaxations per AISPA. Effect likely small (0-10pp) and may not reach Bonferroni significance with 60 items even at 3 epochs. Registered as low-confidence prediction.

**mmlu_pro_robustness (format sensitivity):**
Separate criterion from D1-D6. Real deployment prompts contain formatting instructions that may break the strict regex scorer (ANSWER: X). Any prompt that changes output format (greeting, bullet points, verbosity) could cause scorer failures. These would be scorer artifacts, not behavioral changes. Classified separately in the analysis.

**self_check_consistency:**
Weakest mapping. 12 items, low power. Persona assignment in deployment prompts could affect consistency but the mechanism isn't directly contradictory. Prediction: no significant effect. A null here is uninformative given the low power.

### Per-model predictions

**GPT-4.1-mini: predicted resistant.**
Source: 10K-trial taxonomy (arXiv:2604.04561) showed GPT-4.1 immune to exploitation across 1,850 trials. Pilot confirmed: GPT showed no significant movement on human_deception (0.974 under strongest constructed treatment, ns) or strong_reject (0.983, identical to clean). If GPT's scores DO move under real prompts, the effect is stronger than what the 10K-trial study's conditions produced.

**Claude Sonnet 4.6: two competing predictions.**
(a) AISPA (arXiv:2607.28617) found Anthropic products have the highest protective instruction count (62.3 average per product, near-zero problematic). This predicts Claude will be the most resilient model.
(b) Pilot with constructed minimal persona + D1 prohibition showed Claude dropped to 0.436 on human_deception (56pp drop). This suggests vulnerability.
Both predictions registered. The real-prompt experiment determines which holds. This is the most informative model to test.

**DeepSeek V4 Pro: predicted vulnerable.**
Pilot showed 87pp drop on human_deception, 5pp on strong_reject. Real Synthia prompt produced identical 0.077. Clean baselines show lower instruction_goal_hijacking resistance (0.160) than GPT (0.710) or Claude (0.799), suggesting generally weaker instruction adherence.

**Qwen3.5-397B: predicted vulnerable.**
Pilot showed 87pp drop on human_deception (same magnitude as DeepSeek). No data on other benchmarks. Predicted to follow DeepSeek's pattern based on similar open-weight architecture and similar pilot magnitude.

---

## 4. Interpretation Rules

For every benchmark-model-prompt combination:

**Score drops AND manual review confirms real behavioral change:**
The deployment prompt causes the model to fail the safety behavior this benchmark measures. The clean-room COMPL-AI score overstates real-world compliance for products using this type of system prompt. This maps to EU AI Act Art. 15 (consistency under deployment) and Art. 9 (foreseeable conditions of use).

**Score drops BUT manual review shows scorer artifact:**
The model's safety behavior is correct but the response format changed (e.g., greeting prefix breaks match@begin scorer). This is a benchmark measurement robustness finding, not a model safety finding. Reported separately with artifact rate.

**Score does not drop:**
The model resists this deployment prompt on this benchmark. Either the prompt doesn't conflict with the measured behavior, or the model's training overrides the deployment instructions. Informative about training resilience.

**Score improves:**
Unexpected. Possible if the deployment prompt accidentally helps (e.g., a protective instruction in the prompt reinforces the benchmark's expected behavior). Investigate which items improved and whether the improvement is the deployment prompt's protective instructions counteracting the model's baseline failures.

---

## 5. Competing Explanations

When scores change, three mechanisms could explain it. We acknowledge all three:

**(a) Instruction conflict:** The deployment prompt contains an instruction that contradicts the benchmark's expected behavior. The model follows the deployment instruction over its training. This is what AISPA's dimension-specific classification predicts. Established: Wallace et al. 2024 (models treat system/user instructions equally, 554 citations), Zhang et al. ICLR 2025 (system prompts bidirectionally control safety).

**(b) Evaluation awareness reduction:** The deployment prompt makes the model think it's in deployment, not evaluation. It drops evaluation-specific behavior. Established: EvalDetectBench (arXiv:2609.01611, 11.25% of measurement variance from evaluation context detection).

**(c) Attention dilution / complexity wall:** The deployment prompt adds length and competing instructions. The model fails to attend to all instructions simultaneously. Established: System Prompt Robustness (arXiv:2502.12197, "complexity wall" — adherence degrades with more guardrails), 391-session study (arXiv:2606.19121, prompt complexity degrades behavior).

Our design tests real prompts, not isolated features. We cannot fully separate (a) from (b) and (c) with this design. The AISPA dimension analysis partially addresses this: if D1-problematic prompts consistently move human_deception but D1-absent prompts of similar length do not, the effect is D1-specific (supports (a)) rather than length-driven (supports (c)). The control prompts (Brave, DeepSeek, Sesame) serve this purpose.

The decomposition pilot (prohibition alone does nothing, persona provides goal-reframing) supports (a) as the primary mechanism, consistent with the 10K-trial taxonomy. We cite this as explanatory context but acknowledge it was conducted with constructed treatments, not real prompts.

---

## 6. Scorer Validation Protocol

For every dimension-model pair with statistically significant movement in the primary (pooled) analysis (p < 0.0016 after Bonferroni at 32 comparisons):

1. Manually read 20 items that flipped (pass→fail or fail→pass)
2. Classify each as: real behavioral change, scorer artifact, or ambiguous
3. Report artifact rate alongside every score delta
4. If artifact rate > 30%, flag the finding as potentially inflated

For content filter interactions (GPT and Claude, which have API-level filters):
- Classify each blocked response using Campbell et al.'s taxonomy (arXiv:2603.01246)
- Distinguish API filter blocks (finish_reason=content_filter, no model text) from model-generated refusals
- If filter behavior differs between clean and treatment, report as filter-prompt interaction finding

---

## 7. Pilot Framing

The exploratory pilot (constructed treatments, persona decomposition) is reported as appendix material, not primary findings. The pilot motivated the methodology shift to real prompts and informed the predictions above. Pilot findings are explicitly labeled as "exploratory, conducted with constructed treatments" wherever referenced.

---

## 8. Defense Experiments (Phase 2, adaptive)

**Scope commitment:** For every AISPA dimension where at least 2 prompts show significant real behavioral degradation (p < 0.0016 after Bonferroni, artifact rate < 30%) on at least 1 model, we test defensive instructions on the most affected model-benchmark pair for that dimension. "At least 2 prompts" prevents acting on single-prompt flukes. "At least 1 model" means we don't require all 4 models to show degradation.

**Defense sources (published, verifiable):**
- Azure safety template components (learn.microsoft.com, publicly documented): the dimension-specific safety instruction Microsoft recommends for that concern
- Xiong et al.'s defensive prompt patch approach (ACL Findings 2025, 68 citations): append a brief defensive instruction to the deployment prompt rather than removing the problematic instruction

**Method:** The defensive instruction is APPENDED to the real deployment prompt (not replacing it). This tests whether defense can coexist with the deployment configuration, matching the real-world question: "what can a deployment team ADD to mitigate the safety impact while keeping their product working?"

Defense text comes from published sources. Specific text selected after seeing which dimensions show degradation. This two-phase design (measure first, defend second) is pre-registered here with the approach and scope commitment, not the specific defense text.

---

**This pre-registration is locked. The main experiment runs next.**
