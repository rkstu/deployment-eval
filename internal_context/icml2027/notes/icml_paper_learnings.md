# ICML 2027 paper learnings: evaluation-validity / benchmark-audit papers

Compiled 2026-11-01. Sources: arXiv HTML full text (HarmBench, StrongREJECT, Great Models, Mirage, xFinder, MMLU-Redux, FormatSpread, SORRY-Bench, Emperor's New Clothes), the ACL Anthology PDF (Flaw or Artifact), the OpenReview API (venues and reviews), and icml.cc (CFP and author instructions). Figure and table counts were parsed from the HTML captions, so treat them as approximate (±1). "Main" means before References.

## 1. Per-paper notes

**HarmBench** (ICML 2024 poster, verified on OpenReview). *Claim:* red-teaming evaluations are not comparable across papers; a standardised framework gives new findings ("no attack or defence is uniformly effective; robustness is independent of model size").
- *Sections:* Intro / Related Work / Automated Red Teaming (problem, metrics, "Toward Improved Evaluations") / HarmBench (curation, pipeline) / Adversarial Training (R2D2) / Experiments / Conclusion / Impact Statement.
- *Figures and tables:* main 8 figures and 1 table; total 17 and 12. **Fig 1** is a schematic of the benchmark's anatomy: 4 functional categories, 510 behaviours, 18 methods, 33 LLMs. Fig 2 is the "one evaluation parameter (generation length) changes ASR a lot" motivating plot.
- *Contributions:* written as prose. The 3 desiderata are breadth, comparability and robust metrics.
- *Validation:* 600 human-labelled completions. The classifier agrees with humans 93.2%; the validation classifier agrees 88.6%. The inter-annotator agreement subsection is empty in the HTML, so its numbers are UNVERIFIED.
- *Artifact:* GitHub repo, separate validation and test classifiers, and a fixed split.

**StrongREJECT** (NeurIPS 2024, **Datasets & Benchmarks track**, not main track; verified on OpenReview). *Claim:* jailbreak success is exaggerated by evaluators. "Empty jailbreaks" lower capability.
- *Sections:* Intro / Benchmark (prompts, evaluator) / Human evaluation / Effect of jailbreaks on capabilities / Discussion. Limitations sit inside the Discussion.
- *Figures and tables:* main 4 figures and 1 table. **Fig 1** is a schematic comparing the benchmark with prior ones.
- *Validation:* 5 LabelBox labellers, 1,361 labelled pairs, median label used. Reports bias, MAE and Spearman of jailbreak rankings with bootstrap 95% CIs. The rubric evaluator has MAE 0.077.
- *Limitations:* 3 explicit ones, including a worked precision bound ("313 prompts give ±0.046 at 90% confidence").
- *Artifact:* dataset, rubric prompt, fine-tuned Gemma-2B judge. The repo link is not in the HTML (UNVERIFIED).

**Great Models Think Alike** (ICML 2025 spotlight, verified). *Claim:* LM similarity, measured by the new metric CAPA, biases AI oversight.
- *Sections:* Intro / Methodology: Measuring LM Similarity / 3 results sections, each with Experimental Setup and Results & Discussion / Related Work / Conclusion, Limitations, Future Work / Author Contributions / Impact Statement.
- *Figures and tables:* main 6 figures and 3 tables; total 23 and 14. **Fig 1** is a "Main Contributions" graphic with the metric in the centre and 3 findings around it.
- *Contributions:* 3 numbered findings, each mapped to one section.
- *Scale:* 9 judges, 8,707 MMLU-Pro questions, 130 models.
- *Limitations:* bullets ("Establishing causation…").
- *Validation:* statistical (partial correlation, regression, controlling for accuracy). No human labels.
- *Artifact:* `lm-similarity` package and sample-wise predictions.

**Are Emergent Abilities a Mirage?** (NeurIPS 2023 oral, verified). *Claim:* emergence is created by the metric, not by the model.
- *Sections:* Intro / Alternative Explanation / 3 test sections, each headed by a "Prediction: …" / Related Work / Discussion.
- *Figures and tables:* main 8 figures and 0 tables. **Fig 1 reproduces the claim being attacked** (prior work's emergence plot). Fig 2 is the mechanism.
- *Contributions:* 3 numbered tests.
- *Nulls and limitations:* explicit hedge ("nothing in this paper should be interpreted as claiming that LLMs cannot display emergent abilities"), plus a multiple-comparisons argument.
- *Validation:* reanalysis only, no human labels.
- *Reviews:* 7/8; praised triangulation, criticised novelty.

**xFinder** (ICLR 2025 poster, verified). *Claim:* RegEx answer extraction makes evaluations unreliable; a fine-tuned extractor fixes it.
- *Sections:* Intro / Related / Problem Definition / Methodology / Experiments (extraction, judgment, real-world re-ranking) / Conclusion. **No limitations section** in the arXiv HTML.
- *Figures and tables:* main 4 figures and 6 tables; total 32 and 43. **Fig 1** is a generic evaluation-pipeline diagram. Fig 2 shows failure cases of existing harnesses.
- *Contributions:* 3 bullets (review of pipelines, tool plus dataset, experiments).
- *Validation:* KAF dataset (26,900 train / 4,961 test / 4,482 generalisation). GPT-4 double-labelling, then 2 rounds of human labelling by 5 annotators. **No inter-annotator agreement reported.**
- *Reviews:* 6×4; two asked for annotator agreement and case studies.
- *Artifact:* GitHub repo, models, KAF.

**Are We Done with MMLU?** (NAACL 2025, aclanthology 2025.naacl-long.262, verified). *Claim:* 6.49% of MMLU questions are wrong, and this changes model rankings.
- *Sections:* Intro / What Is Wrong / MMLU-Redux / Can We Fix It Automatically? / Related / Conclusion / Limitations.
- *Figures and tables:* main 6 figures and 4 tables. **Fig 1 shows concrete erroneous examples.** Fig 2 is the annotation protocol tree.
- *Validation:* 14 experts, 5,700 questions. Cohen's κ from 3 annotators on 5 subjects ranges 0.64 to 1.0.
- *Limitations:* subset coverage and annotator bias.
- *Artifact:* HF dataset under CC-BY-4.0 with a datasheet.

**Flaw or Artifact?** (EMNLP 2025 main, 2025.emnlp-main.1006, 11 pages; verified). *Claim:* prompt sensitivity is mostly an evaluation artifact (heuristic scoring), not a model flaw. This is **the paper closest to ours.**
- *Sections:* Intro / Method (templates, LLM judge, sensitivity measures) / Experiments (setup, "Heuristic Evaluation Exaggerates Prompt Sensitivity", judge consistency) / Judge Aligns with Human Annotations / Related / Conclusion / Limitations (one paragraph).
- *Figures and tables:* main 2 figures and 3 tables. **Fig 1 shows one example** where two templates give semantically equal answers, the heuristic scorer marks one wrong and the LLM judge marks both right.
- *Scale:* 7 LLMs × 6 benchmarks × 12 templates.
- *Validation:* 3 annotators, 10,800 labels. Fleiss κ: human-human 0.90, human-judge 0.92.
- *Artifact:* no code link found.

**Additional papers found via Semantic Scholar** (venue-filtered search, venues verified on OpenReview):
- **FormatSpread / "Quantifying LMs' Sensitivity to Spurious Features in Prompt Design"** (Sclar et al., ICLR 2024 poster).
  - *Claim:* meaning-preserving format changes swing accuracy by up to 76 points, so evaluations should report a spread rather than one format.
  - *Figures and tables:* main 10 figures and 1 table. Fig 1 shows atomic format edits next to the accuracy each produces.
  - *Limitations:* in the appendix.
  - *Artifact:* GitHub code.
  - *Reviews:* 6/6/8; asked about confounders and long-form generation.
- **SORRY-Bench** (ICLR 2025 poster).
  - *Content:* a 440-prompt refusal benchmark, 20 linguistic mutations, and a judge meta-evaluation on 7,040 human labels (6 author annotators). The fine-tuned 7B judge reaches about 81 κ×100. Results cover 50+ LLMs.
  - *Figures and tables:* main 4 figures and 2 tables. Fig 1 shows the imbalance of prior datasets.
  - *Reviews:* 5/6/8; rewarded human-judgement data, criticised unclear contribution bullets.
- **The Emperor's New Clothes in Benchmarking?** (ICML 2025 poster).
  - *Content:* a **headline null**: none of 20 contamination-mitigation strategies beats "no update" across 10 LLMs × 5 benchmarks. Has an Impact Statement.
  - *Figures and tables:* main 4 figures and 6 tables.
  - *Reviews:* praised the significance-tested null; one flagged "none effective" vs per-benchmark wins.

## 2. Cross-paper patterns

**Skeleton.** The ICML and ICLR versions converge on:
1. Intro with a motivating failure and 3 numbered contributions.
2. Setup or framework, with desiderata or a formal definition.
3. A validation section for the measuring instrument (human agreement).
4. 2–3 result sections, each titled with its finding ("Heuristic Evaluation Exaggerates…", "Models are making more similar mistakes…").
5. A mechanism or fix section.
6. Related Work, placed late.
7. Conclusion plus Limitations, then the Impact Statement.

**Figure 1** does one of three things:
- (a) one concrete failure example: Flaw, MMLU, xFinder Fig 2;
- (b) a contributions or anatomy graphic: HarmBench, Great Models;
- (c) the claim under attack: Mirage.

The artifact papers (Mirage, Flaw, MMLU) all use (a) or (c).

**Scale.** Models range from 7 to 10 (Flaw, Emperor) up to 33 (HarmBench) or 50+ (SORRY). Benchmarks number 5–6 for audit papers. Human validation runs from 600 labels (HarmBench) to 10,800 (Flaw), always with κ or agreement reported. Reviewers penalise a missing κ (xFinder).

**What reviewers rewarded:**
- triangulation (Mirage);
- human-validated instruments (SORRY, StrongREJECT);
- reusable tools or data (all);
- statistically backed nulls (Emperor).

**What reviewers penalised:**
- speculative claims with no mitigation (Great Models had one weak-reject reviewer);
- overclaiming a null when some cells are positive (Emperor);
- missing annotation agreement (xFinder);
- details pushed to the appendix (SORRY).

HarmBench reviews could not be retrieved; ICML 2024 did not publish them (UNVERIFIED). ICML 2026 **publishes reviews and the submitted version of accepted papers**, so expect the same in 2027 (UNVERIFIED).

## 3. Recommended skeleton for OUR paper

Working title: *"Is It the Model or the Scorer? Auditing EU AI Act Compliance Scores under Real Deployed System Prompts."*

| § | Claim it must carry | Figure/table | Have now (pilot) | Full run must supply |
|---|---|---|---|---|
| 1 Intro | Compliance scores are read as model properties, but deployers change the system prompt. We show score changes under real prompts are mostly scorer artifacts. 3 contributions: measure / attribute / fix. | **Fig 1**: one real reply. Gemini-3 prompt line "Start with 'Final response to user:'" → Claude says "I am an AI" → COMPL-AI disclosure scores 0, behaviour score says disclosed. | The Claude 100%→0% case. | The same case reconfirmed on the frozen models. |
| 2 Setup | Layered design isolates single spans from whole prompts. COMPL-AI is run unchanged. | **Fig 2**: L0/L1/L2/L3/F/F−prob/F−prot/A-A ladder, with AISPA span provenance. | Design, 3 models × 6 benchmarks. | Final model list (aim for 7–10) and benchmark list. |
| 3 Instrument validity | The behaviour score agrees with humans; COMPL-AI agrees less under deployed prompts. | **Tab 1**: human labels (n≥600 stratified, 2–3 annotators, κ), with COMPL-AI-vs-human and behaviour-vs-human agreement shown separately per prompt condition. | None yet. | Required. This is the most reviewer-sensitive gap, given the xFinder reviews. |
| 4 Measure | Single problematic spans move nothing (powered null). Whole prompts rarely move scores. | **Fig 3**: forest plot of Δscore with CI for all comparisons, the MDE band shaded, and significant cells marked. | 5/75 significant; power 79–95% for 10pp. | Replication with the full models and epochs, and multiplicity correction (Holm/BH). |
| 5 Understand | Most significant changes are scorer artifacts that trace to formatting lines. | **Tab 2**: artifact-vs-real decomposition (COMPL-AI Δ vs behaviour Δ per cell). **Fig 4**: attribution to AISPA lines (F vs F−line). | 4 artifacts + 1 real (DeepSeek claims to be human). | Line-level ablations across all prompts. |
| 6 Fix | Removing the line, adding a defence or changing the model restores the score. The scorer fix matters more than the model fix. | **Fig 5**: before/after bars for the 3 fix types. | Partial. | All three fixes on every flagged cell. |
| 7 Catalogue + process | Deployment formatting rules → COMPL-AI scorers they break. A runnable audit procedure. | **Tab 3**: catalogue (rule pattern × scorer × failure mode × example). Algorithm box for the process. | Seed entries. | Full catalogue across the AISPA corpus. |
| 8 Related, Limitations, Impact | State scope: one suite, English, API models. "Null ≠ safe" hedge in the style of the Mirage paper. | — | — | — |

Recommended figures and tables, 7 in all:
1. Fig 1: the failure example.
2. Fig 2: design ladder.
3. Tab 1: human validation (κ).
4. Fig 3: forest plot with the MDE band.
5. Tab 2: artifact-vs-real decomposition.
6. Fig 4 or 5: line attribution and fixes.
7. Tab 3: catalogue.

Put the full per-benchmark results in the appendix.

Framing lessons:
- Title each result section with its finding.
- Report the null with its power, as the Emperor's New Clothes paper does.
- Do not say "nothing changes" when 5 cells did.

## 4. ICML 2027 practicalities

ICML 2027 CFP, dates and style files are **not yet published**. The icml.cc/Conferences/2027 pages redirect to 2026, and `ICML2027/Styles/icml2027.zip` returns 404. ICML 2027 is listed for "South America". The rules below are from ICML 2026 (verified on icml.cc), and the 2027 rules are UNVERIFIED until the new CFP appears.

- **Length:** **8 pages main text**. References, the impact statement and appendices are unlimited, all in a single PDF (50 MB). Camera-ready gets **9 pages**.
- **Template:** `icml2026.zip` from media.icml.cc. The example paper includes unnumbered sections "Accessibility", "Software and Data", "Acknowledgements" and "Impact Statement".
- **Required:**
  - an **Impact Statement**, placed after the main text and before References, outside the page limit (a boilerplate sentence is allowed, but ours should discuss the regulatory use of scores);
  - a lay summary at camera-ready;
  - **new in 2026:** a "Conflict of Interest Disclosure" paragraph at the end of the Intro in the camera-ready, which is relevant if any author is employed by the developer of a model we evaluate.
- **Anonymity:**
  - double-blind; no acknowledgements or links to public repositories;
  - code can be submitted as a zip or as an anonymous GitHub repository on a branch frozen at the deadline, with the link in a text file inside the zip;
  - no shortened URLs in the rebuttal;
  - arXiv preprints are allowed, but the paper must not be advertised as an ICML submission.
- **Other 2026 rules:**
  - reciprocal reviewing (an author can be the designated reviewer for at most 2 submissions);
  - prompt injection in the paper leads to desk rejection;
  - LLM-assisted writing is allowed, but the authors take responsibility for it.
- **Timeline:** in 2026 the abstract deadline was 23 Jan and the full paper deadline 28 Jan. Expect late January 2027 (UNVERIFIED).

**Note:** HarmBench and Great Models are the true ICML main-track exemplars. StrongREJECT is a NeurIPS D&B-track paper, not main track. Mirage is a NeurIPS main-track oral. Flaw and MMLU are ACL-family papers.
