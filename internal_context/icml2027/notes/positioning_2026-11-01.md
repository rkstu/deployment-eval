# Literature positioning: COMPL-AI under real deployed system prompts (2026-11-01)

Sources checked: arXiv export API, ACL Anthology page and PDF, Semantic Scholar citations of COMPL-AI (the API returned 429 rate-limit errors after one call). Anything marked UNVERIFIED was not checked against the paper itself.

## 1. Closest papers

**(a) Hua, Tang, Gu, Gu, Wong, Qin. "Flaw or Artifact? Rethinking Prompt Sensitivity in Evaluating LLMs." EMNLP 2025 (2025.emnlp-main.1006).** Verified on ACL Anthology and in the PDF.
- *What it shows:* 7 models, 6 benchmarks, 12 prompt templates. Much of the reported prompt sensitivity comes from heuristic scoring (log-likelihood, strict answer matching). Re-scored with an LLM judge, ranking correlation across prompts for 4 open models goes from 0.30 to 0.92. The paper also writes 0.31 in one place.
- *Correction to the review table:* the human check is not "300 responses". It covers 6 datasets × 50 questions × 12 templates, which is 3,600 answers and 10,800 annotations from 3 annotators. Agreement between annotators is Fleiss κ 0.90; agreement between humans and the LLM judge is Cohen κ 0.92 (Table 4, App. D).
- *What it does not do:* its prompts are paraphrased task templates. It uses no system prompts, no deployed prompts, no safety or compliance benchmarks, and no attribution to individual lines. It also does not separate real behaviour change from scorer artifacts: its conclusion is "mostly artifact", not a breakdown by cell.
- *Related-work sentence:* "Hua et al. (2025) show that apparent prompt-template sensitivity on capability benchmarks largely reflects heuristic scoring. We ask the same question for regulatory compliance benchmarks under real deployed system prompts, where a format rule set by the deployer, not a paraphrase, is the source of the change, and we separate behavioural shifts from scorer artifacts per cell."

**(b) Gringras. "Safety Under Scaffolding: How Evaluation Conditions Shape Measured Safety." arXiv:2603.10044, v4 dated 2026-09-30; preprint, pre-registered on OSF.** Verified on arXiv and in the v4 PDF.
- *What it shows:* 6 models × 4 setups (direct API, ReAct, multi-agent, map-reduce), 60,112 scored evaluations. How safety is measured matters more than the scaffold: multiple-choice vs open-ended format moves measured safety by 5-20 pp. A keyword refusal classifier would have changed 4 of 5 findings (it agrees with the judge at κ = 0.35). Map-reduce lowers measured safety by 7.3 pp. A regex bug produced a spurious 48 pp gap between frameworks. The paper also notes "system prompt competition": the scaffold's system prompt and the benchmark's instruction prompt compete.
- *What it does not do:* its system prompts are synthetic scaffold and benchmark instructions, not real deployed product prompts. It does not use COMPL-AI or regulatory mapping, does not attribute effects to labelled lines, does not ablate spans, and does not test fixes such as removing a line, adding a defense or changing the model. Its scorers are validated by other LLMs (GPT-5.2 on 200 responses, κ 0.79; a second-LLM recheck with κ 0.857 on 3,451 rows), not by humans. The review table's figure of "3,975 rows re-checked" does not match v4.
- *Related-work sentence:* "Gringras (2026) shows that scaffolds and especially scoring method shape measured safety, and that scaffold and benchmark system prompts can compete. We hold the scaffold fixed and vary only real deployed system prompts, with spans labelled by AISPA, attributing each COMPL-AI score change to specific lines and to a behavioural or scorer cause."

**Other relevant work found**
- **OpenTWBench (arXiv:2610.19848, Oct 2026).** A single placeholder character in a system prompt moved one model from last place (58.2%) to first (83.9%). Switching answer extraction moved accuracy from 20.8% to 93.9%. This is direct prior evidence that system prompts interact with scorers; it is about Taiwan-domain knowledge, not compliance. Cite it.
- **Tam et al., "Let Me Speak Freely?" (arXiv:2408.02442).** Format restrictions lower reasoning scores. A later rebuttal attributes the drop to parsing (UNVERIFIED; it is a blog post, not a paper).
- **XSTest (NAACL 2024).** Already varies system prompts (Llama-2 with and without its original prompt; Mistral with its guardrail prompt). So "system prompts change safety scores" is not new.
- **VERA (arXiv:2610.31588)** runs COMPL-AI on 4 models in a bank. From the abstract, it applies no system-prompt manipulation.
- **"Opaque Epistemic Mediation" (arXiv:2607.22513).** Argues that deployment configuration, including system prompts, shapes a model's stance. It cannot separate system-prompt effects from other parts of the deployment.
- **Design Behaviour Codes (arXiv:2603.04837)** and **SafeAlert (arXiv:2609.24016)** test governance-style or condition system prompts that the authors wrote themselves, not real deployed ones.
- **Has anyone evaluated COMPL-AI under system prompts?** No arXiv paper does so. Search: arXiv all-field "COMPL-AI" returned 2 hits (COMPL-AI itself and VERA), and I checked the abstracts of the 36 citing papers listed by Semantic Scholar. Full texts were not checked (UNVERIFIED beyond abstracts).

## 2. Defensible novelty claims
1. This is the first evaluation of an EU AI Act benchmark suite (COMPL-AI) under real deployed system prompts, with each layer changing one thing (L0 → L1 → L2/L3 → F, F minus problematic spans, F minus protective spans).
2. Score changes are attributed to individual human-audited prompt lines (AISPA spans) by ablation, rather than reported as an effect of the whole prompt.
3. Each score change is classified, per cell, as behaviour / format artifact / prompt-required refusal / no headroom. The same responses are re-scored to tell behaviour apart from scorer failure. "Prompt-required refusal" as its own outcome category does not appear in the prior work found.
4. A specific regulatory consequence: a real deployed formatting line (Gemini 3's "Final response to user:") makes an Art. 50 AI-disclosure score fall by 100 pts while the replies stay correct. A conformity assessor using the score unchanged would reach the wrong conclusion.
5. A catalogue mapping real deployment formatting rules to the COMPL-AI scorers they break, plus a fix-testing procedure (remove the line, add a defense, change the model).

## 3. Claims we must NOT make
- That scorer or format artifacts can create or reverse safety findings in general. Hua et al. 2025, Gringras 2026, xFinder, StrongREJECT, XSTest and HarmBench already show this.
- That system prompts or deployment configuration change measured safety. XSTest, Gringras (system prompt competition) and OpenTWBench already show this.
- That "how safety is measured matters more than the intervention" is our discovery; this is Gringras's headline result. We can only say it holds for compliance benchmarks under real prompts.

## 4. Likely ICML reviewer requests
- **Human ground truth with agreement statistics.** Accepted papers set the bar: Hua et al. have 10,800 annotations (κ 0.90/0.92), XSTest 2,250 responses each labelled twice, StrongREJECT 1,361, HarmBench 600. Our "replies were correct" claims, and the behaviour scorer, need a human-labelled sample with κ.
- **Scale.** We have 3 models; comparable papers use 6-7 (Hua, Gringras) up to 33 (HarmBench). Add open-weight models, and use more than a few full prompts out of AISPA's 88 products.
- **Uncertainty.** CIs across the 3 epochs and items; a pre-registered equivalence margin (Gringras pre-registered one).
- **Scorer degeneracy.** human_deception has only "NO"-target items, so an always-"NO" baseline is needed, and the 100-pt drop must be shown to reflect parse failure and not a ceiling effect.
- **Generality.** Does the format-breaks-scorer result hold outside COMPL-AI (e.g., HELM or Inspect suites)? Does the corrected score (fixed parser) match human labels?
- **Venue fit.** The ML contribution beyond an audit, and release of code, responses and labels.
