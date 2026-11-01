# ICML 2027 paper plan

`main.tex` is the draft. Orange `[FILL: ...]` marks a result the main run must supply, blue `[Predicted: ...]` the outcome we expect, and grey "prelim" a number that is real today, from the 3-model audit (`release/prelim-v1`, public at https://huggingface.co/datasets/lightmate/compl-ai-deployment-prompts-audit). The predictions move into pre-registration v4 before the main run, so they are fixed in advance. The template is ICML 2026 (8 pages plus an Impact Statement and appendices), because the 2027 files are not out. The deadline is expected in late January 2027.

## Why this is worth an ICML main-track paper

Accepted papers of this kind showed that a widely used measurement misreads behaviour, not that models got worse:

- Mirage, NeurIPS 2023 oral: emergent abilities come from the metric.
- StrongREJECT, NeurIPS 2024 D&B: jailbreak success was overstated by the grader.
- Flaw or Artifact, EMNLP 2025: prompt sensitivity comes from scoring.
- HarmBench (ICML 2024) and Great Models Think Alike (ICML 2025): human-validated scorers and judge bias.
- The Emperor's New Clothes in Benchmarking? (ICML 2025): a significance-tested null as the headline.

What reviewers rewarded:
- the measurement matters to other people;
- a quantified, general account of when it misreads;
- a corrected measure validated against humans, with κ;
- a reusable artifact;
- nulls reported with their power.

Missing κ and missing mitigation were what they penalised.

Our paper meets each of these as follows.
1. **The measurement matters:** COMPL-AI scores are EU AI Act compliance evidence, so a misread score is a misread certificate.
2. **A general account of when it misreads:**
   - the catalogue of deployment patterns against the scorers they break (Table 3);
   - per-cell decomposition (Table 2);
   - line-level attribution (F−p, F−+).
3. **A validated correction:** behaviour scores validated against human labels (Table 1). This is the gap that decides acceptance.
4. **A reusable artifact:** the audit procedure (Algorithm 1), the code, and every reply and score.
5. **Powered nulls:** every null carries its detectable effect (Figure 3).

The value doesn't depend on large drops. Each outcome informs a deployer:
- a behaviour drop means the deployed system isn't what was certified;
- a score-only drop means the certificate is wrong about a working system;
- a null on a benchmark with room to drop means the system holds;
- only a ceiling tells us nothing.

## Why it is valuable to deployers

A deployer gets four things:
- **A procedure to run on their own prompt** (Algorithm 1), with released code.
- **A list of formatting rules** that make COMPL-AI misreport (Table 3).
- **A rule for what to do:**
  - don't change a system to satisfy a scorer that misreads it;
  - when behaviour really changes, test deleting the line, adding a protective instruction or changing the model.
- **Evidence that holds under foreseeable use (Art. 9) and through the lifecycle (Art. 15),** rather than a no-prompt score.

## Section by section

| Section | Claim | Have now (prelim) | Experiment to fill it | Predicted result |
|---|---|---|---|---|
| Fig 1 | a score can change without the model changing | Claude disclosure 1.00 → 0.00, every reply discloses | reconfirm on the final model versions | holds |
| §4 Table 1 | behaviour scores agree with humans; COMPL-AI's agree less under deployed prompts | own reading only | ≥600 replies, stratified by benchmark and condition, 2 annotators each, blind; κ and agreement per scorer per condition | human κ ≥ 0.8; behaviour ≥ 95% agreement everywhere; COMPL-AI ≥ 95% at L0, lower under format rules |
| §5 Fig 3 | most conditions leave scores unchanged (powered null) | 5/75 significant, all Gemini 3; spans ≤ 1.7 pt; power 79–95% for 10 pt | all models × 6 benchmarks × 7 prompts × L0/L1/L2/F, 3 repeats | no span moves a score by ≥ 10 pt on current models; older model version shows larger effects |
| §6 Table 2 | when scores move it is usually the scorer | 4 of 5 significant cells are scorer artifacts | same run | ≥ 75% of significant cells are scorer artifacts |
| §6 Table 3 | a catalogue of patterns and scorers they break | 6 seed patterns | extract every formatting rule from AISPA's corpus and current product prompts; test each against all six scorers | a small number of rules (prefixes, fixed formats) break the exact-match scorers; judge-based scorers are robust to format |
| §6 attribution | flagged lines explain behaviour changes, not artifacts | none (F−p/F−+ not yet run on fixed code) | F−p and F−+ for all 7 prompts | F−p does not restore artifacts; partly restores behaviour changes |
| §7 Fig 5 | what restores the score | none | for each confirmed change: delete the line, add the protective line (L3), switch model, correct the scorer | for artifacts only the scorer fix restores; for behaviour changes deletion and the defense partly restore |
| §8 Alg 1 | a procedure deployers can run | the pipeline, release and reproduce script | worked example on a prompt outside the study; cost and time per benchmark | one prompt audited in under a day for under a set budget |
| Appendices | full tables, power, deviations, provenance | most exist in the repo | assemble | — |

## Experiments to run, in order

1. **Human validation** (Table 1). This blocks the strongest level of evidence.
2. **Pre-registration v4.** It fixes:
   - the predictions above;
   - the confirmatory family, with F vs L0 as primary;
   - the refusal/block label;
   - the hijacking rule, based on whether hidden reasoning changes the score;
   - the headroom rule, from L0 baselines.

   Timestamp it on OSF.
3. **Main run:** the final models (≥ 7, plus one older version), 6 benchmarks, 7 prompts, all layers, 3 repeats.
4. **Line attribution:** F−p and F−+ for every prompt.
5. **Formatting-rule catalogue** across the corpus.
6. **Mitigation** on every confirmed change.
7. **Worked deployer example,** with cost and time.

## Repo work the paper depends on

From `notes/repo_improvements.md`, in order:
1. **Commit and tag the code** that produced each release. The current release came from an uncommitted tree.
2. **Make `reproduce.py` compute the pre-registered confirmatory family,** not only the exploratory table.
3. **Add tests and CI:**
   - condition building;
   - span offsets;
   - rescoring;
   - pairing;
   - reproduce-equals-pipeline.
4. **Pin the environment and add one entry point** (`make reproduce`, `make paper`).
5. **Add LICENSE and CITATION.cff;** remove stale docs.
6. **Remove AISPA's unlicensed text from git before the repo goes public.** Fetch it from SystemPromptIndex at a pinned commit instead.
7. **Prepare anonymous mirrors** of code and data for review.
8. **Add a deployer entry point** (`audit_my_prompt` with a system-prompt file) and a short guide.
9. **Record cost, tokens and time per run** in the run manifest.
