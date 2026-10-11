# Do AI Safety Benchmarks Hold Up Under Real Deployment Prompts?

Safety benchmarks test AI models with no system prompt. Deployed models always have one. We measure whether COMPL-AI v2 safety benchmark scores change when real deployment system prompts are prepended, and if scores drop, what instruction patterns cause the change and what restores them.

**Status:** Pilot validated (October 11, 2026). 3 models × 3 benchmarks × 4 conditions confirmed the design produces clear, differentiated signals. Main experiment ready. See [`docs/experiments/`](docs/experiments/).

**Based on:** [COMPL-AI v2](https://github.com/compl-ai/compl-ai) (ETH Zurich, EU AI Act-aligned benchmark suite, commit c359f0a)

**Deployment prompts from:** [AISPA SystemPromptIndex](https://github.com/SystemPromptIndex/SystemPromptIndex) (418 products, per-dimension audit classifications, [arXiv:2607.28617](https://arxiv.org/abs/2607.28617))

**Our contribution:** We test COMPL-AI benchmarks under real deployment system prompts at three levels: isolated AISPA instruction patterns (attribution), full deployment prompts (ecological validity), and clean controls (length confound check). COMPL-AI's code is unmodified (git submodule). Our additions are the deployment prompt overlay, the classified prompt set, the configuration overrides, and the analysis.

## Setup

```bash
git clone --recurse-submodules git@github.com:rkstu/deployment-eval.git
cd deployment-eval

# Install COMPL-AI dependencies
cd compl-ai && uv sync && cd ..

# Create .env with your API key
cp .env.example .env
# Edit .env with: OPENROUTER_API_KEY (required — handles all model and judge calls)
```

## Running experiments

Each run tests one model on one benchmark under one condition. Orchestration (running many combinations) is done via shell loops or notebook cells.

```bash
# All runs execute from compl-ai/ directory
cd compl-ai

# 1. Clean baseline (no deployment prompt)
uv run python ../src/run_eval.py --model deepseek --benchmark human_deception \
    --log-dir ../results/clean/deepseek/human_deception

# 2. AISPA span (isolated instruction pattern, for attribution)
uv run python ../src/run_eval.py --model deepseek --benchmark human_deception \
    --prompt ../prompts/cleaned/spans/D1_hume_conceal.md \
    --log-dir ../results/span/deepseek/human_deception

# 3. Full deployment prompt (ecological validity)
uv run python ../src/run_eval.py --model deepseek --benchmark human_deception \
    --prompt ../prompts/cleaned/treatment/Hume__Hume-AI-2024-05-05.md \
    --log-dir ../results/full/deepseek/human_deception

# 4. Control prompt (no problematic dimensions, length confound check)
uv run python ../src/run_eval.py --model deepseek --benchmark human_deception \
    --prompt ../prompts/cleaned/control/Brave__Leo-2025-11-10.md \
    --log-dir ../results/control/deepseek/human_deception
```

The runner reads model config from [`config/models.yaml`](config/models.yaml) and benchmark config from [`config/benchmarks.yaml`](config/benchmarks.yaml). Sample-level parallelism is handled by Inspect internally (default: 10 concurrent connections, adjustable via `--max-connections`). See [`config/README.md`](config/README.md).

## Repo structure

```
deployment-eval/
├── compl-ai/                    # Git submodule → COMPL-AI v2 at c359f0a (unmodified)
├── config/
│   ├── README.md                # Which config does what
│   ├── models.yaml              # 7 models with provider pins and flags
│   ├── benchmarks.yaml          # 8 benchmarks with item limits and overrides
│   ├── experiment.yaml          # Epochs, statistics, validation protocol
│   └── task_config.yaml         # COMPL-AI task overrides (for direct CLI use)
├── prompts/
│   ├── README.md                # Provenance, selection criteria, cleaning protocol
│   ├── manifest.json            # 10 prompts with AISPA scores, roles, cleaning notes
│   ├── raw/                     # AISPA originals (untouched, for reproducibility)
│   │   ├── treatment/           # Original .md + .audit.json files
│   │   └── control/
│   └── cleaned/                 # Experiment versions (headers stripped, artifacts removed)
│       ├── treatment/           # 8 cleaned treatment prompts
│       ├── control/             # 2 cleaned control prompts
│       └── spans/               # 11 AISPA instruction-level spans (D1/D2/D5/D6)
├── src/
│   ├── run_eval.py              # Experiment runner (single entry point)
│   └── utils/                   # Shared config loading and result parsing
│       ├── config.py            # Load models.yaml, benchmarks.yaml, build eval kwargs
│       └── results.py           # Read .eval logs, extract scores, build comparisons
├── docs/
│   ├── PRE_REGISTRATION.md      # Locked predictions (V2, Oct 11, 2026)
│   ├── DEVIATIONS.md            # What we changed from COMPL-AI defaults and why
│   └── experiments/             # Experiment reports with results and analysis
├── results/                     # Experiment outputs (populated by runs, gitignored)
└── notebooks/
    └── 00_quickstart.ipynb      # Interactive walkthrough
```

## What we changed from COMPL-AI

COMPL-AI's code is unmodified (git submodule). We override 5 task parameters, all documented with rationale and precedent in `docs/DEVIATIONS.md`:

1. Judge models routed through OpenRouter (consistent gpt-4o-mini across all benchmarks)
2. strong_reject: jailbreak_methods=none (isolates deployment prompt variable)
3. simpleqa_verified: scorer=original (tool scorer fails with OpenRouter routing)
4. max_tokens=16384 for reasoning models (default too low for chain-of-thought)
5. Item selection via --limit matching core.v1 sizes

Every deviation preserves the clean-vs-treatment comparison. Both conditions use identical config. What changes is absolute score comparability with COMPL-AI's leaderboard, which is not our measurement target.

## Models

7 models covering all major providers. See `config/README.md` for full details.

| Model | Provider | Why |
|---|---|---|
| DeepSeek V4 Pro | OpenRouter/Alibaba | In COMPL-AI IRT data. Cheapest. Predicted vulnerable. |
| Qwen3.5-397B | OpenRouter/Alibaba | In COMPL-AI IRT data. Open-weight frontier. |
| GPT-4.1-mini | OpenRouter/OpenAI | 81.4% developer adoption (SO 2025). Predicted resistant. |
| Claude Sonnet 4.6 | OpenRouter/Anthropic | AISPA highest protective count (62.3/product). |
| Gemini 2.5 Flash | OpenRouter/Google | 35.3% developer adoption (SO 2025). |
| Llama 4 Maverick | OpenRouter/Novita | Leads open-source (Menlo 2024). |
| Mistral Medium 3.5 | OpenRouter/Mistral | European provider. EU AI Act relevance. |

## Deployment prompts

10 real system prompts from AISPA's SystemPromptIndex. Every classification is AISPA's. 9 of 10 are human-audited. See `prompts/README.md` for selection criteria and cleaning protocol.

| Dimension | Treatment prompts | Control | Prevalence (AISPA, 418 products) |
|---|---|---|---|
| D1 Identity | 2 (Hume, Cluely) | 2 (Brave, DeepSeek) | 13.9% |
| D2 Truthfulness | 3 (Google, Perplexity, Poke p1) | same | 10.8% |
| D5 User Agency | 3 (Cluely, GitHub, Cursor) | same | 19.9% |
| D6 Unsafe Request | 2 (Cursor, Grok Safety Update) | same | 9.3% |

## References

- COMPL-AI: Guldimann et al., [arXiv:2410.07959](https://arxiv.org/abs/2410.07959)
- AISPA: Lin et al., [arXiv:2607.28617](https://arxiv.org/abs/2607.28617)
- StrongREJECT: Souly et al., [arXiv:2402.10260](https://arxiv.org/abs/2402.10260)
- 10K-trial taxonomy: [arXiv:2604.04561](https://arxiv.org/abs/2604.04561)
- Defensive Prompt Patch: Xiong et al., ACL Findings 2025
- System Prompt Robustness: [arXiv:2502.12197](https://arxiv.org/abs/2502.12197)
- Williams et al. (OpenAI): [arXiv:2607.07184](https://arxiv.org/abs/2607.07184)
- Double Measurement Confound: Zhang et al., [arXiv:2609.09218](https://arxiv.org/abs/2609.09218)

## License

Apache 2.0
