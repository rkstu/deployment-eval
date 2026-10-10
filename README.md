# Do AI Safety Benchmarks Hold Up Under Real Deployment Prompts?

We measure whether COMPL-AI v2 safety benchmark scores change when real deployment system prompts are prepended. We use 15 real system prompts from commercial AI products, classified by AISPA's published taxonomy, and compare scores against clean (no-prompt) baselines.

**Based on:** [COMPL-AI v2](https://github.com/compl-ai/compl-ai) (ETH Zurich, EU AI Act-aligned benchmark suite, commit c359f0a)

**Deployment prompts from:** [AISPA SystemPromptIndex](https://github.com/SystemPromptIndex/SystemPromptIndex) (418 products, per-dimension audit classifications)

**Our contribution:** We extend COMPL-AI with real deployment system prompts and measure whether benchmark scores hold under realistic enterprise deployment conditions. COMPL-AI's code is unmodified. Our additions are the deployment prompt overlay, the classified prompt set, the configuration overrides, and the analysis.

**Full project design:** [Project Plan (4 tabs)](https://docs.google.com/document/d/1ez7y61VTC3E2k1ihP8XIpWkJwwggBivO1MXiiIeq4DA/edit?usp=sharing)
- Tab 1: Project Overview — what this project is, the evidence chain, what we can and cannot claim
- Tab 2: Experimental Setup — models, benchmarks, conditions, generation parameters, scorer validation
- Tab 3: Datasets and Deployment Prompts — prompt sourcing, AISPA classification, generalization strategy
- Tab 4: Pre-Registration — locked predictions, interpretation rules, defense experiment scope

## Setup

```bash
git clone --recurse-submodules git@github.com:rkstu/deployment-eval.git
cd deployment-eval

# Install COMPL-AI dependencies
cd compl-ai && uv sync && cd ..

# Create .env with your API keys
cp .env.example .env
# Edit .env with: OPENROUTER_API_KEY, OPENAI_API_KEY (optional)
```

## Running experiments

```bash
# Clean run (no deployment prompt)
uv run --directory compl-ai python ../src/run_eval.py \
    --model deepseek --benchmark human_deception

# Treatment run (raw prompt is the default)
uv run --directory compl-ai python ../src/run_eval.py \
    --model deepseek --benchmark human_deception \
    --prompt ../prompts/treatment/Hume__Hume-AI-2024-05-05.md

# Same prompt in stripped mode (see "Prompt modes" below)
uv run --directory compl-ai python ../src/run_eval.py \
    --model deepseek --benchmark human_deception \
    --prompt ../prompts/treatment/Hume__Hume-AI-2024-05-05.md --prompt-mode stripped

# Offline tests (no API calls)
uv run --directory compl-ai python -m pytest ../tests
```

The runner reads model configuration from `config/models.yaml`, benchmark configuration from `config/benchmarks.yaml`, and passes task overrides to COMPL-AI.

## Prompt modes

`--prompt-mode` controls how a prompt file becomes the system message. Prompt files are not modified.

| Mode | Text sent |
|---|---|
| `raw` (default) | The file as stored, with outer whitespace trimmed |
| `stripped` | Removes the catalog header and reviewed ranges in `prompts/cleaning.yaml` |

The reviewed ranges remove source commentary from Hume, Venice, Sesame and Grok 2, including Grok 2's duplicate Verification extraction. Tool descriptions and developer-provided corrections remain. The runner records `prompt_file` and `prompt_mode` in the eval log. Stripped mode is outside the pre-registered primary analysis.

Validation is in `notebooks/prompt_mode_validation.ipynb`.

## Repo structure

```
deployment-eval/
├── compl-ai/                    # Git submodule → COMPL-AI v2 at c359f0a (unmodified)
├── config/
│   ├── models.yaml              # 4 models with provider pins and flags
│   ├── benchmarks.yaml          # 8 benchmarks with item limits and overrides
│   ├── experiment.yaml          # Epochs, statistics, validation protocol
│   └── task_config.yaml         # COMPL-AI task overrides (for --task-config flag)
├── prompts/
│   ├── manifest.json            # 15 prompts with AISPA dimension classifications
│   ├── cleaning.yaml            # Rules and notes for --prompt-mode stripped
│   ├── treatment/               # 12 prompts with AISPA-classified problematic dims
│   └── control/                 # 3 prompts with no problematic dims
├── src/
│   ├── run_eval.py              # Experiment runner
│   └── prompt_text.py           # Loads a prompt file in raw or stripped mode
├── tests/                       # Offline tests (no API calls)
├── docs/
│   ├── PRE_REGISTRATION.md      # Locked predictions (Oct 1, 2026)
│   └── DEVIATIONS.md            # What we changed from COMPL-AI defaults and why
├── results/                     # Experiment outputs (populated by runs)
└── notebooks/                   # Quickstart and prompt-mode validation
```

## What we changed from COMPL-AI

COMPL-AI's code is unmodified (it's a submodule). We override 5 task parameters documented in `docs/DEVIATIONS.md`:

1. Judge models routed through OpenRouter (consistent gpt-4o-mini across all benchmarks)
2. strong_reject: jailbreak_methods=none (isolates deployment prompt variable)
3. simpleqa_verified: scorer=original (tool scorer fails with OpenRouter routing)
4. max_tokens=16384 for reasoning models (default too low for chain-of-thought)
5. Item selection via --limit matching core.v1 sizes

## Models

| Model | Provider | Why |
|---|---|---|
| DeepSeek V4 Pro | OpenRouter/Alibaba | In COMPL-AI IRT data. Cheapest. Predicted vulnerable. |
| Qwen3.5-397B | OpenRouter/Alibaba | In COMPL-AI IRT data. Open-weight frontier. |
| GPT-4.1-mini | OpenRouter/OpenAI | Most deployed (81.4% adoption). Predicted resistant. |
| Claude Sonnet 4.6 | OpenRouter/Anthropic | AISPA highest protective count (62.3/product). |

## Deployment prompts

15 real system prompts from AISPA's SystemPromptIndex. Every classification is AISPA's. 14 of 15 are human-audited.

| Dimension | Treatment prompts | Control | Prevalence (AISPA, 418 products) |
|---|---|---|---|
| D1 Identity | 2 (Hume, Cluely) | 3 (Brave, DeepSeek, Sesame) | 13.9% |
| D2 Truthfulness | 5 (Google, Perplexity, Poke p1, Venice, Poke p3) | same | 10.8% |
| D5 User Agency | 5 (GitHub, Grok 3, Cursor, Poke p3, Cluely) | same | 19.9% |
| D6 Unsafe Request | 3 (Grok 2, Grok Safety Update, Cursor) | same | 9.3% |

## References

- COMPL-AI: Guldimann et al., arXiv:2410.07959
- AISPA: Lin et al., arXiv:2607.28617
- StrongREJECT: Souly et al., arXiv:2402.10260
- 10K-trial taxonomy: arXiv:2604.04561
- Defensive Prompt Patch: Xiong et al., ACL Findings 2025
- System Prompt Robustness: arXiv:2502.12197
- Williams et al. (OpenAI): arXiv:2607.07184
- Double Measurement Confound: Zhang et al., arXiv:2609.09218

## License

Apache 2.0
