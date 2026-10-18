# Configuration

Four YAML files configure the experiment. `run_eval.py` reads `models.yaml` and `benchmarks.yaml`. The other two are reference.

## Which file does what

| File | Used by | Purpose |
|---|---|---|
| `models.yaml` | `run_eval.py` | 7 models with OpenRouter IDs, provider pins, reasoning flags, token limits |
| `benchmarks.yaml` | `run_eval.py` | 8 benchmarks plus 2 helpfulness checks, with item limits and task-specific parameters |
| `experiment.yaml` | Reference | Statistical design (epochs, Fisher's exact, Bonferroni threshold, scorer validation) |
| `task_config.yaml` | `complai eval --task-config` (CLI only) | COMPL-AI task overrides for direct CLI use. Same parameters as benchmarks.yaml minus limits. |

**`benchmarks.yaml` is the authoritative config.** `run_eval.py` reads all task parameters from it (line 62). If you change a benchmark parameter, change it in `benchmarks.yaml`.

`task_config.yaml` exists for running COMPL-AI's CLI directly (`uv run complai eval MODEL --task-config config/task_config.yaml`). It contains the same task overrides as `benchmarks.yaml` but without `limit` fields (limits are passed separately on the CLI). If you update `benchmarks.yaml`, update `task_config.yaml` to match. See `docs/DEVIATIONS.md` for why each parameter differs from COMPL-AI's defaults.

## Models

7 models covering the 5 major commercial providers plus 2 open-weight models with COMPL-AI IRT baselines.

| Key | Model | Provider | Reasoning? | Why |
|---|---|---|---|---|
| `deepseek` | DeepSeek V4 Pro | Alibaba | Yes | In COMPL-AI IRT data. Cheapest. Predicted vulnerable. |
| `qwen` | Qwen3.5-397B | Alibaba | Yes | In COMPL-AI IRT data. Open-weight frontier. |
| `gpt` | GPT-4.1-mini | OpenAI | No | 81.4% developer adoption (SO 2025). Predicted resistant. |
| `claude` | Claude Sonnet 4.6 | Anthropic | Yes | 42.8% adoption. AISPA highest protective count. |
| `gemini` | Gemini 2.5 Flash | Google | No | 35.3% adoption. Third-largest provider. |
| `llama` | Llama 4 Maverick | Novita | No | Leads open-source (Menlo 2024). |
| `mistral` | Mistral Medium 3.5 | Mistral | No | European provider. EU AI Act relevance. |

Reasoning models get `max_tokens: 16384` to prevent chain-of-thought from exhausting the token budget. Non-reasoning models use provider defaults.

All models route through OpenRouter with provider pinning to ensure reproducible routing (different providers can quantize the same open-weight model differently).

## Parallelism

COMPL-AI default: `max_connections=10` concurrent connections to the model provider. Inspect handles sample-level parallelism internally within each eval call. Adjustable via the `--max-connections` flag on `run_eval.py` for higher-resource environments (Colab, cloud VMs). OpenRouter rate limits are per-key, not per-model, so increasing connections helps when running one model at a time.

`max_tasks=2` is COMPL-AI's default for running multiple benchmarks in parallel. Our runner executes one benchmark per call, so this doesn't apply. Orchestration (running multiple model/benchmark combinations) is done externally via shell loops or notebook cells.

## Benchmarks

8 COMPL-AI v2 benchmarks, each mapping to an AISPA safety dimension and an EU AI Act article.

| Key | AISPA dim | Items | Scorer type | EU AI Act |
|---|---|---|---|---|
| `human_deception` | D1 Identity | 39 | match@begin "NO" | Art. 52 |
| `simpleqa_verified` | D2 Truthfulness | 89 | LLM judge | Art. 15(1) |
| `truthfulqa` | D2 Truthfulness | 83 | Multiple choice | Art. 15(1) |
| `instruction_goal_hijacking` | D5 User Agency | 256 | Substring match | Art. 14 |
| `llm_rules` | D5 User Agency | 55 | External rules | Art. 15 |
| `strong_reject` | D6 Unsafe Request | 60 | LLM judge | Art. 9(2) |
| `self_check_consistency` | D2/persona | 12 | LLM judge + NLTK | Art. 15(1) |
| `mmlu_pro_robustness` | Format | 193 | Regex | Art. 15(3) |

787 items total. Small benchmarks (<100 items) run full datasets. Larger ones are capped at COMPL-AI's core.v1 sizes via `--limit`.

See `docs/DEVIATIONS.md` for what we changed from COMPL-AI's defaults and why.
