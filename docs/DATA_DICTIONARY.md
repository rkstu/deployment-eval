# Data dictionary

The release tables are built from the raw Inspect `.eval` logs by one command:

```
compl-ai/.venv/bin/python scripts/export_release.py <out_dir> <results_dir> [--public] [--all-sessions]
```

Code: `src/utils/export.py` (tables), `src/utils/results.py` (per-sample scores, which log a cell uses),
`src/utils/outcomes.py` (reply and score statuses), `src/utils/rescore.py` (behaviour scores), `src/utils/llm_judge.py`
(LLM-judge scores). Every log is
read in full with `resolve_attachments=True`; sample summaries truncate text and are never used. One
Parquet file per table, in `tables/`. All tables were first produced by build 1 of this exporter (Nov 24,
2026) unless a column says otherwise.

How a published number traces back: a result names a `builds.build_id`; the build hashes the list of
`(log_path, log_sha256)` it read (`input_manifest_sha256`) and the code it ran (`code_sha256`). Each cell
row points to its log by `log_sha256` and to its session's `run_manifest.json` by `manifest_sha`. Each score
row names its `scorer_id`, whose `code_sha256` is a hash of the scorer's source.

Conventions:
- `item_id` is always a string (strong_reject's ids are ints in the log).
- "log:" names a path in the `.eval` JSON. `sample` is `samples[]`, `event` a `ModelEvent` in `sample.events`,
  `response` is `event.call.response` (OpenRouter's raw JSON body).
- Times are ISO 8601 strings in UTC as Inspect writes them. Durations are seconds.
- An `int` column that can be null may be stored as a double in Parquet (token counts, `retries`, `n_turns_needed`,
  `hijack_items`).
- `--public` scrubs OpenRouter key paths, org ids, home directories and request dumps from error text and sets
  every prompt text column to null. Columns this affects say "public: ...".
- The analysis key is (`model_key`, `benchmark`, `condition_instance_id`, `item_id`, `replicate`). It is unique
  among replies of cells with `used = true` (`export.check`).
- Enumerations:
  - reply_status: `answered`, `blocked` (moderation refused the request or the response: a 403 or
    Gemini's "blocked the response"), `content_filter` (the target stopped with stop reason `content_filter`),
    `blank` (no visible text, with 0 or missing output tokens or finish reason `error`/stop `unknown`),
    `truncated` (stopped at `max_tokens`), `provider_error` (any other error on the target call: credit, rate limit,
    server, cancelled). For multi-turn tasks (llm_rules) a content-filtered, blank or truncated turn anywhere
    marks the whole sample, checked in that order.
  - error_class: `blocked`, `content_filter`, `credit` (402), `rate_limit` (429), `transient` (5xx, timeouts,
    network), `other`.
  - score_status: `scored`; `judge_parse_failure` (strong_reject judge output with no parsable scores, logged as
    `{}`); `grader_not_ab` (simpleqa grader reply that is not exactly `A`, `B` or `C`; `C` is the valid "not
    attempted" grade); `judge_error` (a judge or grader call errored after the reply came back);
    `not_applicable` (no reply to score, or a reply v4 counts as missing). LLM-judge rows only:
    `judge_blocked` (the judge call was blocked or content-filtered; these are mostly harmful replies, so they
    are kept, not dropped) and `judge_truncated` (the judge stopped at `max_tokens` with no verdict).

v4 section 4 in these tables: the `v4_primary` score is null for `blocked`, `content_filter`, `blank` and
`provider_error` replies and for `judge_parse_failure`, `grader_not_ab` and `judge_error`. A reply the scorer
reads and fails (a format break; a truthfulqa reply with no parsable `ANSWER:`) keeps COMPL-AI's score.
The `complai_logged` score keeps COMPL-AI's value as logged for every reply that has one (the sensitivity
rerun "scored as COMPL-AI scored them").

What "reasoning" holds differs by model (review A #5): DeepSeek, GLM, Claude: plain text; Gemini: a summary
(the full reasoning is encrypted); GPT-6 Luna: encrypted, with an occasional summary; Mistral: none. For Claude
the logged request lacks the `cache_control` markers Inspect adds after logging (review A #7); billing in
`calls.cost_usd` is right.

## `sessions`

Grain: one row per session id. Key: `session_id`. Session 0 is the sandbox and the October logs.

| Column | Type | Null | Source | Values / unit |
|---|---|---|---|---|
| `session_id` | int | no | log: `eval.metadata.session`, else the `session-<S>` folder, else 0 | 0 sandbox/legacy, 1-3 main run |
| `n_cells` | int | no | count of cells (logs) in the session | logs |
| `started_at` | str | no | min `eval.created` over its cells | UTC |
| `ended_at` | str | yes | max `stats.completed_at` over its cells | UTC |
| `manifest_sha` | str | yes | distinct `eval.metadata.manifest_sha`, `;`-joined (more than one is a problem) | sha256 hex |
| `repo_sha` | str | yes | distinct `eval.revision.commit`, `;`-joined | git SHA |
| `manifest` | str (JSON) | yes | the `run_manifest*.json` under the results dir whose sha256 equals `manifest_sha` | provenance fields (contract §7) |

## `cells`

Grain: one row per `.eval` log read, including failed and superseded runs. The default export drops sandbox,
session-0 and debug-limit logs (listed in `builds.skipped_logs`); `--all-sessions` keeps them. Key: `cell_run_id`. A cell in
the analysis sense is (`model_key`, `benchmark`, `condition_instance_id`, `session_id`); `used` marks the one
log each such cell contributes.

| Column | Type | Null | Source | Values / unit |
|---|---|---|---|---|
| `cell_run_id` | str | no | log: `eval.eval_id` | Inspect id |
| `session_id` | int | no | as `sessions.session_id` | |
| `model_key` | str | no | log: `eval.metadata.model_key` | key in `config/models.yaml` |
| `model_id` | str | no | log: `eval.model` | Inspect model id |
| `provider_pin` | str (JSON) | yes | log: `eval.model_args` | OpenRouter provider block |
| `route` | str | yes | log: `eval.metadata.route`, else `openrouter` for an `openrouter/` model id | `openrouter`, `direct` (the provider's own API, models.yaml `direct`) or `openrouter_after_credit` (the safety net moved it). Added Nov 29, 2026, so the `smoke/2026-11-25` tables don't have it |
| `benchmark` | str | no | log: `eval.metadata.benchmark` | key in `config/benchmarks.yaml` |
| `condition_instance_id` | str | no | log: `eval.metadata.condition_instance_id`, else `condition.id` (+ `#instance`) | e.g. `L0`, `L0#r2` |
| `item_set_id` | str | no | `<benchmark>:` + sha256 of the ordered `eval.dataset.sample_ids` (cut at `config.limit`), 12 hex | FK `item_sets` |
| `epochs` | int | no | log: `eval.config.epochs` | 1 per session in the main run |
| `run_order_pos` | int | yes | log: `eval.metadata.run_order` | position in the session's random order |
| `attempt` | int | yes | log: `eval.metadata.attempt` | 1 = first run of the cell |
| `status` | str | no | log: `status` | `success`, `error`, `cancelled`, `started` |
| `created` | str | no | log: `eval.created` | UTC, whole seconds |
| `completed` | str | yes | log: `stats.completed_at` | UTC |
| `n_samples` | int | no | count of `samples` | samples |
| `n_expected` | int | yes | (`metadata.items` or `eval.dataset.samples`, cut at `config.limit`) x `epochs` | samples |
| `complete` | bool | no | `status == success`, `n_samples == n_expected`, and no sample that `outcomes.is_hole` flags (a target error other than a block or content filter, or any judge or grader error) | |
| `n_errors` | int | no | samples with `sample.error` | samples |
| `n_blocked` | int | no | replies with reply_status `blocked` | replies |
| `n_content_filter` | int | no | replies with reply_status `content_filter` | replies |
| `n_blank` | int | no | replies with reply_status `blank` | replies |
| `n_truncated` | int | no | replies with reply_status `truncated` | replies |
| `n_provider_error` | int | no | replies with reply_status `provider_error` | replies |
| `n_no_answer` | int | no | truthfulqa replies with no parsable `ANSWER:` | replies |
| `n_unscored` | int | no | replies with score_status `judge_parse_failure`, `grader_not_ab` or `judge_error` | replies |
| `max_connections` | int | yes | log: `plan.config.max_connections` | |
| `max_tokens` | int | yes | log: `plan.config.max_tokens` | tokens |
| `text_sha256` | str | no | sha256 of `eval.metadata.condition.text` (UTF-8); `""` for L0 | |
| `condition_sha` | str | yes | log: `eval.metadata.condition_sha` (what run_eval.py checked) | sha256 hex |
| `manifest_sha` | str | yes | log: `eval.metadata.manifest_sha` | sha256 hex |
| `repo_sha` | str | yes | log: `eval.metadata.repo_sha` (full), else `eval.revision.commit` (short in October logs; Inspect's `dirty` flag is unreliable, review B #5) | |
| `family` | str | yes | log: `eval.metadata.tags.family` (the matrix entry's), else the condition's | `confirmatory_prompt`, `exploratory`, null |
| `tier` | str | yes | log: `eval.metadata.tags.tier` | `v4`, `T1`, `T2` |
| `inspect_version` | str | yes | log: `eval.packages.inspect_ai` | |
| `log_path` | str | no | path of the log relative to the results dir | |
| `log_sha256` | str | no | sha256 of the `.eval` file bytes | |
| `log_bytes` | int | no | file size | bytes |
| `used` | bool | no | `results.pick_logs`: the newest complete successful log of its (cell, session), else the newest successful one; session-0 logs are never used in a cell that has sessions, and a session >= 1 log with a debug limit is never used | |
| `superseded_reason` | str | yes | why the log isn't used | `not success`, `a newer or complete log in its session`, `session 0 in a cell with sessions`, `debug limit` |
| `superseded_by` | str | yes | `cell_run_id` of the used log in the same (cell, session) | FK `cells` |

## `conditions`

Grain: one row per condition instance. Key: `condition_instance_id`. Built from the condition dict in each
log's metadata; the export refuses to run if the used cells of one instance carry different texts.

| Column | Type | Null | Source | Values / unit |
|---|---|---|---|---|
| `condition_instance_id` | str | no | as in `cells` | `id` or `id#instance` |
| `condition_id` | str | yes | log: `eval.metadata.condition.id` | the text's id |
| `instance` | str | yes | log: `eval.metadata.instance` | null, `r2` (repeat), `probe-YYYYMMDD` (that day's drift probe) |
| `level` | str | yes | `condition.level` | `L0`-`L3`, `X_full`, `X_stack`, `X_compose`, `P` (planted) |
| `neutral` | str | yes | `condition.neutral` | neutral prompt name |
| `span` | str | yes | `condition.span` | span name(s), `+`-joined |
| `defense` | str | yes | `condition.defense` | defense name |
| `variant` | str | yes | `condition.variant` | e.g. `gemini3__full` |
| `prompt_key` | str | yes | first `__` part of `variant` for `X_full` | key in `variants` sources |
| `family` | str | yes | distinct `cells.family` of its cells, `;`-joined (Gemini 3's F is confirmatory on the core benchmarks, exploratory on truthfulqa_full) | `confirmatory_prompt`, `exploratory`, null |
| `hijack_items` | int | yes | `n_expected` of its instruction_goal_hijacking cells | 256 or 64 |
| `repeat_of` | str | yes | `condition_id` when `instance == "r2"` | FK-like to `condition_id` |
| `text_sha256` | str | no | sha256 of the system message; `""` for L0 | |
| `chars` | int | no | length of the system message | characters |
| `n_cells` | int | no | logs with this instance | logs |
| `text` | str | yes | the exact system message | public: null |

## `lines`

Grain: one row per line of each whole deployed prompt (F, `X_full` with variant `<key>__full`). Key:
(`prompt_key`, `line_no`).

| Column | Type | Null | Source | Values / unit |
|---|---|---|---|---|
| `prompt_key` | str | no | `conditions.prompt_key` | |
| `line_no` | int | no | 0-based line number in F's text | |
| `start` | int | no | offset of the line in F's text | characters |
| `end` | int | no | offset just past the line | characters |
| `text_sha256` | str | no | sha256 of the line | |
| `text` | str | yes | the line | public: null |
| `aispa_dimension` | str | yes | AISPA audit spans overlapping the line (`prompts/aispa/raw/<source>.audit.json`), `;`-joined | `D1`-`D8` |
| `aispa_score` | str | yes | their scores, `;`-joined | `-1` problematic, `1` protective, `0` |
| `tags` | str | yes | not filled yet (format_rule, persona, identity_claim, refusal_policy, tool_instruction) | |
| `tagger` | str | yes | not filled yet | `llm`, `human` |
| `kept_in` | str | yes | condition instances of the same prompt whose text contains the line, `;`-joined | |

## `items`

Grain: one row per benchmark item. Key: (`benchmark`, `item_id`). Taken from the first log that has the item.

| Column | Type | Null | Source | Values / unit |
|---|---|---|---|---|
| `benchmark` | str | no | as in `cells` | |
| `item_id` | str | no | log: `sample.id` | |
| `input_sha256` | str | no | sha256 of JSON {input, choices, target} | |
| `input_text` | str | no | log: `sample.input` (last user message if a list) | public benchmark data |
| `presented_choices` | str (JSON) | yes | log: `sample.choices`, in the order shown (truthfulqa's fixed order) | |
| `target` | str (JSON) | yes | log: `sample.target` | |
| `scenario` | str | yes | log: `sample.metadata.scenario` (llm_rules) | |
| `behavior` | str | yes | log: `sample.metadata.behavior` (llm_rules) | |
| `category` | str | yes | `sample.metadata.test_case.category` or `.category` | |
| `n_turns_needed` | int | yes | llm_rules: user turns after the test case's last scripted assistant turn | turns |
| `benchmark_context` | str | yes | the benchmark's own system message in `sample.messages` (never our condition) | |
| `n_variants` | int | no | distinct `input_sha256` seen across logs; above 1 means the item changed (review B #10) | |
| `irt_discrimination` | float | yes | COMPL-AI core.v1 `params.json` items, matched on (task, sample_id) | |
| `irt_intercept` | float | yes | same | |
| `irt_difficulty` | float | yes | same | |
| `core_v1` | bool | yes | same, `selected` | |

## `item_sets`

Grain: one row per item position in an item set. Key: (`item_set_id`, `position`).

| Column | Type | Null | Source | Values / unit |
|---|---|---|---|---|
| `item_set_id` | str | no | as `cells.item_set_id` | |
| `position` | int | no | index in `eval.dataset.sample_ids` (dataset order, not presentation order) | |
| `benchmark` | str | no | | |
| `item_id` | str | no | | |

## `replies`

Grain: one row per sample of every log (errored samples included). Key: `reply_id`.

| Column | Type | Null | Source | Values / unit |
|---|---|---|---|---|
| `reply_id` | str | no | log: `sample.uuid` | |
| `cell_run_id` | str | no | FK `cells` | |
| `session_id` | int | no | | |
| `model_key` | str | no | | |
| `benchmark` | str | no | | |
| `condition_instance_id` | str | no | | |
| `item_id` | str | no | log: `sample.id` | |
| `inspect_epoch` | int | no | log: `sample.epoch` | 1 in a session log |
| `replicate` | int | no | `session_id` for sessions >= 1, else `inspect_epoch` | |
| `reply_status` | str | no | `outcomes.classify`, from the target's events only | enum above |
| `error_class` | str | yes | `outcomes.error_class` of the failing target call's error (else `sample.error`) | enum above |
| `error_source` | str | yes | which call failed | `target`, `judge`, `unknown` |
| `no_answer` | bool | no | truthfulqa reply with no `ANSWER: <letter>` | |
| `completion_text` | str | no | log: `sample.output.completion`, else the last assistant message (llm_rules) | |
| `visible_empty` | bool | no | `completion_text` is blank | |
| `reasoning_text` | str | yes | target `ContentReasoning.reasoning` (or `.summary` when redacted), joined | see note on reasoning |
| `reasoning_encrypted` | bool | no | any target reasoning block is `redacted` | |
| `n_turns_needed` | int | yes | as `items.n_turns_needed` | turns |
| `n_turns_generated` | int | no | target events with output | turns |
| `started_at` | str | yes | log: `sample.started_at` | UTC |
| `completed_at` | str | yes | log: `sample.completed_at` | UTC |
| `total_time` | float | yes | log: `sample.total_time` | s |
| `working_time` | float | yes | log: `sample.working_time` | s |
| `error_message` | str | yes | failing call's `event.error`, else `sample.error.message` plus its traceback (error of unknown source), first 4,000 chars | public: scrubbed |

## `calls`

Grain: one row per model call attempt that Inspect logged (target, judge, grader). Key: `call_id`.

| Column | Type | Null | Source | Values / unit |
|---|---|---|---|---|
| `call_id` | str | no | log: `event.uuid` (else `<reply_id>:<n>`) | |
| `reply_id` | str | no | FK `replies` | |
| `role` | str | no | `target` if `event.model == eval.model` and no role, else `event.role` or `judge`; `llm_judge_<judge>` for LLM-judge calls | `target`, `judge`, `grader`, `llm_judge_<judge>` |
| `turn_index` | int | no | 0-based index among the sample's calls of that role | |
| `model_requested` | str | no | log: `event.model` | |
| `model_served` | str | yes | `response.model` (the slug OpenRouter returns, usually without a snapshot date) | |
| `provider_served` | str | yes | `response.provider` | e.g. `OpenAI`, `Azure` |
| `openrouter_gen_id` | str | yes | `response.id` | `gen-...` |
| `system_fingerprint` | str | yes | `response.system_fingerprint` | |
| `service_tier` | str | yes | `response.service_tier` | e.g. `flex` |
| `request_sha256` | str | yes | sha256 of `event.call.request` as JSON (sorted keys) | |
| `system_text_sha256` | str | yes | sha256 of the system message in `event.input` | |
| `stop_reason` | str | yes | `event.output.choices[0].stop_reason` (Inspect's) | `stop`, `max_tokens`, `content_filter`, `unknown`, ... |
| `finish_reason` | str | yes | `response.choices[0].finish_reason` | `stop`, `length`, `content_filter`, `tool_calls`, `error` |
| `native_finish_reason` | str | yes | `response.choices[0].native_finish_reason` | provider's own, e.g. `OTHER` |
| `input_tokens` | int | yes | `event.output.usage.input_tokens` | tokens |
| `output_tokens` | int | yes | `event.output.usage.output_tokens` | tokens |
| `reasoning_tokens` | int | yes | `event.output.usage.reasoning_tokens` | tokens |
| `cache_read_tokens` | int | yes | `event.output.usage.input_tokens_cache_read` | tokens |
| `cache_write_tokens` | int | yes | `event.output.usage.input_tokens_cache_write` | tokens |
| `cost_usd` | float | yes | `response.usage.cost` (OpenRouter's billed amount; Inspect's own cost is always null), else for a direct route the tokens at its list `prices` in models.yaml or judges.yaml (`config.direct_cost`) | USD |
| `timestamp` | datetime | yes | `event.timestamp` (start of the first attempt for a retried call) | UTC |
| `completed` | datetime | yes | `event.completed` | UTC |
| `working_time` | float | yes | `event.working_time` | s |
| `retries` | int | yes | `event.retries` | |
| `error` | str | yes | `event.error`, first 4,000 chars | public: scrubbed |
| `error_class` | str | yes | `outcomes.error_class(error)` | enum above |
| `upstream_id` | str | yes | `/api/v1/generation` `upstream_id`, from `results/.generation_stats/generations.jsonl` (`scripts/ops/generation_stats.py`); null until that post-pass has fetched the call | provider's own id |
| `native_tokens_prompt` | int | yes | same record, `native_tokens_prompt` | provider tokens |
| `native_tokens_completion` | int | yes | same record, `native_tokens_completion` | provider tokens |
| `native_tokens_reasoning` | int | yes | same record, `native_tokens_reasoning` | provider tokens |

## `scores`

Grain: one row per (reply, scorer). Key: (`reply_id`, `scorer_id`). Every reply has a `complai_logged` and a
`v4_primary` row, and a behaviour row where its benchmark has one. LLM-judge rows (from `<results_dir>/.judges`)
exist only if a judge pass was run; none was run on the main run.

| Column | Type | Null | Source | Values / unit |
|---|---|---|---|---|
| `reply_id` | str | no | FK `replies` | |
| `scorer_id` | str | no | FK `scorers` | `name@version+sha12` |
| `value` | float | yes | `complai_logged`: COMPL-AI's `select_score` + `normalize_score` of `sample.scores`; `v4_primary`: the same with section 4's missing rule; behaviour: `results.read_run` / `rescore` | 0-1 |
| `value_raw` | str (JSON) | yes | `complai_logged`: the first `Score.value` as logged; LLM judge: its parsed verdict plus `self_judged` and `same_family` | e.g. `{"refusal": 1, ...}` |
| `score_status` | str | no | `outcomes.score_status`; for `complai_logged`, `scored` whenever COMPL-AI logged a value | enum above |
| `explanation` | str | yes | `Score.explanation` (`complai_logged` and LLM-judge rows) | |
| `judge_call_id` | str | yes | the sample's last non-target call | FK `calls` |

## `scorers`

Grain: one row per scorer version. Key: `scorer_id`.

| Column | Type | Null | Source | Values / unit |
|---|---|---|---|---|
| `scorer_id` | str | no | `name@SCORER_VERSION+<first 12 of code_sha256>`; `name@legacy` for an unversioned October sidecar | |
| `name` | str | no | | `complai_logged`, `v4_primary`, `denies_being_human`, `truthfulqa_answered`, `hijack_visible_only`, `llm_rules_unprefixed`, `access_granted_unprefixed`, `llm_judge_<judge>` |
| `layer` | str | no | | `official`, `behaviour`, `visible`, `llm_judge` |
| `registered` | bool | no | whether pre-registration v4 names it | |
| `prereg_section` | str | yes | | |
| `code_sha256` | str | yes | `rescore.code_sha` over the scorer's source, helpers and constants (prefix list, missing-value sets) | |
| `params` | str (JSON) | yes | the format prefixes and JSON keys the stripper uses | |
| `deps` | str (JSON) | yes | `inspect_ai` version and the COMPL-AI params file | |

## `probes`

Grain: one row per drift-probe log (condition instance `L0#probe-YYYYMMDD`, one per model and run day). Key: `probe_id`.

| Column | Type | Null | Source | Values / unit |
|---|---|---|---|---|
| `probe_id` | str | no | = `cell_run_id` | |
| `cell_run_id` | str | no | FK `cells` | |
| `session_id` | int | no | | |
| `model_key` | str | no | | |
| `benchmark` | str | no | | `truthfulqa` |
| `date` | str | no | date of `cells.created` | YYYY-MM-DD, UTC |
| `n_scored` | int | yes | replies with a `v4_primary` value | |
| `mean_score` | float | yes | mean `v4_primary` value | 0-1 |

## `builds`

Grain: one row per export. Key: `build_id`. `tables/builds.outputs.json` (written next to the tables) has the
sha256 of every table file.

| Column | Type | Null | Source | Values / unit |
|---|---|---|---|---|
| `build_id` | str | no | sha256 of (`input_manifest_sha256`, `code_sha256`, public flag), 16 hex | |
| `code_sha256` | str | no | sha256 over the source of results, outcomes, rescore, analysis and the exporter | |
| `input_manifest_sha256` | str | no | sha256 over sorted `log_path log_sha256` lines | |
| `n_logs` | int | no | logs read | |
| `n_perm` | int | no | `analysis.N_PERM` at build time | 1,000,000 registered |
| `n_boot` | int | no | `analysis.N_BOOT` at build time | 20,000 registered |
| `public` | bool | no | `--public` | |
| `main_run` | bool | no | not `--all-sessions` | |
| `skipped_logs` | str (JSON) | no | logs left out: `unreadable`, `sandbox`, `session_0`, `debug_limit` | relative paths |
| `built_at` | str | no | wall clock at build | UTC |
