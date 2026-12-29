# Main-run runbook

For one operator running the main run (3 sessions, about 10 days) on one machine through OpenRouter. The main
run itself used WSL Ubuntu with tmux, launched through an external wrapper that added a backup window. The
`pmset` and `caffeinate` lines (pre-flight step 1 and `tmux_launch.sh`) are macOS-only; elsewhere they print a
warning or do nothing, and you keep the machine awake by its own settings. Every command runs from the repo root
of a fresh clone of merged `origin/main`, with COMPL-AI's Python:

```bash
P=compl-ai/.venv/bin/python
```

Times are UTC. In December, ET = UTC − 5.

What stops spending, from hardest to softest:
1. **The key's own credit limit**, set by hand before each session. OpenRouter refuses calls past it (402).
2. **The watcher** (`scripts/ops/watcher.py`): below $20 of `limit_remaining` it writes `results/STOP` and sends
   SIGINT to every running cell.
3. **`results/STOP`**: no runner starts another cell while it exists.

Never `kill -9` a runner or a `run_eval` (a hard kill during a log flush can wipe the cell's whole log). Never use
`inspect eval-retry` (it rebuilds the task without our item selection and answer-order fix). **Resuming is rerunning
the same command.** Finished cells are skipped.

## Once, before session 1

- Install tmux (`brew install tmux`, `apt install tmux`).
- OpenRouter account settings → provider preferences: ignore **Azure**. The judges (gpt-4o-mini, gpt-4.1) can't be
  pinned per request, and 39% of October's gpt-4o-mini judge calls went to Azure. OpenAI is due to shut both down
  on Jan 14, 2027 ([DEVIATIONS.md](DEVIATIONS.md#openai-models-due-to-retire-on-jan-14-2027)).
- Check the key's expiry: `expires_at` in the watcher's log, or the OpenRouter keys page. Every session must end
  before it, or put a new key in `.env` and restart the watcher window.
- Paid smoke tests done (`docs/MAIN_RUN.md`, "Smoke test"), with the Gemini Flex decision written down.

## Pre-flight, before every session

0. **Mock end-to-end** after any code change, and before the paid smoke run ($0, about 20 minutes; clean tree):
   ```bash
   $P scripts/ops/e2e_mock.py
   ```
1. **Power and sleep.** On AC power, with sleep and automatic updates off. On macOS: `pmset -g batt` says
   `AC Power` (`caffeinate -s` only holds on AC), and
   ```bash
   sudo pmset -c sleep 0 disksleep 0 standby 0
   ```
   Pause automatic updates. Lid open. Wired network if possible. Nothing else heavy running (test suites,
   batch jobs): in the smoke test they pushed cell start-up from 7 seconds to 1-4 minutes.
2. **Clean tree.** Both must print nothing (`results/` is gitignored):
   ```bash
   git status --porcelain
   git -C compl-ai status --porcelain
   ```
   `run_eval` refuses a dirty tree anyway, but finding out at launch is cheaper.
3. **Hugging Face cache warm, then offline.** Load every task once (downloads datasets, makes no model calls):
   ```bash
   $P -c "import sys; sys.path.insert(0, 'src')
   from utils.config import load_benchmarks; from utils.tasks import load_task
   [load_task(k, v or {}) for k, v in load_benchmarks().items()]"
   ```
   The launcher then sets `HF_HUB_OFFLINE=1` for every runner. strong_reject's CSV still comes from
   raw.githubusercontent.com on each cell start, so the network must be up regardless.
4. **Key limit.** In the OpenRouter keys page, set the run key's limit to **spend so far + this session's budget**.
   For a session in `claude.direct.sessions`, also set `budget_usd` to the most you will spend on the direct route
   before writing its manifest. Load the key and check it took:
   ```bash
   set -a; source .env; set +a
   curl -s -H "Authorization: Bearer $OPENROUTER_API_KEY" https://openrouter.ai/api/v1/key \
     | $P -c "import json,sys; d=json.load(sys.stdin)['data']; print({k: d.get(k) for k in ('limit','usage','limit_remaining','expires_at')})"
   ```
5. **Session manifest** (once per session; it refuses to overwrite):
   ```bash
   $P scripts/ops/run_session.py --session 1 --init-manifest --prereg-sha <pre-registration lock commit>
   ```
   It goes to `results/.sessions/session-1/run_manifest.json`; every eval records its hash.
6. **Dry run** each model and check the cell counts against the plan:
   ```bash
   for m in deepseek gpt claude gemini llama gpt41mini mistral; do $P scripts/ops/run_session.py --session 1 --model $m --dry-run; done
   ```
7. **No stale STOP.** If `results/STOP` exists, read it (it says who wrote it and why) before deleting it.

## Launch

```bash
scripts/ops/tmux_launch.sh 1                     # gated models (Kimi) are left out, see below
tmux attach -t spar-s1                           # detach with Ctrl-b d
```

The launcher warns if you're on battery or sleep is on, and refuses without `.env`, the manifest, or with STOP set.
It opens one window per model runner, one for the watcher, one shell for checks (`status`) and one running
`caffeinate -dimsu` for as long as tmux lives. Only the watcher window stays open after its command exits
(`remain-on-exit` is set on it alone); a runner window closes when the runner exits, taking its output with it.
The runner writes no log of its own (pipe it to a file yourself to keep its exit code). Use `session_status` for
where its model stands, and each cell's `<log_dir>/run.log` for what that cell did. Exit codes: `0` all cells
done, `1` cells still failing after 3 passes, `2` refused before any cell ran (no manifest, lock held, orphan
cell; see below), `3` stopped (STOP, SIGINT or 402).

A runner refuses to start (exit 2) while another runner of its model and session holds
`results/.locks/<model>-s<S>.lock`, or while a cell of it listed in `results/.pids/` is still running (an orphan
of a runner that was killed hard): SIGINT that cell's group first. Closing a pane (SIGHUP) or SIGTERM stops a
runner like Ctrl-C. A cell attempt times out after `cell_timeout` (6 h; Gemini 12 h).

Three failed cells in a row end a runner's pass, not the runner. It waits 10 minutes, runs passes 2 and 3 the
same way, then exits 1. Refusals inside a cell count as failed cells: on a dirty tree, a condition SHA mismatch,
a repo commit that differs from the manifest's, or items that differ from session 1, `run_eval` exits 2 for
every cell, so the runner spends about 20 minutes failing three cells per pass and exits 1, having spent
nothing. Each cell's `run.log` names the refusal.

Start session 1 with Gemini and DeepSeek on day 1: they're the slow ones. Each runner retries failed cells
twice, 10 minutes apart, then exits.

**DeepSeek** only starts cells 14:00–23:30 UTC (09:00–18:30 ET), its cheap window. Outside it the DeepSeek
window prints `DeepSeek window closed ... waiting` and sleeps; that's expected. A session takes about two window
days, so the DeepSeek runner runs across days. Each pass of a runner adds that UTC day's drift probe
(`truthfulqa/L0#probe-YYYYMMDD`); a runner that waits through midnight inside one pass gets the new day's probe
on its next pass or relaunch. A cell that starts at 23:29 can finish after midnight, so a few
peak-priced calls are possible; status counts them. To run DeepSeek after hours (about 1.5x the price per
cell), `touch results/UNGATED` from the repo root: a waiting runner starts within a minute.
`rm results/UNGATED` restores the window after the running cell. No restart. Note both times (UTC) in DEVIATIONS.md.

## Twice a day (about 5 minutes)

In the `status` window:

```bash
$P scripts/ops/session_status.py --session 1
df -h .
```

`watcher.py --reconcile` is not part of this: it reads every recent log in full and ran out of memory at main-run
scale, so the main run never ran it. Instead compare the key's usage on the OpenRouter keys page with the spend
`session_status` logs. In the main run the gap was 0.2%.

Check, per model:
- **done/plan** rising; ETA consistent with the session's planned length.
- **error / running cells.** A cell `running` with **idle min > 30** is stalled (see below).
- **Sample errors by class.** `blocked` and `content_filter` are outcomes (Luna's "biological risk" 403, Gemini's
  PROHIBITED_CONTENT), not failures. `rate_limit`, `transient`, `credit` and `other` are failures.
- **DeepSeek before 14 UTC** must stay at 0 (apart from the cell straddling midnight noted above), unless UNGATED was used.
- **Gemini tiers** must be all `flex`. Any `default` means calls billed at the standard rate.
- **call s** (mean seconds per target call) for Gemini: the Flex switch rule below.
- **Watcher line:** last poll under 5 minutes old, `limit_remaining` where you expect it, no repeated errors.
- **Key usage vs logged spend:** a gap over 10% needs explaining before the next session. Logged cost can read a
  little low (unlogged SDK retries, calls in flight at a stop).
- **Drift probe** (`truthfulqa/L0#probe-YYYYMMDD`, one per model per run day, dated by `run_session.py` at launch): its score should sit between 0.79 and 0.85. Open it with `inspect view`.
- Free disk above 20 GB (the run needs about 5–22 GB).

## When something goes wrong

| Symptom | What to do |
|---|---|
| **Provider outage** (one model's cells fail, `transient` errors, its runner exits 1) | Check the provider's status on OpenRouter. Pins have fallbacks off, so nothing reroutes. When it's back, rerun that model's command in its window. Other models aren't affected |
| **402 / credit** (runners exit 3, STOP says `limit_remaining ... < 20`) | Expected when the key reaches the limit set for the session. Compare the key's usage with logged spend (status). Raise the key limit only by what the session still needs; then `rm results/STOP` and rerun each runner's command |
| **Rate limits** (`rate_limit` errors climbing, over ~5% of a model's samples) | Inspect backs off by itself. If it persists, Ctrl-C that runner once, wait 30 minutes, rerun. Lowering `max_connections` in `config/models.yaml` is a config change: commit it, note it in `docs/DEVIATIONS.md` |
| **Gemini Flex slow** (call s mean over ~30 s, or 503/429 persisting after retries) | Switch rule: raise Gemini's `max_connections` in `config/models.yaml` to 50–100. If that doesn't bring the ETA inside the schedule, move Gemini to the standard tier (provider `google-ai-studio`, billed at the standard rate). Commit and record either change |
| **Gemini tiers show `default`** | Calls were shed to the standard tier and billed at the standard rate. A few are fine; if it's a large share, treat it as the switch decision above |
| **Stalled cell** (running, idle min > 30) | Ctrl-C **once** in that model's window. The runner forwards SIGINT to the cell and Inspect writes its log; wait for the exit, then rerun the command. The cell reruns from the start |
| **Machine slept, network dropped, crash** | Rerun the commands (or the launcher, after `tmux kill-session -t spar-s1`). Half-written logs are rerun automatically |
| **Watcher errors** (HTTP 5xx, timeouts in `results/.watcher.log`) | It keeps polling. If it can't reach OpenRouter for over 30 minutes, check the network; the key limit still holds |
| **Watcher window died** | Restart it in its window: `set -a; . ./.env; set +a; $P scripts/ops/watcher.py` |
| **Runner exits 2** | Refused before any cell ran: missing manifest, lock held by another runner, orphan cell still running. Read its last lines, fix, rerun |
| **Runner exits 1, every cell `FAILED (exit 2)`** | `run_eval` refused each cell: dirty tree, condition SHA mismatch, repo commit differs from the manifest's, or items differ from session 1. Nothing was spent. The cell's `run.log` names the refusal; fix it and rerun |
| **Claude runner exits 3, no `results/STOP`** (session on the direct route) | The direct API refused a call for credit mid-cell. Rerun the command: the runner sees the refused call and runs the rest of the session on OpenRouter |
| **Need to stop everything now** | `touch results/STOP`, then SIGINT every cell: `$P -c "import sys; sys.path.insert(0, 'scripts/ops'); import watcher; print(watcher.interrupt_groups('results/.pids', set()))"` |

## End of a session

When status shows done = plan for every model and every runner has exited 0:

```bash
$P scripts/ops/backup.py --session 1 --target /Volumes/<backup disk>/deployment-eval
chmod -R a-w results/*/*/*/session-1
```

Then compare the key's usage with logged spend once more, as in the twice-a-day check (not `--reconcile`, see
there).

`backup.py` writes `results/.sessions/session-1/SHA256SUMS` the first time, copies `results/` with rsync (never
deletes on the target), and checks the copy. On later runs it first checks `results/` against the manifest, so a
log that changed after the session closed is reported. `--verify-only` rechecks a target.

The generation-stats post-pass can run any time after a session, and must run before the release (it's the
only source of `upstream_id`):

```bash
$P scripts/ops/generation_stats.py --session 1      # resumable; Ctrl-C and rerun freely
```

Then raise the key limit for the next session (pre-flight step 4) and start again from pre-flight.

## Gated models

Kimi K2.6 is in the matrix with `gated: true` and was not run in the main run (DEVIATIONS.md). A gated model runs only
when its runner gets `--include-gated`.

## Files the ops scripts write

All under `results/` (gitignored): `STOP`, `.pids/` (engine), `.order/` (engine), `.sessions/session-S/`
(`run_manifest.json`, `SHA256SUMS`), `.watcher.log` (one JSON line per poll), `.reconcile/<day>.json`,
`.endpoints/<day>.json` (daily public endpoint listing, taken by the watcher), `.status/` (per-cell CSV and cache),
`.generation_stats/` (`ids.jsonl`, `generations.jsonl`).
