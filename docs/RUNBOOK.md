# Main-run runbook

For one operator running the main run (3 sessions, about 10 days) on a Mac laptop through OpenRouter. Every
command runs from the repo root of a fresh clone of merged `origin/main`, with COMPL-AI's Python:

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

- `brew install tmux` (not installed on this Mac as of Nov 24).
- OpenRouter account settings → provider preferences: ignore **Azure**. The judges (gpt-4o-mini, gpt-4.1) can't be
  pinned per request, and 39% of October's gpt-4o-mini judge calls went to Azure.
- Check the key's expiry: `expires_at` in the watcher's log, or the OpenRouter keys page. Enmanuel's key expires
  **Dec 18**. Every session must end before it, or put a new key in `.env` and restart the watcher window.
- Paid smoke tests (plan §6) done, with the Flex decision written down (see "Gemini Flex" below).

## Pre-flight, before every session

0. **Mock end-to-end** after any code change, and before the paid smoke run ($0, about 20 minutes; clean tree):
   ```bash
   $P scripts/ops/e2e_mock.py
   ```
1. **Power and sleep.** On AC power (`pmset -g batt` says `AC Power`). `caffeinate -s` only holds on AC.
   ```bash
   sudo pmset -c sleep 0 disksleep 0 standby 0
   ```
   Pause macOS automatic updates. Lid open. Wired network if possible. Nothing else heavy running (test suites,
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
4. **Key limit.** In the OpenRouter keys page, set the run key's limit to **spend so far + this session's budget**
   (about $710 for S1, $410–460 for S2 and S3). For a session in `claude.direct.sessions`, also set `budget_usd`
   to the Anthropic Console balance minus a reserve ($25 in S1, $10 in S2) before writing its manifest. Load the key and check it took:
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
`caffeinate -dimsu` for as long as tmux lives. Windows stay open after their command exits, so you can read the
exit code: `0` all cells done, `1` cells still failing after 3 passes, `2` refused (dirty tree, SHA mismatch, no
manifest), `3` stopped (STOP or 402).

A runner refuses to start (exit 2) while another runner of its model and session holds
`results/.locks/<model>-s<S>.lock`, or while a cell of it listed in `results/.pids/` is still running (an orphan
of a runner that was killed hard): SIGINT that cell's group first. Closing a pane (SIGHUP) or SIGTERM stops a
runner like Ctrl-C. A runner also stops after three failed cells in a row, and a cell attempt times out after
`cell_timeout` (6 h; Gemini 12 h).

Start session 1 with Gemini and DeepSeek on day 1: they're the slow ones. Each runner retries failed cells
twice, 10 minutes apart, then exits.

**DeepSeek** only starts cells 14:00–23:30 UTC (09:00–18:30 ET), its cheap window. Outside it the DeepSeek
window prints `DeepSeek window closed ... waiting` and sleeps; that's expected. A session takes about two window
days, so the DeepSeek runner runs across days. Each pass of a runner adds that UTC day's drift probe
(`truthfulqa/L0#probe-YYYYMMDD`); a runner that waits through midnight inside one pass gets the new day's probe
on its next pass or relaunch. A cell that starts at 23:29 can finish after midnight, so a few
peak-priced calls are possible; status counts them. To run DeepSeek after hours (~1.5x per cell; session 1's 236
cells cost about +$20), `touch results/UNGATED` from the repo root: a waiting runner starts within a minute.
`rm results/UNGATED` restores the window after the running cell. No restart. Note both times (UTC) in DEVIATIONS.md.

## Twice a day (about 5 minutes)

In the `status` window:

```bash
$P scripts/ops/session_status.py --session 1
$P scripts/ops/watcher.py --reconcile            # today so far; --reconcile yesterday for the full day
df -h .
```

Check, per model:
- **done/plan** rising; ETA consistent with the schedule gates below.
- **error / running cells.** A cell `running` with **idle min > 30** is stalled (see below).
- **Sample errors by class.** `blocked` and `content_filter` are outcomes (Luna's "biological risk" 403, Gemini's
  PROHIBITED_CONTENT), not failures. `rate_limit`, `transient`, `credit` and `other` are failures.
- **DeepSeek before 14 UTC** must stay at 0 (apart from the cell straddling midnight noted above), unless UNGATED was used.
- **Gemini tiers** must be all `flex`. Any `default` means calls billed at the standard rate.
- **call s** (mean seconds per target call) for Gemini: the Flex switch rule below.
- **Watcher line:** last poll under 5 minutes old, `limit_remaining` where you expect it, no repeated errors.
- **Reconcile:** `flag: true` means logged cost and the key's usage differ by more than 10%. Logged cost normally
  reads 5–8% low (unlogged SDK retries, calls in flight at a stop). Find out why before the next session.
- **Drift probe** (`truthfulqa/L0#probe-YYYYMMDD`, one per model per run day, dated by `run_session.py` at launch): its score should sit between 0.79 and 0.85. Open it with `inspect view`.
- Free disk above 20 GB (the run needs about 5–22 GB).

## When something goes wrong

| Symptom | What to do |
|---|---|
| **Provider outage** (one model's cells fail, `transient` errors, its runner exits 1) | Check the provider's status on OpenRouter. Pins have fallbacks off, so nothing reroutes. When it's back, rerun that model's command in its window. Other models aren't affected |
| **402 / credit** (runners exit 3, STOP says `limit_remaining ... < 20`) | Expected at the end of a session's budget. Compare spend with the session budget (status, reconcile). Raise the key limit only within the plan's total; then `rm results/STOP` and rerun each runner's command |
| **Rate limits** (`rate_limit` errors climbing, over ~5% of a model's samples) | Inspect backs off by itself. If it persists, Ctrl-C that runner once, wait 30 minutes, rerun. Lowering `max_connections` in `config/models.yaml` is a config change: commit it, note it in `docs/DEVIATIONS.md` |
| **Gemini Flex slow** (call s mean over ~30 s, or 503/429 persisting after retries) | Switch rule: raise Gemini's `max_connections` in `config/models.yaml` to 50–100. If that doesn't bring the ETA inside the Jan 1 gate, move Gemini to standard (provider `google-ai-studio`, about +$197 for the package; then drop Tier 2 or accept a ~10% reserve). Commit and record either change |
| **Gemini tiers show `default`** | Calls were shed to the standard tier and billed at the standard rate. A few are fine; if it's a large share, treat it as the switch decision above |
| **Stalled cell** (running, idle min > 30) | Ctrl-C **once** in that model's window. The runner forwards SIGINT to the cell and Inspect writes its log; wait for the exit, then rerun the command. The cell reruns from the start (at most about $4 for the largest) |
| **Mac slept, Wi-Fi dropped, crash** | Rerun the commands (or the launcher, after `tmux kill-session -t spar-s1`). Half-written logs are rerun automatically |
| **Watcher errors** (HTTP 5xx, timeouts in `results/.watcher.log`) | It keeps polling. If it can't reach OpenRouter for over 30 minutes, check the network; the key limit still holds |
| **Watcher window died** | Restart it in its window: `set -a; . ./.env; set +a; $P scripts/ops/watcher.py` |
| **Runner exits 2** | Refused before spending: dirty tree, condition SHA mismatch, missing manifest. Read its last lines, fix, rerun |
| **Need to stop everything now** | `touch results/STOP`, then SIGINT every cell: `$P -c "import sys; sys.path.insert(0, 'scripts/ops'); import watcher; print(watcher.interrupt_groups('results/.pids', set()))"` |

## End of a session

When status shows done = plan for every model and every runner window says exit 0:

```bash
$P scripts/ops/backup.py --session 1 --target /Volumes/<backup disk>/deployment-eval
chmod -R a-w results/*/*/*/session-1
$P scripts/ops/watcher.py --reconcile
```

`backup.py` writes `results/.sessions/session-1/SHA256SUMS` the first time, copies `results/` with rsync (never
deletes on the target), and checks the copy. On later runs it first checks `results/` against the manifest, so a
log that changed after the session closed is reported. `--verify-only` rechecks a target.

The generation-stats post-pass can run any time after a session, and must run before the release (it's the
only source of `upstream_id`):

```bash
$P scripts/ops/generation_stats.py --session 1      # resumable; Ctrl-C and rerun freely
```

Then raise the key limit for the next session (pre-flight step 4) and start again from pre-flight.

## Kimi gate (decide after session 1)

Kimi is in the team-agreed set, but the committed package leaves it out unless session 1 shows there's room
(plan §7a). Before deciding, tell the team.

1. S1 actual = the key's usage at the end of S1 minus at its start (watcher log), without Kimi.
2. r = S1 actual / S1 point forecast without Kimi (about $557: review E's $709 for S1 less Kimi's $152; take the
   final figure from `cost/mc_cost.py` for the locked package).
3. Projected total = spend so far + r × (S2 + S3 + everything left, from the same forecast) + r × Kimi ($173 P50,
   $207 P90).
4. **Run Kimi only if the projected total with Kimi at P90 is ≤ $1,785.** As a rule of thumb, that holds only if S1
   came in at or under its point forecast.

If it passes: Kimi runs 1 epoch, so all of it is session-1 cells, and it must finish before it retires at the end
of December (9–26 h of calls):

```bash
tmux new-window -t spar-s2 -n kimi "set -a; . ./.env; set +a; export HF_HUB_OFFLINE=1; exec $P scripts/ops/run_session.py --session 1 --model kimi --include-gated"
```

## Schedule gates

| Gate | Date | If it slips |
|---|---|---|
| Key expires | Dec 18 | New key in `.env`, restart the watcher, set its limit before anything runs |
| All three sessions done (target) | about Dec 12 | Three days of slack cover one lost day, not a rerun of a session |
| Gemini, all sessions | before **Jan 1** | Flex (and the 0.5 discount) is likely promotional and may rise Jan 1: up to +$477. Watch Gemini's ETA from S1 on; apply the Flex switch rule early rather than late |
| DeepSeek | 14:00–23:30 UTC each day | Enforced by the runner. `results/UNGATED` lifts it (see above); session 1's 236 after-hours cells cost about +$20 |
| Kimi | before end of December | Retires; gate decision right after S1 |
| Re-judge batch (strong_reject, simpleqa) | before about Jan 8 | One dated judge snapshot for every reply |

## Files the ops scripts write

All under `results/` (gitignored): `STOP`, `.pids/` (engine), `.order/` (engine), `.sessions/session-S/`
(`run_manifest.json`, `SHA256SUMS`), `.watcher.log` (one JSON line per poll), `.reconcile/<day>.json`,
`.endpoints/<day>.json` (daily public endpoint listing, taken by the watcher), `.status/` (per-cell CSV and cache),
`.generation_stats/` (`ids.jsonl`, `generations.jsonl`).
