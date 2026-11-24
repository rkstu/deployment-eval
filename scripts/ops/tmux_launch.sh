#!/bin/bash
# Start one session: a tmux window per model runner, one for the watcher, one for status
# checks, and one running caffeinate for as long as the tmux server lives.
#
# Usage (repo root): scripts/ops/tmux_launch.sh SESSION [--exclude kimi ...]
# Windows source .env themselves, so the key never sits on a command line.
set -euo pipefail
S=${1:?usage: tmux_launch.sh SESSION [--exclude MODEL ...]}; shift
EXCLUDE=" "
while [ $# -gt 0 ]; do
  case $1 in --exclude) EXCLUDE+="$2 "; shift 2 ;; *) echo "unknown argument $1" >&2; exit 2 ;; esac
done
cd "$(dirname "$0")/../.."
PY=compl-ai/.venv/bin/python
NAME=spar-s$S
ENV='set -a; . ./.env; set +a; export HF_HUB_OFFLINE=1;'   # datasets come from the warmed cache

pmset -g batt | grep -q "AC Power" || echo "WARNING: on battery. caffeinate -s holds only on AC power: plug in." >&2
[ "$(pmset -g | awk '$1=="sleep"{print $2}')" = 0 ] || echo "WARNING: system sleep is on: sudo pmset -c sleep 0 disksleep 0 standby 0" >&2
[ -f .env ] || { echo "no .env with OPENROUTER_API_KEY" >&2; exit 2; }
[ -f "results/.sessions/session-$S/run_manifest.json" ] || {
  echo "no manifest: $PY scripts/ops/run_session.py --session $S --init-manifest --prereg-sha <sha>" >&2; exit 2; }
[ ! -e results/STOP ] || { echo "results/STOP exists: find out why, then remove it" >&2; exit 2; }
! tmux has-session -t "$NAME" 2>/dev/null || { echo "tmux session $NAME is already running" >&2; exit 2; }

# Gated models (Kimi) are left out; once the lead opens one: tmux new-window -t spar-sS -n kimi
# "$ENV exec $PY scripts/ops/run_session.py --session S --model kimi --include-gated"
MODELS=$($PY -c "import sys; sys.path.insert(0, 'src'); from utils.config import load_models; print(' '.join(k for k, m in load_models().items() if not m.get('gated')))")
tmux new-session -d -s "$NAME" -n watcher "$ENV exec $PY scripts/ops/watcher.py"
tmux set-option -t "$NAME" remain-on-exit on    # keep a finished runner's last lines and exit code on screen
for m in $MODELS; do
  [[ "$EXCLUDE" == *" $m "* ]] && continue
  tmux new-window -t "$NAME" -n "$m" "$ENV exec $PY scripts/ops/run_session.py --session $S --model $m"
done
tmux new-window -t "$NAME" -n status
tmux new-window -d -t "$NAME" -n awake "caffeinate -dimsu -w $(tmux display-message -p -t "$NAME" '#{pid}')"
echo "started $NAME (models: $MODELS; excluded:$EXCLUDE). Attach: tmux attach -t $NAME"
