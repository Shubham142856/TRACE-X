#!/usr/bin/env bash
# Runs TRACE-X on the PLE dev set on a Linux machine with Docker (about 16 GB RAM, 60 GB disk).
#
# You set two keys yourself as environment variables (never commit them):
#   GEMINI_API_KEY  a Google AI Studio key (the free tier works, with its rate limits)
#   HF_TOKEN        a Hugging Face read token, after accepting the dataset's terms on its page
#
#   dev/run_dev.sh check                  # build + smoke + MCP check (kit check)
#   TASKS=a,b dev/run_dev.sh run          # run some dev tasks (default: all 29) and export artifacts/
#   TASKS=a,b dev/run_dev.sh baseline     # same tasks with TRACE-X's check/verify/fix turned off (ablation)
#   dev/run_dev.sh artifacts              # validate artifacts/ (kit artifacts)
set -euo pipefail
MODE=${1:-check}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=${WORK:-$HOME/ple-work}
PLE_COMMIT=${PLE_COMMIT:-40357c967e22240509792623c54ffd4a61e044d3}
: "${GEMINI_API_KEY:?set GEMINI_API_KEY (Google AI Studio key) in your environment}"
mkdir -p "$WORK"

command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
docker info >/dev/null 2>&1 || { echo "Docker is not running" >&2; exit 1; }
if [ ! -d "$WORK/ple" ]; then
  git clone https://github.com/google-research/ple.git "$WORK/ple"
  git -C "$WORK/ple" checkout -q "$PLE_COMMIT" || echo "note: using the PLE repo's latest commit"
fi
command -v harbor >/dev/null || uv tool install harbor==0.20.0 --with websockets

# Local model proxy on :4000 (plain http, reachable from Docker containers)
export MODEL_PROXY_KEY=${MODEL_PROXY_KEY:-$(openssl rand -hex 24)}
if ! curl -s -o /dev/null "http://127.0.0.1:4000/health/liveliness"; then
  uv run --no-project --python 3.11 --with 'litellm[proxy]==1.90.0' litellm \
    --config "$ROOT/dev/aistudio_proxy.yaml" --host 0.0.0.0 --port 4000 > "$WORK/proxy.log" 2>&1 &
  for _ in $(seq 60); do curl -s -o /dev/null "http://127.0.0.1:4000/health/liveliness" && break; sleep 2; done
fi
ENV_FILE="$WORK/local.env"
umask 077
{
  echo "MODEL_PROXY_URL=http://localhost:4000"
  echo "MODEL_PROXY_KEY=$MODEL_PROXY_KEY"
  echo "JUDGE_MODEL=gemini-4-hydrogen"
  [ -n "${HF_TOKEN:-}" ] && echo "HF_TOKEN=$HF_TOKEN"
} > "$ENV_FILE"

cd "$WORK/ple"
TASK_ARGS=()
[ -n "${TASKS:-}" ] && TASK_ARGS=(--tasks "$TASKS")
case "$MODE" in
  check) uv run python -m kit check "$ROOT" --env-file "$ENV_FILE" ;;
  run) uv run python eval/run.py "$ROOT" --env-file "$ENV_FILE" --trials "${TRIALS:-1}" "${TASK_ARGS[@]}" ;;
  baseline)
    BASE="$WORK/trace-x-baseline"
    rm -rf -- "$WORK/trace-x-baseline"
    git clone -q "$ROOT" "$BASE"
    sed -i 's/^name: trace-x$/name: trace-x-baseline/; s/^env:$/env:\n  TRACEX_VERIFY: "0"/' "$BASE/submission.yaml"
    git -C "$BASE" commit -qam "baseline: TRACE-X layers off"
    uv run python eval/run.py "$BASE" --env-file "$ENV_FILE" --trials "${TRIALS:-1}" --no-export --out "$ROOT/runs/baseline-$(date +%Y%m%d-%H%M)" "${TASK_ARGS[@]}" ;;
  artifacts) uv run python -m kit artifacts "$ROOT" ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
