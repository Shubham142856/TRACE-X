#!/usr/bin/env bash
# Runs TRACE-X on the PLE dev set on a Linux machine with Docker (about 16 GB RAM, 60 GB disk).
#
# You set your keys yourself as environment variables (never commit them), one per provider:
#   GROQ_API_KEY    Groq key: serves gpt-oss-120b, the entry's dev model (free tier: about 100 calls a day)
#   OPENROUTER_API_KEY  OpenRouter key: serves gpt-oss-120b instead of Groq when set (pay as you go, no daily cap).
#                   In a cloud session whose network proxy holds the key, set it to any placeholder.
#   MODAL_URL, MODAL_API_KEY  gpt-oss-120b on your own Modal endpoint (address ending in /v1, and its proxy token
#                   as <id>.<secret>): used first when MODAL_URL is set. No daily cap; uses Modal's GPU credit.
#   GEMINI_API_KEY  Google AI Studio key with billing on: Gemini 4 Hydrogen, for comparison. Google may use what
#                   the free tier is sent to improve its products, which the dataset's terms do not allow; set
#                   GEMINI_BILLED=1 to confirm that billing is on.
#   HF_TOKEN        Hugging Face read token, after accepting the dataset's terms on its page
#
#   dev/run_dev.sh check                       # build + model + smoke + MCP check (kit check)
#   TASKS=a,b dev/run_dev.sh run               # run dev tasks on gpt-oss-120b and export artifacts/
#   TASKS=a dev/run_dev.sh lean                # same harness with dev/lean_settings.txt, for Groq's free tier (not exported)
#   TASKS=a dev/run_dev.sh glm                 # same harness on GLM 5.2 through OpenRouter (comparison, not exported)
#   TASKS=a dev/run_dev.sh glm-free            # same harness on OpenRouter's free GLM 5.3 (copy a good run into artifacts/
#                                              with `kit artifacts . --from <run>`, and name GLM 5.3 in the Writeup)
#   TASKS=a dev/run_dev.sh gemini              # same harness on Gemini 4 Hydrogen (comparison, not exported)
#   TASKS=a,b dev/run_dev.sh baseline          # gpt-oss-120b with TRACE-X's check/verify/fix off (ablation)
#   SETTINGS="MAX_CALLS=36" TASKS=a dev/run_dev.sh lean   # change settings for one run (every mode but check and run)
#   dev/run_dev.sh artifacts                   # validate artifacts/ (kit artifacts)
set -euo pipefail
MODE=${1:-check}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=${WORK:-$HOME/ple-work}
PLE_COMMIT=${PLE_COMMIT:-40357c967e22240509792623c54ffd4a61e044d3}
# One proxy port per provider, so a live proxy never serves the other provider's run.
if [ "$MODE" = glm-free ]; then
  : "${OPENROUTER_API_KEY:?set OPENROUTER_API_KEY in your environment}"
  PROXY_CONFIG=openrouter_free_proxy.yaml PORT=4002 JUDGE_MODEL=${JUDGE_MODEL:-glm-5.2}
elif [ -n "${MODAL_URL:-}" ] && [ "$MODE" != glm ]; then
  : "${MODAL_API_KEY:?set MODAL_API_KEY in your environment}"
  PROXY_CONFIG=modal_proxy.yaml PORT=4003
elif [ -n "${OPENROUTER_API_KEY:-}" ]; then
  PROXY_CONFIG=openrouter_proxy.yaml PORT=4001
else
  : "${GROQ_API_KEY:?set GROQ_API_KEY (Groq key) or OPENROUTER_API_KEY in your environment}"
  PROXY_CONFIG=aistudio_proxy.yaml PORT=4000
fi
if [ "$MODE" = gemini ] && [ "${GEMINI_BILLED:-}" != 1 ]; then
  echo "gemini mode sends task files to Google: turn on billing for the key, then set GEMINI_BILLED=1" >&2; exit 1
fi
mkdir -p "$WORK"

command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
docker info >/dev/null 2>&1 || { echo "Docker is not running" >&2; exit 1; }
if [ ! -d "$WORK/ple" ]; then
  git clone https://github.com/google-research/ple.git "$WORK/ple"
  git -C "$WORK/ple" checkout -q "$PLE_COMMIT" || echo "note: using the PLE repo's latest commit"
fi
command -v harbor >/dev/null || uv tool install harbor==0.20.0 --with websockets

# Local model proxy (plain http, reachable from Docker containers). Its key is kept, because a later
# run reuses a proxy that is still up.
[ -s "$WORK/proxy.key" ] || (umask 077; openssl rand -hex 24 > "$WORK/proxy.key")
export MODEL_PROXY_KEY=${MODEL_PROXY_KEY:-$(cat "$WORK/proxy.key")}
if ! curl -s -o /dev/null "http://127.0.0.1:$PORT/health/liveliness"; then
  uv run --no-project --python 3.11 --with 'litellm[proxy]==1.90.0' litellm \
    --config "$ROOT/dev/$PROXY_CONFIG" --host 0.0.0.0 --port "$PORT" > "$WORK/proxy-$PORT.log" 2>&1 &
  for _ in $(seq 60); do curl -s -o /dev/null "http://127.0.0.1:$PORT/health/liveliness" && break; sleep 2; done
fi
ENV_FILE="$WORK/local-$PORT.env"
umask 077
{
  echo "MODEL_PROXY_URL=http://localhost:$PORT"
  echo "MODEL_PROXY_KEY=$MODEL_PROXY_KEY"
  echo "JUDGE_MODEL=${JUDGE_MODEL:-gpt-oss-120b}"
  [ -n "${HF_TOKEN:-}" ] && echo "HF_TOKEN=$HF_TOKEN"
} > "$ENV_FILE"

# Sets KEY=VALUE pairs in a submission.yaml that already lists those keys.
apply_settings() {
  local file=$1 pair; shift
  for pair in "$@"; do
    grep -q "^  ${pair%%=*}: " "$file" || { echo "$file has no setting ${pair%%=*}" >&2; exit 1; }
    sed -i "s/^  ${pair%%=*}: .*/  ${pair%%=*}: \"${pair#*=}\"/" "$file"
  done
}

cd "$WORK/ple"
TASK_ARGS=()
[ -n "${TASKS:-}" ] && TASK_ARGS=(--tasks "$TASKS")
case "$MODE" in
  check) uv run python -m kit check "$ROOT" --env-file "$ENV_FILE" ;;
  run) uv run python eval/run.py "$ROOT" --env-file "$ENV_FILE" --trials 1 "${TASK_ARGS[@]}" ;;
  baseline|gemini|glm|glm-free|lean)
    VAR="$WORK/trace-x-$MODE"
    rm -rf -- "$VAR"  # only this mode's copy: another mode may be running
    git clone -q "$ROOT" "$VAR"
    if [ "$MODE" = baseline ]; then
      sed -i 's/^name: trace-x$/name: trace-x-baseline/; s/^env:$/env:\n  TRACEX_VERIFY: "0"/' "$VAR/submission.yaml"
    elif [ "$MODE" = glm ]; then
      sed -i 's#^name: trace-x$#name: trace-x-glm#; s#^model_api: .*#model_api: google-cloud/glm-5.2#' "$VAR/submission.yaml"
    elif [ "$MODE" = glm-free ]; then
      apply_settings "$VAR/submission.yaml" $(grep -v '^#' "$ROOT/dev/free_settings.txt")
      sed -i 's#^name: trace-x$#name: trace-x-glm53-free#; s#^model_api: .*#model_api: google-cloud/glm-5.2#' "$VAR/submission.yaml"
    else
      apply_settings "$VAR/submission.yaml" $(grep -v '^#' "$ROOT/dev/lean_settings.txt")
      sed -i "s/^name: trace-x$/name: trace-x-$MODE/" "$VAR/submission.yaml"
      if [ "$MODE" = gemini ]; then
        # Gemini 4 Hydrogen's free tier allows about 20 calls a day, so this variant runs a tighter budget.
        sed -i 's#^model_api: .*#model_api: google-cloud/gemini-4-hydrogen#' "$VAR/submission.yaml"
        apply_settings "$VAR/submission.yaml" MAX_CALLS=14 PLAN_MAX_CALLS=2 VERIFY_MAX_CALLS=2 FIX_MAX_CALLS=2 \
          MIN_CALL_INTERVAL_SEC=13 RESULT_CHARS=20000 PLAN_CHARS=0 REVIEW_CHARS=60000
      fi
    fi
    apply_settings "$VAR/submission.yaml" ${SETTINGS:-}
    git -C "$VAR" -c user.name=trace-x -c user.email=trace-x@localhost commit -qam "$MODE variant"
    mkdir -p "$ROOT/runs"
    uv run python eval/run.py "$VAR" --env-file "$ENV_FILE" --trials 1 --no-export --out "$ROOT/runs/$MODE-$(date +%Y%m%d-%H%M)" "${TASK_ARGS[@]}" ;;
  artifacts) uv run python -m kit artifacts "$ROOT" ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
