#!/usr/bin/env bash
# Batch inference + F1 evaluation on CT-RATE split (inside container).
# Usage:
#   bash launch/test_batch.sh [start_id] [end_id]
#
# Env vars (all optional, shown with defaults):
#   BATCH_SPLIT=val
#   BATCH_MAX_CONCURRENT_CASES=4
#   BATCH_MAX_STEPS=60
#   SKIP_EVAL=0   set 1 to skip the F1 eval step
#   GEMINI_API_KEY=...   required (orchestrator)
#   CLAUDE_API_KEY=...   optional (Phase C cross-check critic; unset → gate fails soft)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd -P)"
RADAGENT_ROOT="${ROOT}/radagent"
MAMBA_ROOT_PREFIX="/opt/micromamba"
TOOLS_RUNTIME_PYTHON="${MAMBA_ROOT_PREFIX}/envs/ctchat-tools-runtime/bin/python"
TOOLS_RUNTIME_PATH="${MAMBA_ROOT_PREFIX}/envs/ctchat-tools-runtime/bin:/opt/micromamba/bin:/usr/local/bin:${PATH}"
PYTHONPATH_RUNTIME="${ROOT}:${RADAGENT_ROOT}"

DATA_ROOT="${RADAGENT_MINIMAL_DATA_ROOT:-/data/local_data}"
CT_RATE_ROOT="${RADAGENT_MINIMAL_CT_RATE_ROOT:-/data/CT-RATE}"
CT_CHAT_MODELS_ROOT="${RADAGENT_MINIMAL_CT_CHAT_MODELS_ROOT:-/data/ct-chat-models}"
AGENT_MODELS_ROOT="${DATA_ROOT}/HF_cache"
PRECOMPUTED_SEG_ROOT="${DATA_ROOT}/processed/saved_segmentations"
PRECOMPUTED_CLASSIFIER_ROOT="${DATA_ROOT}/processed/saved_classifier"
WINDOWED_IMAGES_ROOT="${DATA_ROOT}/processed/windowed_images"
OUTPUTS_ROOT="${DATA_ROOT}/outputs"
RADCHEST_CT_ROOT="${RADAGENT_MINIMAL_RADCHEST_CT_ROOT:-/data/RadChestCT}"

BATCH_SPLIT="${BATCH_SPLIT:-val}"
BATCH_START_ID="${1:-${BATCH_START_ID:-0}}"
BATCH_END_ID="${2:-${BATCH_END_ID:-299}}"
BATCH_MAX_CONCURRENT_CASES="${BATCH_MAX_CONCURRENT_CASES:-1}"
BATCH_MAX_STEPS="${BATCH_MAX_STEPS:-60}"

MODEL_URL="${CT_AGENT_MODEL_URL:-https://generativelanguage.googleapis.com/v1beta/openai/}"
MODEL_NAME="${CT_AGENT_MODEL_NAME:-gemini-2.5-flash}"
MODEL_API_KEY="${CT_AGENT_API_KEY:-${GEMINI_API_KEY:-${GENAI_API_KEY:-}}}"
# Phase C cross-check critic (referee.py, Claude Sonnet 4.6). Optional: if unset the
# gate fails soft (final answers accepted without cross-checking).
CLAUDE_API_KEY="${CLAUDE_API_KEY:-}"
TOOLBOX_URL="http://127.0.0.1:8080/mcp"
SERVICE_START_TIMEOUT_SECONDS="3600"

N_CASES=$(( BATCH_END_ID - BATCH_START_ID + 1 ))
BATCH_OUTPUT_DIR="${BATCH_OUTPUT_DIR:-${OUTPUTS_ROOT}/ctrate_report_generation/minimal_inference/${BATCH_SPLIT}_${N_CASES}cases}"

GT_JSON="${CT_RATE_ROOT}/labels/report_generation/report_generation_${BATCH_SPLIT}.json"
RADBERT_PATH="${CT_CHAT_MODELS_ROOT}/models/RadBertClassifier.pth"

if [[ -z "${MODEL_API_KEY}" ]]; then
  echo "[test-batch] ERROR: GEMINI_API_KEY not set" >&2
  exit 1
fi

echo "[test-batch] split=${BATCH_SPLIT} ids=${BATCH_START_ID}–${BATCH_END_ID} concurrent=${BATCH_MAX_CONCURRENT_CASES}"
echo "[test-batch] model: ${MODEL_NAME} @ ${MODEL_URL}"
if [[ -n "${CLAUDE_API_KEY}" ]]; then
  echo "[test-batch] cross-check critic: ENABLED (claude-sonnet-4-6)"
else
  echo "[test-batch] cross-check critic: disabled (CLAUDE_API_KEY unset → gate fails soft)"
fi
echo "[test-batch] output: ${BATCH_OUTPUT_DIR}"

cd "${ROOT}"

export RADAGENT_DATA_ROOT="${DATA_ROOT}"
export RADAGENT_CT_RATE_ROOT="${CT_RATE_ROOT}"
export RADAGENT_CT_CHAT_MODELS_ROOT="${CT_CHAT_MODELS_ROOT}"
export RADAGENT_AGENT_MODELS_ROOT="${AGENT_MODELS_ROOT}"
export RADAGENT_PRECOMPUTED_SEG_ROOT="${PRECOMPUTED_SEG_ROOT}"
export RADAGENT_PRECOMPUTED_CLASSIFIER_ROOT="${PRECOMPUTED_CLASSIFIER_ROOT}"
export RADAGENT_WINDOWED_IMAGES_ROOT="${WINDOWED_IMAGES_ROOT}"
export RADAGENT_OUTPUTS_ROOT="${OUTPUTS_ROOT}"
export RADAGENT_RADCHEST_CT_ROOT="${RADCHEST_CT_ROOT}"

mkdir -p \
  "${DATA_ROOT}/uploads" \
  "${DATA_ROOT}/processed/saved_segmentations" \
  "${DATA_ROOT}/processed/saved_classifier" \
  "${DATA_ROOT}/processed/windowed_images" \
  "${DATA_ROOT}/HF_cache" \
  "${OUTPUTS_ROOT}" \
  "${BATCH_OUTPUT_DIR}"

PIDS=()
cleanup() {
  echo "[test-batch] shutting down services"
  for pid in "${PIDS[@]:-}"; do
    kill "${pid}" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

wait_for_port() {
  local host="$1" port="$2" label="$3" timeout="$4"
  local start; start="$(date +%s)"
  while true; do
    (echo >"/dev/tcp/${host}/${port}") >/dev/null 2>&1 && { echo "[test-batch] ${label} ready on ${host}:${port}"; return 0; }
    (( "$(date +%s)" - start >= timeout )) && { echo "[test-batch] timeout waiting for ${label}" >&2; return 1; }
    sleep 5
  done
}

echo "[test-batch] starting inference stack..."
bash "${ROOT}/launch/start_inference_stack.sh" &
PIDS+=("$!")

if [[ "${SERVE_LOCAL_CT_AGENT:-0}" == "1" ]]; then
  wait_for_port "127.0.0.1" "8000" "ct-agent server" "${SERVICE_START_TIMEOUT_SECONDS}"
fi
wait_for_port "127.0.0.1" "8080" "toolbox proxy" "${SERVICE_START_TIMEOUT_SECONDS}"

echo "[test-batch] stack ready — starting batch inference"

env \
  PATH="${TOOLS_RUNTIME_PATH}" \
  PYTHONPATH="${PYTHONPATH_RUNTIME}" \
  RADAGENT_DATA_ROOT="${DATA_ROOT}" \
  RADAGENT_CT_RATE_ROOT="${CT_RATE_ROOT}" \
  RADAGENT_CT_CHAT_MODELS_ROOT="${CT_CHAT_MODELS_ROOT}" \
  RADAGENT_AGENT_MODELS_ROOT="${AGENT_MODELS_ROOT}" \
  RADAGENT_PRECOMPUTED_SEG_ROOT="${PRECOMPUTED_SEG_ROOT}" \
  RADAGENT_PRECOMPUTED_CLASSIFIER_ROOT="${PRECOMPUTED_CLASSIFIER_ROOT}" \
  RADAGENT_WINDOWED_IMAGES_ROOT="${WINDOWED_IMAGES_ROOT}" \
  RADAGENT_OUTPUTS_ROOT="${OUTPUTS_ROOT}" \
  RADAGENT_RADCHEST_CT_ROOT="${RADCHEST_CT_ROOT}" \
  CLAUDE_API_KEY="${CLAUDE_API_KEY}" \
  "${TOOLS_RUNTIME_PYTHON}" \
  -m app.cli.minimal_ct_agent_batch \
  --split "${BATCH_SPLIT}" \
  --start-id "${BATCH_START_ID}" \
  --end-id "${BATCH_END_ID}" \
  --max-concurrent-cases "${BATCH_MAX_CONCURRENT_CASES}" \
  --output-dir "${BATCH_OUTPUT_DIR}" \
  --model-url "${MODEL_URL}" \
  --model-name "${MODEL_NAME}" \
  --api-key "${MODEL_API_KEY}" \
  --toolbox-url "${TOOLBOX_URL}" \
  --max-steps "${BATCH_MAX_STEPS}"

echo "[test-batch] inference done — results in ${BATCH_OUTPUT_DIR}"

if [[ "${SKIP_EVAL:-0}" == "1" ]]; then
  echo "[test-batch] SKIP_EVAL=1 — skipping F1 evaluation"
  exit 0
fi

if [[ ! -f "${GT_JSON}" ]]; then
  echo "[test-batch] WARNING: GT labels not found at ${GT_JSON} — skipping F1 eval"
  echo "[test-batch] (CT-RATE labels/ folder required; set SKIP_EVAL=1 to suppress this warning)"
  exit 0
fi

if [[ ! -f "${RADBERT_PATH}" ]]; then
  echo "[test-batch] WARNING: RadBertClassifier.pth not found at ${RADBERT_PATH}"
  echo "[test-batch] Download it with: DOWNLOAD_RADBERT=1 bash scripts/download_minimal_models.sh"
  echo "[test-batch] Skipping F1 eval."
  exit 0
fi

echo "[test-batch] running F1 evaluation..."

env \
  PATH="${TOOLS_RUNTIME_PATH}" \
  PYTHONPATH="${PYTHONPATH_RUNTIME}" \
  RADAGENT_CT_CHAT_MODELS_ROOT="${CT_CHAT_MODELS_ROOT}" \
  "${TOOLS_RUNTIME_PYTHON}" \
  "${ROOT}/scripts/eval_f1.py" \
  --output-dir "${BATCH_OUTPUT_DIR}" \
  --gt-path "${GT_JSON}" \
  --radbert-path "${RADBERT_PATH}" \
  --split "${BATCH_SPLIT}"

echo "[test-batch] all done"
