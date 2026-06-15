#!/usr/bin/env bash
# Verify-first batch inference + F1 evaluation (v1stRad pipeline).
# Thay thế test_batch.sh: dùng verify_first_batch.py thay vì minimal_ct_agent_batch.py.
#
# Khác với test_batch.sh:
#   1. Gọi app.cli.verify_first_batch (static-routing, 5-8 paid call/ca)
#   2. KHÔNG cần MODEL_URL/MODEL_NAME/MODEL_API_KEY (không có Gemini orchestrator loop)
#   3. Không start slice_vqa MedGemma server — Claude gọi trực tiếp qua CLAUDE_API_KEY
#   4. Vẫn start CT-Chat (ct_vqa_tool) cho nhánh 3D
#
# Usage:
#   bash launch/test_batch_vfr.sh [start_id] [end_id]
#
# Env vars:
#   CLAUDE_API_KEY    bắt buộc (C1-C3 2D + confirm 3D)
#   GENAI_API_KEY     bắt buộc (global_review + report writer)
#   BATCH_SPLIT       val | test (default: val)
#   BATCH_MAX_CONCURRENT_CASES  (default: 2, giảm vì nhiều API call/ca hơn)
#   SKIP_EVAL         1 → bỏ qua F1 eval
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
PRECOMPUTED_SEG_ROOT="${DATA_ROOT}/processed/saved_segmentations"
PRECOMPUTED_CLASSIFIER_ROOT="${DATA_ROOT}/processed/saved_classifier"
WINDOWED_IMAGES_ROOT="${DATA_ROOT}/processed/windowed_images"
OUTPUTS_ROOT="${DATA_ROOT}/outputs"

BATCH_SPLIT="${BATCH_SPLIT:-val}"
BATCH_START_ID="${1:-${BATCH_START_ID:-0}}"
BATCH_END_ID="${2:-${BATCH_END_ID:-19}}"
BATCH_MAX_CONCURRENT_CASES="${BATCH_MAX_CONCURRENT_CASES:-1}"
TOOLBOX_URL="http://127.0.0.1:8080/mcp"
SERVICE_START_TIMEOUT_SECONDS="3600"

N_CASES=$(( BATCH_END_ID - BATCH_START_ID + 1 ))
BATCH_OUTPUT_DIR="${BATCH_OUTPUT_DIR:-${OUTPUTS_ROOT}/ctrate_report_generation/verify_first/${BATCH_SPLIT}_${N_CASES}cases_$(date +%Y%m%d_%H%M%S)}"

GT_JSON="${CT_RATE_ROOT}/labels/report_generation/report_generation_${BATCH_SPLIT}.json"
RADBERT_PATH="${CT_CHAT_MODELS_ROOT}/models/RadBertClassifier.pth"

# Kiểm tra keys bắt buộc
if [[ -z "${GENAI_API_KEY:-}${GEMINI_API_KEY:-}" ]]; then
  echo "[vfr-batch] ERROR: GENAI_API_KEY not set (required for report writer + Gemini slice_vqa)" >&2
  exit 1
fi
_vqa_backend="${SLICE_VQA_BACKEND:-gemini}"
if [[ "${_vqa_backend}" == "claude" ]] && [[ -z "${CLAUDE_API_KEY:-}" ]]; then
  echo "[vfr-batch] ERROR: SLICE_VQA_BACKEND=claude but CLAUDE_API_KEY not set" >&2
  exit 1
fi

echo "[vfr-batch] pipeline: verify-first (v1stRad)"
echo "[vfr-batch] split=${BATCH_SPLIT} ids=${BATCH_START_ID}-${BATCH_END_ID} concurrent=${BATCH_MAX_CONCURRENT_CASES}"
echo "[vfr-batch] output: ${BATCH_OUTPUT_DIR}"

cd "${ROOT}"

export RADAGENT_DATA_ROOT="${DATA_ROOT}"
export RADAGENT_CT_RATE_ROOT="${CT_RATE_ROOT}"
export RADAGENT_CT_CHAT_MODELS_ROOT="${CT_CHAT_MODELS_ROOT}"
export RADAGENT_PRECOMPUTED_SEG_ROOT="${PRECOMPUTED_SEG_ROOT}"
export RADAGENT_PRECOMPUTED_CLASSIFIER_ROOT="${PRECOMPUTED_CLASSIFIER_ROOT}"
export RADAGENT_WINDOWED_IMAGES_ROOT="${WINDOWED_IMAGES_ROOT}"
export RADAGENT_OUTPUTS_ROOT="${OUTPUTS_ROOT}"
export GENAI_API_KEY="${GENAI_API_KEY:-${GEMINI_API_KEY:-}}"
export GEMINI_API_KEY="${GEMINI_API_KEY:-${GENAI_API_KEY:-}}"
export CLAUDE_API_KEY="${CLAUDE_API_KEY:-}"
# Verify-first gọi slice_vqa trực tiếp — không dùng MedGemma slice_vqa server
export SLICE_VQA_BACKEND="${SLICE_VQA_BACKEND:-gemini}"

mkdir -p \
  "${DATA_ROOT}/processed/saved_segmentations" \
  "${DATA_ROOT}/processed/saved_classifier" \
  "${DATA_ROOT}/processed/windowed_images" \
  "${OUTPUTS_ROOT}" \
  "${BATCH_OUTPUT_DIR}"

PIDS=()
cleanup() {
  echo "[vfr-batch] shutting down services"
  for pid in "${PIDS[@]:-}"; do kill "${pid}" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

wait_for_port() {
  local host="$1" port="$2" label="$3" timeout="$4"
  local start; start="$(date +%s)"
  while true; do
    (echo >"/dev/tcp/${host}/${port}") >/dev/null 2>&1 && { echo "[vfr-batch] ${label} ready"; return 0; }
    (( "$(date +%s)" - start >= timeout )) && { echo "[vfr-batch] timeout: ${label}" >&2; return 1; }
    sleep 5
  done
}

# Chỉ cần CT-Chat toolbox (không cần slice_vqa MedGemma)
echo "[vfr-batch] starting CT-Chat toolbox..."
bash "${ROOT}/launch/start_inference_stack.sh" &
PIDS+=("$!")
wait_for_port "127.0.0.1" "8080" "toolbox proxy" "${SERVICE_START_TIMEOUT_SECONDS}"

echo "[vfr-batch] toolbox ready — starting verify-first inference"

env \
  PATH="${TOOLS_RUNTIME_PATH}" \
  PYTHONPATH="${PYTHONPATH_RUNTIME}" \
  RADAGENT_DATA_ROOT="${DATA_ROOT}" \
  RADAGENT_CT_RATE_ROOT="${CT_RATE_ROOT}" \
  RADAGENT_CT_CHAT_MODELS_ROOT="${CT_CHAT_MODELS_ROOT}" \
  RADAGENT_PRECOMPUTED_SEG_ROOT="${PRECOMPUTED_SEG_ROOT}" \
  RADAGENT_PRECOMPUTED_CLASSIFIER_ROOT="${PRECOMPUTED_CLASSIFIER_ROOT}" \
  RADAGENT_WINDOWED_IMAGES_ROOT="${WINDOWED_IMAGES_ROOT}" \
  RADAGENT_OUTPUTS_ROOT="${OUTPUTS_ROOT}" \
  GENAI_API_KEY="${GENAI_API_KEY}" \
  GEMINI_API_KEY="${GEMINI_API_KEY}" \
  CLAUDE_API_KEY="${CLAUDE_API_KEY}" \
  "${TOOLS_RUNTIME_PYTHON}" \
  -m app.cli.verify_first_batch \
  --split "${BATCH_SPLIT}" \
  --start-id "${BATCH_START_ID}" \
  --end-id "${BATCH_END_ID}" \
  --max-concurrent "${BATCH_MAX_CONCURRENT_CASES}" \
  --output-dir "${BATCH_OUTPUT_DIR}" \
  --toolbox-url "${TOOLBOX_URL}"

echo "[vfr-batch] inference done — results in ${BATCH_OUTPUT_DIR}"

if [[ "${SKIP_EVAL:-0}" == "1" ]]; then
  echo "[vfr-batch] SKIP_EVAL=1 — skipping F1 eval"
  exit 0
fi

if [[ ! -f "${GT_JSON}" ]]; then
  echo "[vfr-batch] WARNING: GT labels not found — skipping F1 eval"
  exit 0
fi

if [[ ! -f "${RADBERT_PATH}" ]]; then
  echo "[vfr-batch] WARNING: RadBertClassifier.pth not found — skipping F1 eval"
  exit 0
fi

echo "[vfr-batch] running F1 evaluation..."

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

echo "[vfr-batch] all done"
