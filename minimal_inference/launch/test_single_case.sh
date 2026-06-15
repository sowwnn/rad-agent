#!/usr/bin/env bash
# Run a single CT case through the minimal inference stack (inside container).
# Usage:
#   bash test_single_case.sh [path/to/volume.nii.gz]
#
# If no path is given, uses the first available sample volume under /data/CT-RATE-samples.
# Expects GEMINI_API_KEY set (or loaded via secrets.env on the host before docker run).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd -P)"
RADAGENT_ROOT="${ROOT}/radagent"
MAMBA_ROOT_PREFIX="/opt/micromamba"
TOOLS_RUNTIME_PYTHON="${MAMBA_ROOT_PREFIX}/envs/ctchat-tools-runtime/bin/python"
TOOLS_RUNTIME_PATH="${MAMBA_ROOT_PREFIX}/envs/ctchat-tools-runtime/bin:/opt/micromamba/bin:/usr/local/bin:${PATH}"
PYTHONPATH_RUNTIME="${ROOT}:${RADAGENT_ROOT}"

DATA_ROOT="${RADAGENT_MINIMAL_DATA_ROOT:-/data/local_data}"
MODEL_URL="${CT_AGENT_MODEL_URL:-https://generativelanguage.googleapis.com/v1beta/openai/}"
MODEL_NAME="${CT_AGENT_MODEL_NAME:-gemini-2.5-flash}"
MODEL_API_KEY="${CT_AGENT_API_KEY:-${GEMINI_API_KEY:-${GENAI_API_KEY:-}}}"
TOOLBOX_URL="http://127.0.0.1:8080/mcp"
SERVICE_START_TIMEOUT_SECONDS="3600"

IMAGE_PATH="${1:-}"
if [[ -z "${IMAGE_PATH}" ]]; then
  IMAGE_PATH="$(find /data/CT-RATE-samples -name '*.nii.gz' 2>/dev/null | sort | head -1)"
fi

if [[ -z "${IMAGE_PATH}" ]]; then
  echo "[test-single] ERROR: no image path given and none found under /data/CT-RATE-samples" >&2
  exit 1
fi

if [[ -z "${MODEL_API_KEY}" ]]; then
  echo "[test-single] ERROR: GEMINI_API_KEY not set" >&2
  exit 1
fi

echo "[test-single] image: ${IMAGE_PATH}"
echo "[test-single] model: ${MODEL_NAME} @ ${MODEL_URL}"

cd "${ROOT}"

export RADAGENT_DATA_ROOT="${DATA_ROOT}"

mkdir -p \
  "${DATA_ROOT}/uploads" \
  "${DATA_ROOT}/processed/saved_segmentations" \
  "${DATA_ROOT}/processed/saved_classifier" \
  "${DATA_ROOT}/processed/windowed_images" \
  "${DATA_ROOT}/HF_cache" \
  "${DATA_ROOT}/outputs"

PIDS=()
cleanup() {
  echo "[test-single] shutting down services"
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
    (echo >"/dev/tcp/${host}/${port}") >/dev/null 2>&1 && { echo "[test-single] ${label} ready on ${host}:${port}"; return 0; }
    (( "$(date +%s)" - start >= timeout )) && { echo "[test-single] timeout waiting for ${label}" >&2; return 1; }
    sleep 5
  done
}

echo "[test-single] starting inference stack..."
bash "${ROOT}/launch/start_inference_stack.sh" &
PIDS+=("$!")

if [[ "${SERVE_LOCAL_CT_AGENT:-0}" == "1" ]]; then
  wait_for_port "127.0.0.1" "8000" "ct-agent server" "${SERVICE_START_TIMEOUT_SECONDS}"
fi
wait_for_port "127.0.0.1" "8080" "toolbox proxy" "${SERVICE_START_TIMEOUT_SECONDS}"

echo "[test-single] stack ready — running agent on ${IMAGE_PATH}"

OUTPUT_FILE="${DATA_ROOT}/outputs/test_single_$(date +%Y%m%d_%H%M%S).json"

env \
  PATH="${TOOLS_RUNTIME_PATH}" \
  PYTHONPATH="${PYTHONPATH_RUNTIME}" \
  RADAGENT_DATA_ROOT="${DATA_ROOT}" \
  "${TOOLS_RUNTIME_PYTHON}" \
  -m app.cli.minimal_ct_agent_loop \
  --image-path "${IMAGE_PATH}" \
  --model-url "${MODEL_URL}" \
  --model-name "${MODEL_NAME}" \
  --api-key "${MODEL_API_KEY}" \
  --toolbox-url "${TOOLBOX_URL}" \
  | tee "${OUTPUT_FILE}"

echo "[test-single] output saved to ${OUTPUT_FILE}"
