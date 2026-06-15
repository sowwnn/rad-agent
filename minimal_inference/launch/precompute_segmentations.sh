#!/usr/bin/env bash
# Warm the TotalSegmentator cache for a CT-RATE split on a FREE GPU, before the
# agent runs. Populates PRECOMPUTED_SEG so the effusion / anatomy tools skip
# inference at rollout time (no GPU contention -> no OOM on pleural_pericard_effusion).
#
# Usage (inside the tool_box container):
#   bash launch/precompute_segmentations.sh [start_id] [end_id]
#
# Env vars (optional, shown with defaults):
#   BATCH_SPLIT=val
#   PRECOMPUTE_DEVICE=gpu        gpu | cpu | gpu:N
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
PRECOMPUTED_SEG_ROOT="${DATA_ROOT}/processed/saved_segmentations"

BATCH_SPLIT="${BATCH_SPLIT:-val}"
START_ID="${1:-${BATCH_START_ID:-0}}"
END_ID="${2:-${BATCH_END_ID:-19}}"
PRECOMPUTE_DEVICE="${PRECOMPUTE_DEVICE:-gpu}"
PRECOMPUTE_WORKERS="${PRECOMPUTE_WORKERS:-1}"

echo "[precompute] split=${BATCH_SPLIT} ids=${START_ID}-${END_ID} device=${PRECOMPUTE_DEVICE}"
echo "[precompute] cache dir: ${PRECOMPUTED_SEG_ROOT}"

mkdir -p "${PRECOMPUTED_SEG_ROOT}"

cd "${ROOT}"

env \
  PATH="${TOOLS_RUNTIME_PATH}" \
  PYTHONPATH="${PYTHONPATH_RUNTIME}" \
  RADAGENT_DATA_ROOT="${DATA_ROOT}" \
  RADAGENT_CT_RATE_ROOT="${CT_RATE_ROOT}" \
  RADAGENT_PRECOMPUTED_SEG_ROOT="${PRECOMPUTED_SEG_ROOT}" \
  "${TOOLS_RUNTIME_PYTHON}" \
  scripts/precompute_segmentations.py \
  --split "${BATCH_SPLIT}" \
  --start-id "${START_ID}" \
  --end-id "${END_ID}" \
  --device "${PRECOMPUTE_DEVICE}" \
  --workers "${PRECOMPUTE_WORKERS}"

echo "[precompute] done — masks cached in ${PRECOMPUTED_SEG_ROOT}"
