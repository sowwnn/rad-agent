#!/usr/bin/env bash
# Download ONLY the model weights needed by the single-GPU + Gemini "minimalism"
# configuration into the target directory (default: the host SSD).
#
# What this configuration needs locally (CT-Chat family + classifier):
#   - Llama 3.1 8B Instruct (base for CT-Chat)            [gated: meta-llama]
#   - CT-Chat LoRA adapter (llava-lora-llama_3.1_8B)      [gated: ibrahimhamamci/CT-RATE]
#   - CT-CLIP encoder (extracted from CT-CLIP_v2.pt)      [gated: ibrahimhamamci/CT-RATE]
#   - CT_VocabFine_v2.pt (disease classifier)            [gated: ibrahimhamamci/CT-RATE]
#   - RadBertClassifier.pth (only for F1 text eval)      [optional]
#
#   - MedGemma-4B-it (slice_vqa backend, 4-bit)          [gated: google/medgemma-4b-it]
#
# NOT downloaded (replaced by the Gemini API in this config):
#   - Qwen3-14B + radagent LoRA  (orchestrator -> Gemini)
#
# Prerequisites:
#   1. export HF_TOKEN=...   (a token that has ACCEPTED the licenses for
#      meta-llama/Llama-3.1-8B-Instruct AND ibrahimhamamci/CT-RATE)
#   2. huggingface-cli (or hf) installed and on PATH.
set -euo pipefail

CT_CHAT_MODELS_ROOT="${1:-/media/sowwn/SSD/radagent/ct-chat-models}"
DOWNLOAD_RADBERT="${DOWNLOAD_RADBERT:-0}"   # set 1 to also pull the RadBERT F1-eval checkpoint

# Auth: accept either an exported HF_TOKEN or a stored `huggingface-cli login` session.
if [[ -z "${HF_TOKEN:-}" ]]; then
  if huggingface-cli whoami >/dev/null 2>&1 || hf auth whoami >/dev/null 2>&1; then
    echo "==> Using stored HuggingFace login session."
  else
    echo "ERROR: no HuggingFace auth found." >&2
    echo "       Run 'huggingface-cli login' (token stays out of the shell history)," >&2
    echo "       or export HF_TOKEN=... A token that has ACCEPTED the licenses for" >&2
    echo "       meta-llama/Llama-3.1-8B-Instruct and ibrahimhamamci/CT-RATE is required." >&2
    exit 1
  fi
fi

if command -v hf >/dev/null 2>&1; then
  HF="hf download"
elif command -v huggingface-cli >/dev/null 2>&1; then
  HF="huggingface-cli download"
else
  echo "ERROR: neither 'hf' nor 'huggingface-cli' found on PATH." >&2
  echo "       pip install -U 'huggingface_hub[cli]'" >&2
  exit 1
fi

export HF_HUB_ENABLE_HXET=1
CLIP_DIR="${CT_CHAT_MODELS_ROOT}/models/CT-CLIP-Related"
mkdir -p "${CLIP_DIR}" "${CT_CHAT_MODELS_ROOT}/models/meta-llama"

echo "==> Target: ${CT_CHAT_MODELS_ROOT}"

echo "==> [1/5] CT-CLIP_v2.pt (for the CTViT encoder)"
${HF} ibrahimhamamci/CT-RATE "models/CT-CLIP-Related/CT-CLIP_v2.pt" \
  --repo-type dataset --local-dir "${CT_CHAT_MODELS_ROOT}"

echo "==> [2/5] CT_VocabFine_v2.pt (disease classifier)"
${HF} ibrahimhamamci/CT-RATE "models/CT-CLIP-Related/CT_VocabFine_v2.pt" \
  --repo-type dataset --local-dir "${CT_CHAT_MODELS_ROOT}"

echo "==> [3/5] CT-Chat LoRA adapter (llama_3.1_8b)"
${HF} ibrahimhamamci/CT-RATE \
  --repo-type dataset --include "models/CT-CHAT/llama_3.1_8b/*" \
  --local-dir "${CT_CHAT_MODELS_ROOT}"
# This repo expects the adapter at llava-lora-llama_3.1_8B (note the different name).
if [[ -d "${CT_CHAT_MODELS_ROOT}/models/CT-CHAT/llama_3.1_8b" ]]; then
  rm -rf "${CT_CHAT_MODELS_ROOT}/llava-lora-llama_3.1_8B"
  mv "${CT_CHAT_MODELS_ROOT}/models/CT-CHAT/llama_3.1_8b" \
     "${CT_CHAT_MODELS_ROOT}/llava-lora-llama_3.1_8B"
fi

echo "==> [4/5] Llama 3.1 8B Instruct (CT-Chat base)"
${HF} meta-llama/Llama-3.1-8B-Instruct \
  --local-dir "${CT_CHAT_MODELS_ROOT}/models/meta-llama/Llama-3.1-8B-Instruct"

if [[ "${DOWNLOAD_RADBERT}" == "1" ]]; then
  echo "==> [5/5] RadBertClassifier.pth (F1 text-eval only)"
  ${HF} ibrahimhamamci/CT-RATE "models/RadBertClassifier.pth" \
    --repo-type dataset --local-dir "${CT_CHAT_MODELS_ROOT}"
else
  echo "==> [5/5] Skipping RadBertClassifier.pth (set DOWNLOAD_RADBERT=1 to include it)"
fi

if [[ "${DOWNLOAD_MEDGEMMA:-1}" == "1" ]]; then
  echo "==> MedGemma-4B-it (slice_vqa backend) -> HF cache"
  # No --local-dir: cache it under HF_HOME so from_pretrained("google/medgemma-4b-it")
  # resolves it offline. Requires a token that accepted the google/medgemma license.
  ${HF} google/medgemma-4b-it
else
  echo "==> Skipping MedGemma-4B-it (set DOWNLOAD_MEDGEMMA=1 to include it)"
fi

echo
echo "Download complete. Next: extract the bare CTViT encoder (needs torch)."
echo "Run INSIDE the container (ctchat env has torch):"
echo
echo "  /opt/micromamba/envs/ctchat-tools-runtime/bin/python \\"
echo "    /workspace/minimal_inference/scripts/extract_ct_chat_encoder.py \\"
echo "    --src /data/ct-chat-models/models/CT-CLIP-Related/CT-CLIP_v2.pt \\"
echo "    --dst /data/ct-chat-models/models/CT-CLIP-Related/encoder.pth"
