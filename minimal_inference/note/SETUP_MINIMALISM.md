# Minimalism setup — single GPU (RTX 4090, 24 GB) + Gemini API

This is a slimmed-down configuration of `minimal_inference` for a **single 24 GB GPU**.
It replaces every general-purpose LLM with the **Google Gemini API** and keeps only the
specialized 3D CT models on the local GPU.

## What runs where

| Component | Default stack | This config |
| --- | --- | --- |
| Orchestrator (agent brain) | Qwen3-14B via vLLM (GPU) | **Gemini API** (`gemini-2.5-flash`) |
| `slice_vqa_tool` | Gemma-3-27B via vLLM (GPU) | **Gemini API** |
| `ct_vqa_tool` (CT-Chat) | Llama 3.1 8B + CT-CLIP (GPU) | **GPU 0, 4-bit** |
| `report_generation_tool` (CT-Chat) | Llama 3.1 8B + CT-CLIP (GPU) | **GPU 0, 4-bit** |
| `disease_classifier_tool` (CT-CLIP) | GPU | **GPU 0** |
| segmentation (anatomy/effusion) | GPU | **GPU 0** (TotalSegmentator) |
| windowing / slice selection | CPU | CPU |

Why this split: the orchestrator and `slice_vqa` are generic LLM/2D-VQA tasks that an
API can do. `ct_vqa`, `report_generation`, and `disease_classifier` ingest the **3D CT
volume** through a custom CT-CLIP encoder — no public API accepts that input, so they
must stay local.

## GPU memory budget (≈24 GB)

- 2× CT-Chat (Llama 3.1 8B in **4-bit** ≈ 5–6 GB each) ≈ 11–12 GB
- disease classifier (CT-CLIP) ≈ 3–4 GB
- TotalSegmentator (transient) ≈ 2–3 GB
- 3D volume tensors + activations ≈ 2–3 GB

4-bit is **on by default** (`CT_CHAT_LOAD_4BIT=1`). With 4-bit, the CT-Chat LoRA adapter
is kept unmerged (PEFT cannot merge into a quantized base). If you ever get OOM, drop to a
single CT-Chat server or precompute the classifier/segmentations offline.

## What you must provide

1. **HuggingFace token** with **accepted licenses** for:
   - `meta-llama/Llama-3.1-8B-Instruct` (Meta Llama license)
   - `ibrahimhamamci/CT-RATE` (gated dataset)
   ```bash
   export HF_TOKEN=hf_xxx
   ```
2. **Gemini API key** (Google AI Studio):
   ```bash
   export GEMINI_API_KEY=...
   ```

## Disk layout (host SSD: `/media/sowwn/SSD`)

The container bind-mounts the SSD at `/data`. Only model weights + a few sample CT
volumes are needed (the **full** CT-RATE dataset is multi-TB and is NOT required for
inference).

```text
/media/sowwn/SSD/radagent/
├── ct-chat-models/                 # downloaded model weights (~30 GB)
│   ├── llava-lora-llama_3.1_8B/
│   └── models/
│       ├── CT-CLIP-Related/{encoder.pth, CT_VocabFine_v2.pt}
│       └── meta-llama/Llama-3.1-8B-Instruct/
├── CT-RATE/                        # (optional) a few sample .nii.gz volumes to test
└── local_data/                     # runtime registry, processed caches, outputs
```

## Step-by-step

### 1. Download the model weights to the SSD (on the host)
```bash
export HF_TOKEN=hf_xxx
cd minimal_inference
bash scripts/download_minimal_models.sh /media/sowwn/SSD/radagent/ct-chat-models
```
This pulls Llama 3.1 8B, the CT-Chat LoRA, CT_VocabFine_v2.pt and CT-CLIP_v2.pt. It does
**not** pull Qwen3-14B or Gemma-3-27B (replaced by Gemini).

### 2. Build the image
```bash
cd minimal_inference
docker build -f infra/Dockerfile -t minimal-inference .
```
This image adds `bitsandbytes` to the CT-Chat env so 4-bit works.

### 3. Extract the CT-CLIP encoder (inside the container, once)
```bash
docker run --rm --gpus all \
  -v /media/sowwn/SSD/radagent:/data \
  --entrypoint /opt/micromamba/envs/ctchat-tools-runtime/bin/python \
  minimal-inference \
  /workspace/minimal_inference/scripts/extract_ct_chat_encoder.py \
  --src /data/ct-chat-models/models/CT-CLIP-Related/CT-CLIP_v2.pt \
  --dst /data/ct-chat-models/models/CT-CLIP-Related/encoder.pth
```

### 4. Start the container
```bash
docker run --rm -it --gpus all \
  --name minimal-inference-cli \
  -e HF_TOKEN="${HF_TOKEN}" \
  -e GEMINI_API_KEY="${GEMINI_API_KEY}" \
  -v /media/sowwn/SSD/radagent:/data \
  --entrypoint /bin/bash \
  minimal-inference
```

### 5. Start the stack (inside the container)
```bash
bash launch/start_inference_stack.sh
```
The orchestrator vLLM server is **skipped** (`SERVE_LOCAL_CT_AGENT` unset → external API).
Only the tool node + toolbox proxy come up.

### 6. Run single-case inference (second shell)
```bash
docker exec -it minimal-inference-cli /bin/bash

TOOLS_PYTHON="/opt/micromamba/envs/ctchat-tools-runtime/bin/python"
"${TOOLS_PYTHON}" -m app.cli.minimal_ct_agent_loop \
  --image-path /data/CT-RATE/<some_case>.nii.gz \
  --model-url "https://generativelanguage.googleapis.com/v1beta/openai/" \
  --model-name "gemini-2.5-flash" \
  --api-key "${GEMINI_API_KEY}"
```

### Batch inference
`launch/run_minimal_batch_inference.sh` already defaults to the Gemini endpoint and the
`/data` paths. It also needs the CT-RATE split manifests under `/data/CT-RATE/labels/...`
(see the main README) — batch mode is only useful if you have the CT-RATE val/test splits.

## Configuration knobs

| Env var | Default | Meaning |
| --- | --- | --- |
| `CT_AGENT_MODEL_URL` | Gemini OpenAI endpoint | Orchestrator base URL |
| `CT_AGENT_MODEL_NAME` | `gemini-2.5-flash` | Orchestrator model |
| `SLICE_VQA_BACKEND` | `gemini` | `gemini` or `vllm` (local Gemma) |
| `SLICE_VQA_GEMINI_MODEL` | `gemini-2.5-flash` | slice_vqa Gemini model |
| `CT_CHAT_LOAD_4BIT` | `1` | 4-bit CT-Chat (set `0` for bf16) |
| `SERVE_LOCAL_CT_AGENT` | `0` | `1` to serve Qwen locally instead of API |
| `RADAGENT_MINIMAL_CT_CHAT_MODELS_ROOT` | `/data/ct-chat-models` | model weights dir |
| `RADAGENT_MINIMAL_DATA_ROOT` | `/data/local_data` | runtime/output dir |

## Caveats

- **Quality**: the released agent (Qwen3-14B) was RL-trained for this exact JSON tool
  loop. Gemini is not fine-tuned for it, so the orchestration quality may differ. The
  `gemini-2.5-flash` default is a starting point — try `gemini-2.5-pro` if outputs are
  poor.
- Tool results are relabeled `tool → user` for the external API (see `api_messages` in
  `app/runtime/agent_runtime.py`), since the agent uses a custom JSON protocol, not native
  OpenAI tool calls.
- If 4-bit CT-Chat misbehaves, set `CT_CHAT_LOAD_4BIT=0` and run a single CT-Chat server.
