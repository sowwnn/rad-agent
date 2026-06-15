# RadAgent — Minimalism Branch Plan & Progress

Branch: `minimalism`
Mục tiêu: chạy được RadAgent inference trên **1× RTX 4090 (24GB)** bằng cách thay toàn
bộ LLM mục đích chung bằng **Google Gemini API**, chỉ giữ các model 3D chuyên biệt trên
GPU local. Hướng tới đánh giá micro/macro F1 trên (một phần) test set CT-RATE.

Tài liệu này tổng kết: (1) bối cảnh phần cứng, (2) các quyết định kiến trúc, (3) thay
đổi code đã làm, (4) sự thật về dataset đã xác minh, (5) trạng thái hiện tại,
(6) roadmap tiếp theo, (7) rủi ro/việc còn mở.

Tài liệu hướng dẫn vận hành chi tiết: xem [SETUP_MINIMALISM.md](SETUP_MINIMALISM.md).

---

## 1. Phần cứng & môi trường

| Thành phần | Thực tế |
| --- | --- |
| GPU | 1× RTX 4090, 24 GB |
| SSD | `/media/sowwn/SSD` — 234GB (≈200GB trống). Chứa model weights + venv tải. |
| HDD | `/mnt/HDD` (WD 4TB) — **1.1TB trống**. Dành cho dataset eval lớn. |
| Đĩa hệ thống | `/` nvme 915G, chỉ ~111GB trống → KHÔNG dùng cho data. |
| conda/micromamba | KHÔNG có → bắt buộc đi đường **Docker** (image tự đóng gói 3 micromamba env). |
| Docker, CUDA 12.x, nvcc | Có sẵn. |
| uv | Có (0.6.16) — dùng tạo venv tải HF. |

---

## 2. Quyết định kiến trúc

Phân loại model theo "generic (thay API được)" vs "3D chuyên biệt (bắt buộc local)":

| Thành phần | Mặc định repo | Cấu hình minimalism |
| --- | --- | --- |
| Orchestrator (bộ não agent) | Qwen3-14B vLLM (GPU) | **Gemini API** (`gemini-2.5-flash`) |
| `slice_vqa_tool` | Gemma-3-27B vLLM (GPU) | **Gemini API** |
| `ct_vqa_tool` (CT-Chat) | Llama 3.1 8B + CT-CLIP (GPU) | **GPU 0, 4-bit** |
| `report_generation_tool` (CT-Chat) | Llama 3.1 8B + CT-CLIP (GPU) | **GPU 0, 4-bit** |
| `disease_classifier_tool` (CT-CLIP) | GPU | **GPU 0** |
| anatomy/effusion segmentation | GPU | **GPU 0** (TotalSegmentator full-res) |
| windowing / slice selection | CPU | CPU |

Lý do: orchestrator + slice_vqa là LLM/VQA-2D generic → API làm được. `ct_vqa`,
`report_generation`, `disease_classifier` ăn **volume CT 3D** qua encoder CT-CLIP → không
API public nào nhận input này → phải local.

**Ngân sách VRAM (~24GB):** 2× CT-Chat 4-bit (~5–6GB mỗi cái) + classifier (~3–4GB) +
TotalSegmentator (transient ~2–3GB) + tensor 3D (~2–3GB). 4-bit bật mặc định; khi 4-bit
thì LoRA giữ nguyên không merge (PEFT không merge được vào base quantize).

---

## 3. Thay đổi code đã làm (branch `minimalism`)

### Thay LLM → Gemini
- **`app/runtime/agent_runtime.py`**
  - Bỏ `extra_body={"chat_template_kwargs":...}` (vLLM-only) khi gọi API ngoài.
  - Thêm `api_messages()`: remap `role:"tool"` → `role:"user"` cho provider ngoài, vì
    agent dùng JSON-action protocol tự chế (không phải native OpenAI tool-calls) nên
    Gemini/OpenAI sẽ từ chối message `tool` không gắn `tool_call_id`.
- **`radagent/tools/slice_vqa_tool.py`**
  - `__main__` chọn backend qua `SLICE_VQA_BACKEND` (mặc định `gemini`, fallback `vllm`).
  - `GeminiSliceVQATool`: đọc `GENAI_API_KEY`/`GEMINI_API_KEY`, model qua
    `SLICE_VQA_GEMINI_MODEL` (mặc định `gemini-2.5-flash`), fail rõ ràng nếu thiếu key.

### Vừa 1 GPU 24GB
- **`radagent/toolbox_src/CT_CHAT_main/ct_chat_full_model.py`**
  - `CT_CHAT_LOAD_4BIT` (mặc định `1`) / `CT_CHAT_LOAD_8BIT`; tự tắt merge LoRA khi quantize.
  - Bỏ phụ thuộc bắt buộc vào `train_metadata.csv` (load lazy — vốn không dùng trong
    `run_batch` vì code spacing đã comment).
- **`infra/Dockerfile`**: thêm `bitsandbytes==0.48.1` vào env `ctchat-tools-runtime`.

### Launch scripts (dồn 1 GPU + bỏ orchestrator local)
- **`launch/start_inference_stack.sh`**: bỏ qua serve Qwen local trừ khi
  `SERVE_LOCAL_CT_AGENT=1`; `DATA_ROOT` khớp với tool node.
- **`launch/start_tool_node_simple.sh`**: mọi tool GPU → **GPU 0**, slice_vqa → **cpu**;
  paths → `/data/...` (SSD bind-mount); export passthrough Gemini key + cảnh báo sớm.
- **`launch/run_minimal_batch_inference.sh`**: model mặc định Gemini endpoint, paths SSD,
  bỏ chờ port 8000 khi không serve orchestrator local.

### File mới
- **`SETUP_MINIMALISM.md`** — hướng dẫn vận hành đầy đủ.
- **`scripts/download_minimal_models.sh`** — chỉ tải ~30GB cần (bỏ Qwen + Gemma).
- **`scripts/extract_ct_chat_encoder.py`** — trích `encoder.pth` từ `CT-CLIP_v2.pt`.
- **`/.gitignore`** (repo root) — chặn `secrets.env`, `.env`, `*.key`, `__pycache__`, ...
- **`/secrets.env`** (repo root, chmod 600, gitignored) — HF token + Gemini key.

---

## 4. Sự thật về dataset (đã xác minh)

- CT-RATE public chỉ có **train** (~25k vol) + **valid** (3038 vol / 1304 bệnh nhân).
- **Test set report-generation = `report_generation_test.json`**, lọc từ
  `valid_vqa.json` = **toàn bộ official valid** → **3039 case** (1 report/volume).
  Không có test subset nhỏ hơn trong paper.
- `internal_train/internal_val` carve từ official **train** → chỉ để TRAIN → **bỏ qua**.
- Kích thước raw .nii.gz: trung bình ~190MB/volume.
  - Full test (3039) ≈ **494 GB** → vừa HDD (1.1TB), KHÔNG vừa SSD.
  - Tải tỉ lệ thuận: **300 case ≈ 57GB**, 500 ≈ 95GB.
- Không có "bản preprocessed nhỏ hơn" để tải: resize 480×480×240 chạy **on-the-fly trong
  RAM** mỗi case, tensor dense (~110–220MB) không nhỏ hơn file gốc.
- GT labels: `multi_abnormality_labels/valid_predicted_labels.csv` (3038 dòng, 0.17MB,
  18 bệnh lý).

### Chi phí thực tế (3 ràng buộc)
| Ràng buộc | Full 3039 | Subset 300 |
| --- | --- | --- |
| Đĩa | 494GB (HDD) | ~57GB |
| Tải @ 8MB/s (network-bound) | ~17h | ~2h |
| Preprocess seg full-res @ ~3–5ph/case (GPU) | ~15–25h | ~1.5–2.5h |
| Inference agent loop + Gemini | nhiều ngày + ~$500–1000 | vừa phải |

**Quan trọng:** orchestrator = Gemini (không phải Qwen RL-trained của paper) → F1 đo được
là *"RadAgent-Gemini"*, **không khớp** số paper (vd +35.4%). Đây là một hệ khác.

---

## 5. Trạng thái hiện tại (tính tới phiên làm việc này)

- [x] Code minimalism xong, syntax-checked (py_compile + bash -n). **Chưa commit** (theo ý
      người dùng — đang ở working tree).
- [x] HF login (`huggingface-cli`/`hf`), venv tải tại `/media/sowwn/SSD/radagent/.venv-dl`.
- [x] `secrets.env` đã điền HF token + `GEMINI_API_KEY` + `GENAI_API_KEY`.
- [~] **Đang tải ~31GB model** về `/media/sowwn/SSD/radagent/ct-chat-models`
      (CT-CLIP_v2 + CT_VocabFine + CT-Chat LoRA + Llama 3.1 8B). Watcher nền đang canh.
- [x] 2 volume smoke-test đã tải: `/media/sowwn/SSD/radagent/CT-RATE-samples/.../valid_1_a_{1,2}.nii.gz`.
- [ ] Extract encoder, build Docker, chạy 1 case — chờ model tải xong.

---

## 6. Roadmap tiếp theo

### Bước A — Smoke test 1 case (khử rủi ro tích hợp) ← kế tiếp
1. Extract encoder (`scripts/extract_ct_chat_encoder.py`, chạy trong container).
2. `docker build -f infra/Dockerfile -t minimal-inference .`
3. `docker run ... -e HF_TOKEN -e GEMINI_API_KEY -v /media/sowwn/SSD/radagent:/data`
4. `start_inference_stack.sh` → chạy `minimal_ct_agent_loop` trên 1 volume mẫu.
5. **Đo thời gian thật từng tool** (seg, ct_chat, classifier, mỗi Gemini call) trên 4090.
   Xác nhận: Gemini orchestrator parse JSON OK, 4-bit CT-Chat nạp vừa VRAM, remap
   tool→user hoạt động.

### Bước B — Pipeline F1 trên subset
1. Tạo `report_generation_test.json`: lọc `report_generation` từ `valid_vqa.json` (đã có
   sẵn ở `/tmp/ctvqa`, cần đưa vào layout `labels/report_generation/`).
2. Chọn **300 case ngẫu nhiên** (seed cố định) → tải đúng 300 volume về `/mnt/HDD`.
3. Đặt GT labels `valid_predicted_labels.csv` → `valid_labels.csv` đúng vị trí.
4. Chạy batch (`run_minimal_batch_inference.sh`) → sinh report cho 300 case (ART
   trajectory/ + fails/).
5. Wire **eval F1**: dùng `radagent/evaluation/text_classifier_CT_pathology.py` (RadBERT,
   cần tải `RadBertClassifier.pth` — `DOWNLOAD_RADBERT=1`) phân loại report sinh ra →
   so với GT → `compute_metrics.py` ra micro/macro F1.
   - *Lưu ý:* eval scripts nằm ở repo `radagent/` (env đầy đủ), không phải minimal_inference.
     Cần port phần F1 sang chạy được trong container (env có torch+transformers), hoặc dựng
     venv uv riêng cho RadBERT.
6. Ra **bảng F1 đầu tiên** (RadAgent-Gemini, 300 case).

### Bước C — Scale (tùy chọn)
- Đổi range 300 → 3039, tải full về `/mnt/HDD` (~17h), chạy qua đêm/cuối tuần.
- Cân nhắc precompute segmentation 1 lượt rồi cache (`PRECOMPUTED_SEG_ROOT`) để re-run rẻ.

### Bước D — (Nếu muốn khớp paper) orchestrator Qwen local
- Tải Qwen3-14B + radagent LoRA (~28GB), đặt `SERVE_LOCAL_CT_AGENT=1`, bỏ Gemini cho
  orchestrator. Nặng VRAM hơn (phải cân lại layout 24GB), nhưng tái lập đúng số paper.

---

## 7. Rủi ro & việc còn mở

- **4-bit CT-Chat chưa chạy thử** trên phần cứng này — bitsandbytes 0.48.1 + transformers
  4.44 + torch 2.8: cần xác nhận ở Bước A. Fallback: `CT_CHAT_LOAD_4BIT=0` + chỉ 1 CT-Chat.
- **Gemini orchestrator chưa kiểm chứng** parse được JSON-action protocol ổn định; nếu kém,
  thử `gemini-2.5-pro` hoặc tinh chỉnh prompt.
- **2× CT-Chat đồng thời**: nếu OOM, gộp 1 server hoặc precompute.
- **Eval F1 chưa port** vào luồng minimal/container (Bước B5).
- **Batch cần manifest** `report_generation_test.json` + GT labels đúng layout.
- **Bảo mật:** HF token `prlab` đã lộ trong chat → **revoke + tạo token mới** sau khi xong,
  cập nhật `secrets.env`.
- **Số F1 ≠ paper** do orchestrator khác (Gemini vs Qwen RL-trained) — kỳ vọng đúng.

---

## 8. Lệnh tham chiếu nhanh

```bash
# Theo dõi tải model
tail -f /media/sowwn/SSD/radagent/download.log

# Nạp secrets trước khi docker run
set -a; source /home/sowwn/Workspace/ws/2026/rad-agent/secrets.env; set +a

# Tải thêm sample/subset (venv uv)
export PATH="/media/sowwn/SSD/radagent/.venv-dl/bin:$PATH"
hf download ibrahimhamamci/CT-RATE "<path>.nii.gz" --repo-type dataset --local-dir /mnt/HDD/...
```





######
DONE