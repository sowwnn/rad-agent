# Conditional Cross-Check + MedGemma + Fix 4-bit — Plan

Branch: `minimalism`. Mục tiêu: tăng micro/macro F1 bằng **phản biện có điều kiện** —
chỉ cross-check pathology lập lờ, và critic luôn dùng **tool khác** với step đã check.
Triết lý: **vừa phải, không over-safe**.

Bối cảnh giữ nguyên: orchestrator vẫn là **Gemini** (`gemini-2.5-flash`), không đụng Qwen.
Nền: [MINIMALISM_PLAN.md](MINIMALISM_PLAN.md).

Quyết định đã chốt:
- **MedGemma-4B** = backend mới của `slice_vqa_tool` (thay Gemini), **không** đổi tool surface.
- **Claude Sonnet 4.6** = critic/referee: cross-check finding lập lờ, route sang **tool/method
  KHÁC** cái đã dùng cho finding đó (chống check lặp).

3 phase, làm tuần tự (B,C phụ thuộc A giải phóng VRAM).

---

## Phase A — Fix CT-Chat 4-bit (tiền đề, giải phóng ~9GB)

*Commandment V: crash là bug implement, không phải ý tưởng sai.*
4-bit hạ CT-Chat 16GB → ~6–8GB. Hiện `CT_CHAT_LOAD_4BIT=0` vì 4-bit crash.

**Nghi phạm số 1** — [builder.py:191](radagent/toolbox_src/CT_CHAT_main/llava/model/builder.py#L191):
```python
is_trainable=(not merge_lora_weights)   # 4-bit ⇒ merge=False ⇒ is_trainable=True (SAI cho inference)
```
Khi quantize, code (đúng) tắt merge LoRA, nhưng vô tình bật `is_trainable=True` → nạp adapter
chế độ *train* trên base kbit mà không `prepare_model_for_kbit_training` → lỗi dtype/grad lúc
`generate()`. Mấu chốt: **tách `is_trainable` khỏi cờ merge**.

### Việc làm
1. **Tier-1 reproduce**: `CT_CHAT_LOAD_4BIT=1 python ct_chat_full_model.py` 1 case → **bắt traceback thật**.
2. Sửa 1 biến/lần (Commandment VI), theo thứ tự khả năng:
   - [builder.py](radagent/toolbox_src/CT_CHAT_main/llava/model/builder.py): truyền
     `is_trainable=False` cho `PeftModel.from_pretrained` khi inference (tách khỏi merge flag).
   - Còn lỗi dtype → `prepare_model_for_kbit_training(model)` trước wrap PEFT; xác nhận
     `bnb_4bit_compute_dtype=torch.float16` khớp image features fp16.
   - Guard resize embedding/lm_head: verify `model.device`/`model.dtype` không phải `meta`
     khi base đã quantize (embeddings không bị quantize → thường ok, chỉ cần xác minh).
3. **Verify** (`nvidia-smi`): 1 instance CT-Chat 4-bit ~6–8GB.
4. Bật mặc định `CT_CHAT_LOAD_4BIT=1` trong [start_tool_node_simple.sh](launch/start_tool_node_simple.sh) (hiện `=0`).

**Verify Phase A**: ct_vqa + report_generation 4-bit trả output hợp lý trên 1 case; VRAM còn ≥ ~9GB trống.

---

## Phase B — MedGemma-4B (4-bit) làm backend slice_vqa

VRAM sau A: CT-Chat 4-bit ~7 + **MedGemma 4-bit ~4** + classifier ~4 + seg transient ~3 ≈ 18–20GB. Vừa 24GB.

### Việc làm
1. [slice_vqa_tool.py](radagent/tools/slice_vqa_tool.py): thêm backend `medgemma` cạnh `gemini`/`vllm`.
   - `MedGemmaSliceVQATool`: load `google/medgemma-4b-it` 4-bit (BitsAndBytesConfig nf4, compute fp16),
     processor 2D ảnh slice + prompt. Cùng interface `run(question, image_paths)` như Gemini backend.
   - Chọn qua `SLICE_VQA_BACKEND` (mặc định đổi sang `medgemma`).
2. [start_tool_node_simple.sh](launch/start_tool_node_simple.sh):
   - `SLICE_VQA_BACKEND=medgemma`, `SLICE_VQA_TOOL_DEVICE="0"` (đang `cpu`).
   - Passthrough `HF_TOKEN` (MedGemma gated trên HF).
3. [environment_reqs/ctchat-tools-runtime.yml](environment_reqs/ctchat-tools-runtime.yml): xác nhận
   `transformers` đủ mới cho MedGemma + `bitsandbytes` (đã có cho CT-Chat 4-bit).
4. Tải weights MedGemma-4B vào `/data/...` (thêm vào script download nếu muốn).

**Verify Phase B**: `slice_vqa_tool` trả lời 1 câu VQA y tế trên slice; tool surface (`ART_TOOL_NAMES`) **không đổi**.

---

## Phase C — Conditional cross-check (gate + critic)

### Tầng 0 — Uncertainty Gate (code thuần, 0 API)
Trong [agent_runtime.py](app/runtime/agent_runtime.py), chặn nhánh `action == "final_answer"`:
- **Probs**: quét `messages` tìm tool result `Pathology: … Probability: …`. Chưa có → gate gọi
  `disease_classifier_tool` qua `mcp_client` **đúng 1 lần/case** (oracle khớp-metric, rẻ).
- **Report**: lấy `answer` của decision.
- **contested** (bản vừa phải, band hẹp):

| Trigger | Điều kiện |
| --- | --- |
| Border | `0.30 ≤ prob ≤ 0.65` |
| Miss-recall | `prob ≥ 0.70` **và** report không nhắc (match tên + vài synonym) |
| Precision-risk | `prob ≤ 0.20` **và** report khẳng định |

- contested rỗng → **accept** final_answer (return). contested ≠ rỗng → gọi critic.
- Constants chỉnh được: `BORDER=[0.30,0.65]`, `CONF_POS=0.70`, `CONF_NEG=0.20`,
  `MAX_ROUNDS=2`, `MAX_DIRECTIVES=4` (tránh vỡ `ART_MAX_STEPS=60`).

### Tầng 1 — Critic = Claude Sonnet 4.6
- SDK `anthropic==0.71.0` (có sẵn env), `AsyncAnthropic(api_key=os.environ["CLAUDE_API_KEY"])`,
  model `claude-sonnet-4-6`. Module mới `app/runtime/referee.py`.
- **Input**: chỉ class contested + `prob` + cờ report_mentions + đoạn report liên quan + **tập
  tool đã dùng cho finding đó** (trích từ trace).
- **Quy tắc cốt lõi (theo yêu cầu)**: directive phải route sang **tool/method KHÁC** cái đã check:

| Loại | Pathology | Route ưu tiên (nếu chưa dùng) |
| --- | --- | --- |
| Focal | Pleural/Pericardial effusion, Consolidation, Lung nodule, Cardiomegaly, Medical material, Lymphadenopathy | `*_segmentation_tool` → `get_several_slices_from_segmentation` → `slice_vqa_tool` (MedGemma) |
| Diffuse | Mosaic, Lung opacity, Peribronchial/Interlobular thickening, Bronchiectasis, Emphysema, Pulmonary fibrotic sequela, Atelectasis | `ct_vqa_tool` + `extract_slices_from_ct` + `windowing_tool` |

  → Nếu finding đã check bằng `ct_vqa` thì critic chỉ định `slice_vqa(MedGemma)`/segmentation, và ngược lại.
- Output: JSON ≤ `MAX_DIRECTIVES` → gộp 1 message `role:"user"` inject vào loop → orchestrator
  làm tiếp → final_answer mới → gate soát lại. Lặp ≤ `MAX_ROUNDS`. **Fail-soft**: critic lỗi/timeout → accept.

### Bẫy tích hợp (đã xác minh)
`collect_agent_rollout` chốt ngay khi thấy assistant message parse ra `final_answer`. Hiện assistant
message được `yield` **trước** khi parse decision. ⇒ Với nhánh `final_answer`: **hoãn yield** tới sau gate.
- Accept → yield assistant như cũ → return (collector chốt).
- Reject → **không** yield message `final_answer`; chỉ append + yield directive `role:"user"` rồi `continue`.

### File đụng tới (Phase C)
- `app/runtime/agent_runtime.py`: restructure nhánh final_answer + gate helpers
  (`parse_classifier_probs`, `report_mentions`, `compute_contested`, `tools_used_for`, round counter).
- `app/runtime/referee.py` (mới, ~60 dòng).
- `launch/*.sh`: passthrough `CLAUDE_API_KEY` (giống `GEMINI_API_KEY`).

---

## Đánh giá 3 tầng (Commandment VII)
- **Tier-1 (giây)**: 4-bit nạp OK; MedGemma trả lời 1 slice; gate parse prob + reject→continue→re-finalize
  chạy đúng; round cap chặn loop; critic route sang tool khác step đã check.
- **Tier-2 (phút)**: ~10–20 case khó (Pleural effusion, Consolidation, Mosaic, Bronchiectasis…). Đo:
  %case bật critic, #directive/case, token/case, F1 vs baseline.
- **Tier-3**: subset 300 case → bảng micro/macro F1 (Gemini + MedGemma + Critic) vs baseline.
  Một biến/lần (Commandment VI): A→ thêm B → thêm C, đo từng nấc.

**Bound (Commandment VIII)**: trần = report ≡ classifier threshold@0.5 (oracle khớp-metric). Critic chỉ
thu hẹp khoảng cách report→classifier ở class contested. Gain≈0 ⇒ gate hẹp/route sai, không phải method sai.

## Rủi ro / mở
- Synonym matching thiếu → trigger thừa. Bảng nhỏ, mở rộng theo Tier-2.
- MedGemma gated (cần HF_TOKEN) + transformers đủ mới.
- 2 model 4-bit đồng GPU: nếu OOM → giảm `CT_CHAT_ENC_CACHE_SIZE`/precompute seg.
- Critic chi phí: chỉ class contested, case dễ = 0 call; theo dõi token/case ở Tier-2.
- Fail-soft mọi nơi: lỗi 4-bit→fallback fp16 1 instance; lỗi critic→accept; không treo batch.

## Tiến độ (2026-06-13)

Máy dev chỉ sửa code (không micromamba/weights/API key) → Tier-1 phải chạy ở node deploy.
Lưu ý: runtime dùng `minimal_inference/radagent/`; bản `radagent/` gốc là dead-code (đã revert sạch).

- **Phase A — DONE (code)**: [builder.py](radagent/toolbox_src/CT_CHAT_main/llava/model/builder.py)
  `is_trainable=False` (tách khỏi merge) + bỏ `load_in_4bit` trùng; `CT_CHAT_LOAD_4BIT=1`
  mặc định; comment sửa lại. bitsandbytes 0.48.1 đã có ở Dockerfile.
  *Chưa verify*: ct_vqa+report 4-bit trên node + VRAM (cần deploy).
- **Phase B — DONE (code)**: `MedGemmaSliceVQATool` (AutoModelForImageTextToText + chat
  template, nf4/fp16) trong [slice_vqa_tool.py](radagent/tools/slice_vqa_tool.py); backend
  `medgemma`; [start_tool_node_simple.sh](launch/start_tool_node_simple.sh) đã **dọn nhân đôi**
  + `SLICE_VQA_BACKEND=medgemma`, device `0`, passthrough `HF_TOKEN`; bump
  `transformers 4.44→4.52.4` + `tokenizers 0.19.1→0.21.1` ([yml](environment_reqs/ctchat-tools-runtime.yml));
  pre-cache MedGemma trong `scripts/download_minimal_models.sh`.
  ⚠️ *Rủi ro chưa verify*: transformers 4.52 có thể vỡ CT-Chat (LLaVA tùy biến) — phải
  rebuild image + Tier-1 lại ct_vqa/report_generation sau bump. Cần `HF_TOKEN` (MedGemma gated).
- **Phase C — DONE (code)**: gate (Tầng 0) trong [agent_runtime.py](app/runtime/agent_runtime.py):
  `parse_classifier_probs`/`report_mentions`/`compute_contested`/`tools_used_in_trace`, hoãn-yield
  nhánh `final_answer` (né bẫy collector), gate gọi `disease_classifier_tool` 1 lần/case nếu thiếu
  prob, round cap `MAX_CRITIC_ROUNDS=2`. Critic (Tầng 1) [referee.py](app/runtime/referee.py) =
  Claude Sonnet 4.6, route sang tool khác (bảng focal/diffuse), fail-soft mọi lỗi → accept.
  `CLAUDE_API_KEY` passthrough ở [run_minimal_batch_inference.sh](launch/run_minimal_batch_inference.sh)
  + [test_batch.sh](launch/test_batch.sh); `anthropic==0.71.0` thêm vào ctchat-tools-runtime
  ([Dockerfile](infra/Dockerfile)). **Đã Tier-1 verify tại máy dev** (unit-test gate triggers +
  referee parser + fail-soft, chạy trên module thật). *Chưa verify*: gọi Claude thật + vòng async
  đầy đủ (cần deploy + `CLAUDE_API_KEY`).
- **Bonus**: sửa bug cú pháp `test_batch.sh` (thiếu `fi` ở block SKIP_EVAL → script không chạy được).
