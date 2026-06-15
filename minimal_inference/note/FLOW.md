# RadAgent — Flow hiện tại & Nâng cấp so với bản gốc

Branch: `minimalism` (working tree). Tài liệu này mô tả **luồng inference hiện tại**
và đánh dấu rõ **phần nào là nâng cấp** so với RadAgent gốc (`main`/paper).

Nền: [MINIMALISM_PLAN.md](MINIMALISM_PLAN.md) · [CROSSCHECK_PLAN.md](CROSSCHECK_PLAN.md).

Ký hiệu: ★ = phần MỚI / đã đổi so với bản gốc.

---

## 1. Luồng hiện tại (end-to-end)

```
                 ┌─────────────────────────────────────────────┐
   user query ──▶│ ★ Orchestrator = Gemini 2.5 Flash (API)      │  (gốc: Qwen3-14B vLLM)
                 │   JSON-action loop                           │
                 │ ★ remap role:"tool" → "user" cho provider ngoài│
                 └───────────────┬─────────────────────────────┘
                                 │ gọi tool (qua MCP toolbox proxy :8080)
        ┌────────────────────────┼───────────────────────────────────┐
        ▼              ▼          ▼              ▼                     ▼
  slice_vqa       ct_vqa /    disease_       anatomy /            windowing
  ★ MedGemma-4B   report_gen  classifier     effusion seg         (CPU)
  (4-bit, GPU0)   CT-Chat     CT-CLIP(GPU0)  TotalSegmentator     slice-select
  (gốc: Gemma-27B)★ 4-bit,GPU0               ★ đọc PRECOMPUTE cache
                  (gốc: fp16)                (gốc: chạy on-demand)
                                 │
                                 ▼
                          action == "final_answer"
                                 │
                    ┌────────────▼────────────────────┐
                    │ ★ TẦNG 0 — Uncertainty Gate      │   (gốc: KHÔNG có)
                    │  • lấy prob từ classifier         │
                    │  • so report ↔ prob               │
                    │  • tìm pathology "contested"      │
                    └──────┬──────────────────┬─────────┘
                  contested│rỗng        contested│≠rỗng
                    accept ▼                     ▼
                     report          ┌───────────────────────────┐
                                     │ ★ TẦNG 1 — Critic          │  (gốc: KHÔNG có)
                                     │   Claude Sonnet 4.6         │
                                     │   route sang TOOL KHÁC      │
                                     │   step đã check → directive │
                                     └──────────┬──────────────────┘
                                       inject role:"user", lặp ≤ 2 vòng
                                                │
                                                ▼  re-finalize → gate soát lại
                                          report cuối
                                                │
                                                ▼
                          ★ F1 eval (RadBERT) — eval_f1.py chạy trong container
                                          (gốc: trong env radagent/ riêng)
```

---

## 2. Pipeline vận hành (2 bước, có precompute)

```
BƯỚC 1 — Warm cache (GPU rảnh, KHÔNG bật stack)        ★ MỚI
  precompute_segmentations.sh 0 19   (--device gpu)
     └─ mỗi case: effusion (2 nhãn) + anatomy (toàn bộ organ, 1 lần -ta total)
        → /data/local_data/processed/saved_segmentations/<stem>/*.nii.gz

BƯỚC 2 — Agent rollout + eval (như gốc)
  test_batch.sh 0 19
     └─ tool seg thấy file sẵn → SKIP inference → không OOM
```

Lý do tách: lúc rollout GPU đã bị CT-CLIP/CT-CHAT chiếm; task
`pleural_pericard_effusion` (model riêng, full-res) nạp thêm → OOM. Precompute
trước, lúc GPU trống, xoá hẳn nguy cơ này.

---

## 3. Bảng nâng cấp — phần nào đã đổi

| # | Thành phần | Bản gốc (`main`/paper) | Hiện tại (`minimalism`) | Loại nâng cấp |
|---|---|---|---|---|
| 1 | Phần cứng | cluster nhiều GPU | **1× RTX 4090 24GB** | ★ Minimization |
| 2 | Orchestrator | Qwen3-14B vLLM (RL-trained) | **Gemini 2.5 Flash API** | ★ Thay model |
| 3 | slice_vqa | Gemma-3-27B vLLM | **MedGemma-4B 4-bit** local | ★ Thay model |
| 4 | ct_vqa / report_gen | CT-Chat fp16 (~16GB) | **CT-Chat 4-bit** (~6–8GB) | ★ Quantize + fix bug |
| 5 | classifier / seg | GPU riêng | **dồn GPU 0** | ★ Gộp VRAM |
| 6 | Segmentation | on-demand lúc rollout | **precompute + cache** | ★ Tách compute |
| 7 | Cross-check | ❌ không có | **Gate + Claude critic có điều kiện** | ★ Thuật toán mới |
| 8 | F1 eval | env `radagent/` | **port eval_f1.py vào container** | ★ Tiện vận hành |

---

## 4. Ba nâng cấp cốt lõi (chi tiết)

### A. Minimization (#1–#5) — chạy được trên 1 GPU
- LLM generic (orchestrator, slice_vqa) → API / model 4B nhỏ.
- Model 3D chuyên biệt (CT-Chat, CT-CLIP) bắt buộc local → **quantize 4-bit**, dồn GPU 0.
- Fix bug 4-bit: tách `is_trainable` khỏi cờ merge LoRA trong
  [builder.py](radagent/toolbox_src/CT_CHAT_main/llava/model/builder.py).
- Ngân sách VRAM ~24GB: CT-Chat 4-bit ~7 + MedGemma 4-bit ~4 + classifier ~4 +
  seg transient ~3 ≈ 18–20GB.

### B. Conditional cross-check (#7) — tăng F1
- **Tầng 0 (gate, code thuần, 0 API)** trong
  [agent_runtime.py](app/runtime/agent_runtime.py): chặn `final_answer`, so prob
  classifier ↔ report, lọc pathology "contested" (border `0.30–0.65`,
  miss-recall `≥0.70` mà report không nhắc, precision-risk `≤0.20` mà report khẳng định).
  Rỗng → accept; ≠rỗng → gọi critic.
- **Tầng 1 (critic = Claude Sonnet 4.6)** [referee.py](app/runtime/referee.py):
  bắt buộc route sang **tool/method KHÁC** cái đã check (focal → segmentation+slice_vqa;
  diffuse → ct_vqa+windowing) để chống xác nhận lặp. Lặp ≤ 2 vòng, **fail-soft** (lỗi → accept).

### C. Precompute segmentation cache (#6) — hết OOM
- [scripts/precompute_segmentations.py](scripts/precompute_segmentations.py) +
  [launch/precompute_segmentations.sh](launch/precompute_segmentations.sh).
- Dùng chung `load_ctrate_report_generation_scenarios` + gọi thẳng hàm tool →
  `out_dir` khớp tuyệt đối với runtime → agent tự hit cache (logic skip-nếu-tồn-tại có sẵn).
- `device` đã tham số hoá (default `cpu` cho runtime fallback; precompute chạy `gpu`).

---

## 5. Caveat (đọc số phải nhớ)

- Orchestrator = **Gemini**, không phải **Qwen RL-trained** của paper → F1 là của hệ
  **"RadAgent-Gemini"**, **KHÔNG khớp** số paper. Đây là hệ khác, không phải reproduce.
- Trạng thái verify: Phase A/B/C **DONE (code)** nhưng phần lớn **chưa verify trên node
  deploy** (4-bit CT-Chat thật, MedGemma, gọi Claude thật). Tier-1 gate/referee unit-test
  đã pass ở máy dev.
- Rủi ro nổi cộm: bump `transformers 4.44→4.52` có thể vỡ CT-Chat (LLaVA tùy biến) →
  phải rebuild image + Tier-1 lại ct_vqa/report_generation.
- Code chạy trong container đến từ image `tool_box` (`COPY . /workspace`) → sửa host
  phải rebuild **hoặc** bind-mount `-v <repo>:/workspace` mới có hiệu lực.
