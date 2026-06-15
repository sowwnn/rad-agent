# PLAN_MINIMALISM_VERIFISRT

**Verify-First, Static-Routing, Batch-Cluster pipeline cho 3D Chest CT Report Generation**

Phiên bản tối giản của RadAgent: bỏ draft-first, bỏ RL, bỏ triage, routing tĩnh, gom call theo cụm slice-set. Mục tiêu: **5 paid API call/ca cố định** (deterministic), giữ faithfulness, đẩy toàn bộ phần 3D về self-host.

> **Phiên bản: B thuần.** Luôn chạy đủ cả 6 cụm mỗi ca, KHÔNG dùng triage để cắt cụm. Đổi lại: call count cố định, dự đoán được, không phải calibrate ngưỡng, không rủi ro bỏ sót do prune sai. Classifier vẫn pre-compute nhưng chỉ dùng làm **trọng tài cho rule-critic** (Mục 7), không dùng để lọc đầu vào.

---

## 1. Triết lý thiết kế

| Paper (RadAgent) | Plan này |
|---|---|
| Draft-first (CT-Chat sinh report → verify) | **Verify-first** (duyệt cứng 18 bệnh trước, report sau) |
| Agent RL-trained (Qwen3-14B + GRPO) tự route tool | **Static routing** — bảng tĩnh 18 bệnh → tool, không LLM-planning runtime |
| Reward phạt tool thừa | Không cần reward (route bằng bảng → không học) |
| Verify tuần tự từng finding | **Batch theo cụm** slice-set + window |
| CT-Chat viết report cuối | **Gemini viết report** từ bảng 18-finding đã verified |

**Nguyên tắc cốt lõi:**
1. *Coverage được đảm bảo bằng cấu trúc, không bằng may rủi của draft.* Duyệt cứng cả 18 bệnh nên không thể bỏ sót.
2. *Model yếu chỉ làm việc dễ.* CT-Chat không viết prose — chỉ trả lời câu hỏi targeted. Claude chỉ nhìn 2D slice. Gemini lo phần ngôn ngữ + điều phối.
3. *Tên bệnh phải khớp labeler.* Report dùng đúng nhãn chuẩn CT-RATE (Mục 3b) — vì F1 chấm bằng cách chạy RadBERT/CT-RATE labeler lên report.
4. *Mọi kết luận phải trace-back.* Mỗi finding lần ngược được về tool call → ảnh → lát cụ thể (Mục 6) — đây là nguồn của faithfulness, lợi thế lõi kế thừa từ RadAgent.

---

## 2. Kiến trúc tổng thể

```
            ┌─────────────────────────────────────────────────┐
            │  PRE-COMPUTE (offline, per-scan, 0 paid call)   │
            │  • TotalSegmentator masks (anatomy + effusion)  │
            │  • CT-CLIP disease_classifier → 18 probs        │
            │    (chỉ dùng làm trọng tài critic, KHÔNG triage) │
            └────────────────────┬────────────────────────────┘
                                 │
                  ┌──────────────┴──────────────┐
                  │  Luôn chạy đủ cả 6 cụm       │
                  │  (không prune, B thuần)      │
                  └──────────────┬──────────────┘
                                 │
       ┌─────────────────────────┴─────────────────────────┐
       │                                                   │
┌──────▼───────┐                                   ┌───────▼────────┐
│ 2D BRANCH    │                                   │ 3D BRANCH      │
│ Claude       │                                   │ CT-Chat        │
│ slice_vqa    │                                   │ ct_vqa         │
│ 3 batched    │                                   │ 3 calls        │
│ calls (paid) │                                   │ (self-host)    │
│ C1 + C2 + C3 │                                   │ C4 + C5 + C6   │
└──────┬───────┘                                   └───────┬────────┘
       │                                                   │
       └────────────────────┬──────────────────────────────┘
                            │
                  ┌─────────▼──────────┐
                  │ 18-FINDING TABLE   │   structured, mỗi bệnh:
                  │ {status, evidence, │   dương/âm + nguồn + confidence
                  │  source, conf}     │
                  └─────────┬──────────┘
                            │
                  ┌─────────▼──────────┐
                  │ CRITIC             │   rule-critic (0 call)
                  │ rule → flag        │   + 1 global review call
                  │ + 1 LLM review     │   (chỉ nếu có flag thì re-verify)
                  └─────────┬──────────┘
                            │
                  ┌─────────▼──────────┐
                  │ REPORT             │   Gemini viết (1 call)
                  │ table + extra      │   18-core + finding ngoài-18
                  └────────────────────┘
```

---

## 3. Bảng routing tĩnh 18 bệnh (CORE — phải validate bằng data)

> ⚠️ Bảng này là **giả thuyết cần đo**, không phải chân lý. Mọi sự thông minh của hệ dồn vào chất lượng bảng này. Validate trên tập dev trước khi tin.

### Nhánh 2D — Claude `slice_vqa` (11 bệnh, gom 3 cụm)

| # | Bệnh | Window | Slice-set | Cụm |
|---|------|--------|-----------|-----|
| 1 | Consolidation | lung | nhu mô (5 lát đều) | **C1** |
| 2 | Lung opacity | lung | nhu mô | **C1** |
| 3 | Atelectasis | lung | nhu mô | **C1** |
| 4 | Emphysema | lung | nhu mô | **C1** |
| 5 | Mosaic attenuation pattern | lung | nhu mô | **C1** |
| 6 | Interlobular septal thickening | lung (HR) | nhu mô | **C1** |
| 7 | Pleural effusion | mediastinal | lát phụ thuộc (đáy phổi) | **C2** |
| 8 | Pericardial effusion | mediastinal | mức tim | **C2** |
| 9 | Arterial wall calcification | mediastinal | mức ĐM chủ | **C3** |
| 10 | Coronary artery wall calcification | mediastinal | mức tim | **C3** |
| 11 | Medical material | bone/mediastinal | toàn bộ (max-intensity hint) | **C3** |

### Nhánh 3D — CT-Chat `ct_vqa` (7 bệnh, gom 3 cụm)

| # | Bệnh | Lý do cần 3D | Cụm |
|---|------|--------------|-----|
| 12 | Lung nodule | nodule-vs-vessel (tròn vs ống) | **C4** |
| 13 | Lymphadenopathy | node-vs-vessel, định vị trạm | **C4** |
| 14 | Cardiomegaly | đánh giá kích thước/thể tích (paper route 3D) | **C5** |
| 15 | Hiatal hernia | liên tục dạ dày qua cơ hoành (craniocaudal) | **C5** |
| 16 | Bronchiectasis | lần theo đường thở | **C6** |
| 17 | Peribronchial thickening | lần theo thành phế quản | **C6** |
| 18 | Pulmonary fibrotic sequela | phân bố tổn thương | **C6** |

> **Tùy chọn fallback cho C4:** nodule + lymphadenopathy có thể thử **multi-slice trên Claude** (3–5 lát kề) thay CT-Chat, nếu muốn giảm phụ thuộc CT-Chat. Đây là biến thể A/B đáng test.

---

## 3b. Tên bệnh CHUẨN theo labeler (RadBERT/CT-RATE) — BẮT BUỘC

> ⚠️ **F1 được tính bằng cách chạy CT-RATE text classifier (BERT-based, ref. Smit et al.) lên report bạn sinh ra.** Nếu report viết tên bệnh KHÔNG khớp từ vựng labeler nhận diện → dù verify đúng vẫn **mất điểm**. Đây là single point of failure thứ hai (cùng với report prompt).

**18 nhãn chuẩn CT-RATE** — dùng đúng chuỗi này làm `disease_key` nội bộ VÀ thuật ngữ trong report:

| disease_key (snake_case nội bộ) | Nhãn chuẩn CT-RATE (dùng trong report) |
|---|---|
| `medical_material` | Medical material |
| `arterial_wall_calcification` | Arterial wall calcification |
| `cardiomegaly` | Cardiomegaly |
| `pericardial_effusion` | Pericardial effusion |
| `coronary_artery_wall_calcification` | Coronary artery wall calcification |
| `hiatal_hernia` | Hiatal hernia |
| `lymphadenopathy` | Lymphadenopathy |
| `emphysema` | Emphysema |
| `atelectasis` | Atelectasis |
| `lung_nodule` | Lung nodule |
| `lung_opacity` | Lung opacity |
| `pulmonary_fibrotic_sequela` | Pulmonary fibrotic sequela |
| `pleural_effusion` | Pleural effusion |
| `mosaic_attenuation_pattern` | Mosaic attenuation pattern |
| `peribronchial_thickening` | Peribronchial thickening |
| `consolidation` | Consolidation |
| `bronchiectasis` | Bronchiectasis |
| `interlobular_septal_thickening` | Interlobular septal thickening |

**Quy tắc bắt buộc:**
1. **Verify ngày-1:** trích đúng 18 chuỗi mà labeler của bạn phát ra (chạy labeler trên vài report mẫu, in ra label set). Bảng trên là chuẩn CT-RATE, **nhưng phải đối chiếu với labeler thực tế của bạn** — phiên bản/biến thể có thể khác đôi chút (số ít / số nhiều, dấu).
2. **Synonym map → canonical.** Slice_vqa/ct_vqa hay trả lời bằng từ tự do ("fluid around the lung", "enlarged heart"). Phải có bảng ánh xạ về `disease_key` để không phụ thuộc cách diễn đạt của VLM. Ví dụ: `pleural fluid / effusion in pleural space` → `pleural_effusion`.
3. **Report prompt phải ép terminology.** Gemini khi viết report cuối phải dùng đúng **nhãn chuẩn CT-RATE** cho mỗi bệnh dương tính (có thể kèm mô tả vị trí), KHÔNG dùng từ đồng nghĩa tự do mà labeler có thể không bắt. Đây là cách bảo toàn điểm F1.

---

## 4. Cơ chế BATCH (cốt lõi của hướng B)

Thay vì 11 call lẻ cho nhánh 2D, gom thành **3 call đa-nhãn** vì các bệnh cùng cụm chia sẻ *cùng bộ lát + cùng window*:

### Call C1 — Nhu mô phổi (lung window)
- **Input:** 5 lát axial đều qua phổi (lung window PNG)
- **Prompt:** "Trên các lát CT phổi này, đánh giá từng mục, trả về JSON: consolidation, lung_opacity, atelectasis, emphysema, mosaic_attenuation, septal_thickening. Mỗi mục: present (true/false), evidence (mô tả ngắn), confidence (0-1). Chỉ kết luận dựa trên hình; không suy diễn."
- **Output:** 1 JSON, 6 bệnh

### Call C2 — Màng phổi / màng tim (mediastinal window)
- **Input:** lát phụ thuộc (đáy phổi, vùng thấp) + lát mức tim
- **Bệnh:** pleural_effusion, pericardial_effusion
- **Output:** 1 JSON, 2 bệnh

### Call C3 — Vôi hóa / vật liệu (mediastinal/bone window)
- **Input:** lát mức ĐM chủ + mức tim + (max-intensity projection hint nếu có)
- **Bệnh:** arterial_calcification, coronary_calcification, medical_material
- **Output:** 1 JSON, 3 bệnh

→ **3 Claude call phủ 11 bệnh 2D.**

### CT-Chat batch (self-host, không tính tiền)
- **C4:** "Có nốt phổi không? có hạch to không? mô tả vị trí." → nodule + lymphadenopathy
- **C5:** "Tim có to không? có thoát vị khe hoành không?" → cardiomegaly + hiatal hernia
- **C6:** "Có giãn phế quản / dày quanh phế quản / di chứng xơ phổi không?" → 3 bệnh

→ **~3 CT-Chat call phủ 7 bệnh 3D.**

> **Lưu ý batch:** đừng gộp quá nhiều bệnh KHÁC window vào một call — gộp sai window làm giảm độ nhạy. Ranh giới cụm = ranh giới window/slice-set, không phải gộp cho ít call.

---

## 5. Vai trò classifier trong B thuần (KHÔNG triage)

> **Quyết định: bỏ triage.** B thuần luôn verify đủ cả 18 bệnh (chạy đủ 6 cụm) mỗi ca, không prune theo prob.

**Lý do bỏ triage:**
- **Call count cố định, dự đoán được** — luôn đúng 5 paid call/ca, không dao động.
- **Không phải calibrate ngưỡng** — không có τ_low/τ_high để tinh chỉnh.
- **Không rủi ro bỏ sót do prune sai** (xóa hẳn rủi ro R3) — false negative trong y khoa đắt giá, B thuần né hoàn toàn.
- Đơn giản hơn ở giai đoạn đầu: ít biến số, dễ debug, dễ đo baseline sạch.

**Classifier (CT-CLIP) vẫn pre-compute và vẫn quan trọng** — nhưng đổi vai trò:
- ❌ KHÔNG dùng để lọc/cắt cụm đầu vào (đó là triage, đã bỏ).
- ✅ Dùng làm **trọng tài cho rule-critic** (Mục 7): đối chiếu prob vs kết quả VQA để bắt mâu thuẫn, hoàn toàn miễn phí (0 call).

> Nếu sau này cần tối ưu chi phí, có thể bật lại triage như một lớp tùy chọn (phiên bản "B+C"). Nhưng phải có baseline B thuần sạch trước để biết triage có làm tụt chất lượng không.

---

## 6. 18-Finding Table (cấu trúc dữ liệu trung tâm)

Mỗi bệnh một bản ghi, **bắt buộc trace-back đầy đủ** — mỗi kết luận phải lần ngược được về artifact cụ thể đã tạo ra nó:

```json
{
  "disease_key": "pleural_effusion",
  "canonical_label": "Pleural effusion",          // nhãn chuẩn CT-RATE (Mục 3b)
  "status": "positive | negative | uncertain",
  "source": "slice_vqa | ct_vqa | classifier_only",
  "evidence": "crescentic dependent fluid, left base",
  "confidence": 0.82,
  "classifier_prob": 0.88,
  "conflict_flag": false,

  // ── TRACE-BACK (bắt buộc) ─────────────────────────────
  "trace": {
    "tool_call_id": "C2_claude_0042",              // ID lời gọi cụ thể
    "tool": "slice_vqa",
    "model": "claude-...",                          // model + version đã trả lời
    "cluster": "C2",
    "window": "mediastinal",
    "slice_indices": [212, 218, 224],              // CHÍNH XÁC lát nào đã xem
    "image_refs": ["scan123/ax_212.png", "..."],   // đường dẫn ảnh đã đưa vào
    "segmentation_ref": "scan123/effusion_mask.nii",// mask nếu có (TotalSeg)
    "raw_output": "<câu trả lời gốc của VLM, nguyên văn>",
    "prompt_hash": "sha256:...",                    // prompt đã dùng (tái lập)
    "timestamp": "..."
  }
}
```

Đây là **single source of truth** cho report. Gemini chỉ được viết từ bảng này (+ extra findings), không bịa ngoài evidence.

### Tại sao trace-back là bắt buộc (không phải nice-to-have)

Đây chính là **selling-point trung tâm của RadAgent** mà bạn đang kế thừa. Paper mô tả một *persistent scratchpad* liên kết mỗi finding trong report cuối tới *tool outcome cụ thể* đã hậu thuẫn nó — đó là cái tạo ra **faithfulness** (37% vs 0% của CT-Chat). Mất trace-back là mất đúng lợi thế đó.

**Yêu cầu cứng:**
1. **Mọi `status` (kể cả negative) phải có `trace`.** Âm tính cũng phải biết "đã xem lát nào, tool nào nói không" — không được im lặng vô căn cứ.
2. **`raw_output` lưu nguyên văn** câu trả lời VLM, không chỉ kết luận đã chắt lọc. Để audit được: kết luận `positive` có thực sự khớp lời VLM nói không, hay bị over-claim.
3. **`slice_indices` + `image_refs` phải trỏ tới artifact thật**, mở ra xem lại được. Đây là điều kiện để bác sĩ/người review *kiểm chứng bằng mắt*.
4. **`prompt_hash` + `model` version** → tái lập (reproducibility). Đổi model/prompt mà không đổi hash là cờ đỏ.
5. **Report cuối nên giữ con trỏ ngược.** Mỗi câu khẳng định bệnh trong report nên map được về `disease_key` → `trace` (vd qua bảng phụ lục hoặc structured output kèm report), để toàn chuỗi *report → finding → tool call → ảnh* không đứt.

---

## 7. Critic (đặt-ở-giữa, tối thiểu API)

### 7a. Rule-critic (0 call — chạy trước)
Logic thuần, bắt lỗi rẻ tiền:
- `status == positive` nhưng `evidence` rỗng → **flag**
- `classifier_prob < 0.05` nhưng `slice_vqa/ct_vqa == positive` → **conflict_flag** (mâu thuẫn classifier vs VQA)
- `classifier_prob > 0.7` nhưng VQA == negative → **conflict_flag**
- tool báo fail nhưng vẫn có status → **flag**

→ Classifier pre-computed đóng vai **critic miễn phí**, làm trọng tài đối chiếu chéo.

### 7b. Conflict resolution (quy tắc cứng, tránh tùy hứng)
Khi mâu thuẫn classifier-vs-VQA:
1. Bệnh **2D-friendly** (effusion, consolidation, opacity...) → **tin VQA hơn** (classifier hay sai mấy bệnh này).
2. Bệnh **cần 3D** (nodule, cardiomegaly...) → **tin ct_vqa/classifier hơn** single-slice.
3. Nếu vẫn không quyết được → để `uncertain`, đẩy lên 7c.

### 7c. Global review (1 call — chỉ khi có flag)
- **Không critique từng bệnh.** Gom *toàn bộ* bảng 18-finding vào **một** prompt:
  > "Đây là 18 kết luận + bằng chứng. Chỉ ra mục nào không được bằng chứng hậu thuẫn, mục nào mâu thuẫn. Trả về danh sách mục cần re-verify."
- Nếu review yêu cầu re-verify → +1 call cho riêng mục đó (hiếm, chỉ ca có cờ).
- **Ca sạch (không flag) → bỏ qua hẳn 7c → tiết kiệm 1 call.**

---

## 8. Report (Gemini, 1 call)

- **Input:** 18-finding table (lõi đảm bảo coverage) + finding ngoài-18 từ CT-Chat draft (tùy chọn, xem §9)
- **Ràng buộc cứng trong prompt:**
  - Mỗi bệnh trong 18 phải có đúng một kết luận, dựa trên evidence được cung cấp.
  - **Dùng đúng `canonical_label` (nhãn chuẩn CT-RATE, Mục 3b)** cho mỗi bệnh dương tính — KHÔNG dùng từ đồng nghĩa tự do mà labeler có thể không bắt. Có thể kèm mô tả vị trí/mức độ, nhưng chuỗi bệnh chuẩn phải xuất hiện.
  - Không khẳng định gì ngoài evidence.
  - Theo quy ước X-quang: bệnh âm → hoặc nêu "không có" hoặc im (theo style report bạn chọn).
- **Output:** report cuối (Findings + Impression) + **bảng phụ map mỗi câu khẳng định → `disease_key` → `trace.tool_call_id`** (giữ chuỗi trace-back không đứt từ report về ảnh).

> ⚠️ Hai single point of failure ở khâu này: **(1) coverage** (đủ 18) và **(2) terminology khớp labeler** (Mục 3b). Sai cái nào cũng mất điểm F1 dù bên trong verify đúng. Test riêng cả hai.

---

## 9. Vai trò CT-Chat draft (đã xoay từ bản trước)

**KHÔNG để CT-Chat viết report cuối.** Thay vào đó:
- CT-Chat draft chạy **song song** (1 self-host call), chỉ để **nhặt finding NGOÀI 18 bệnh** (tổn thương xương, bất thường ngoài lồng ngực, biến thể giải phẫu) — thứ checklist mù.
- Gemini lọc draft này, chỉ giữ finding lạ không trùng 18 bệnh, thêm vào report.
- Phần lõi 18-bệnh vẫn 100% từ verify, không để draft ghi đè.

→ Được coverage 18 *đảm bảo* + mở rộng ngoài-18 *cơ hội*, không rước lại điểm yếu prose của CT-Chat.

---

## 10. Ngân sách API (B thuần — cố định)

| Khâu | Paid call | Self-host |
|------|-----------|-----------|
| Classifier (pre-compute, làm critic) | 0 | (offline) |
| slice_vqa (Claude) — C1+C2+C3 | **3** | — |
| ct_vqa (CT-Chat) — C4+C5+C6 | 0 | 3 |
| CT-Chat draft (ngoài-18) | 0 | 1 |
| Rule-critic | 0 | — |
| Global review (critic) | **0–1** (chỉ khi flag) | — |
| Report (Gemini) | **1** | — |
| **TỔNG** | **5** (4 nếu ca sạch) | **4** |

**Cố định 5 paid call/ca** (3 Claude + 1 critic + 1 report). Không dao động vì luôn chạy đủ 6 cụm — đây là điểm khác B thuần với bản B+C (có triage thì 3–4 nhưng dao động + rủi ro prune).

Re-verify khi có conflict: **+1–2** cho ca có cờ (thiểu số). Ca sạch không có global-review → còn 4.

**Giảm tiếp (không đụng kiến trúc):**
- **Batch API −50%** nếu xử lý hàng loạt offline.
- **Prompt caching** cho system prompt + bảng routing (cache 90% phần input lặp).

> Nếu sau này muốn xuống 3–4 call dao động → bật triage (phiên bản B+C). Nhưng đo baseline B thuần trước.

---

## 11. Hosting / hạ tầng

| Thành phần | Host? | Ghi chú |
|---|---|---|
| TotalSegmentator | self-host, **pre-compute** | deterministic, chạy 1 lần/scan |
| disease_classifier (CT-CLIP) | self-host, **pre-compute** | 18 probs, cache; làm **trọng tài critic** (không triage trong B thuần) |
| CT-Chat | **self-host (live)** | model 3D duy nhất buộc chạy realtime |
| Claude slice_vqa | API | 3 call/ca |
| Gemini orchestrator + report | API | 1–2 call/ca |
| windowing, slice extraction, biggest_slice | thuật toán | không cần host, không call |

→ Đúng như bạn chốt: **chỉ host CT-Chat live + pre-compute TotalSegmentator & classifier.** Classifier trong B thuần chỉ đóng vai **critic miễn phí** (đối chiếu chéo), không lọc đầu vào.

---

## 12. Luồng chạy tuần tự (pseudo)

```python
def run(scan):
    # PRE-COMPUTE (offline)
    masks  = precomputed_totalsegmentator(scan)
    probs  = precomputed_ctclip(scan)            # 18 probs (dùng cho critic, KHÔNG triage)

    table = init_18_table(probs)

    # 2D branch — batched, LUÔN chạy đủ 3 cụm (B thuần, không prune)
    table.update(claude_slice_vqa(C1_slices_lung))    # 6 bệnh nhu mô
    table.update(claude_slice_vqa(C2_slices_pleura))  # effusion x2
    table.update(claude_slice_vqa(C3_slices_calc))    # vôi hóa + vật liệu

    # 3D branch — self-host, LUÔN chạy đủ 3 cụm, song song với 2D
    table.update(ctchat_vqa(C4_q))   # nodule / lymphadenopathy
    table.update(ctchat_vqa(C5_q))   # cardiomegaly / hiatal hernia
    table.update(ctchat_vqa(C6_q))   # airway / fibrosis

    extra = ctchat_draft(scan)                   # finding ngoài-18 (self-host)

    # CRITIC
    table = rule_critic(table, probs)            # 0 call (classifier làm trọng tài)
    table = resolve_conflicts(table)             # quy tắc cứng §7b
    if has_flags(table):
        plan  = global_review(table)             # 1 call (chỉ khi có flag)
        table = reverify(table, plan)            # +1-2 call nếu cần

    # REPORT
    return gemini_report(table, extra)           # 1 call
```

**Song song hóa:** nhánh 2D (C1-3) và nhánh 3D (C4-6) + draft độc lập nhau → chạy concurrent. Chỉ tuần tự *trong* chuỗi phụ thuộc (vd nghi effusion → segment → slice → vqa). Critic & report là điểm hợp lưu (join).

---

## 13. Rủi ro & cách đo (ĐỌC KỸ)

| # | Rủi ro | Mức | Cách kiểm |
|---|--------|-----|-----------|
| R1 | **Bảng routing tĩnh gán sai** (bệnh 3D vào nhánh 2D) → runtime không cứu được | CAO | Validate từng bệnh trên dev set: so F1 nhánh-2D vs nhánh-3D cho từng bệnh, xác nhận split đúng |
| R2 | **Trần năng lực tool** — pericardial effusion, septal thickening, peribronchial gần F1=0 ở mọi tool | CAO | Không kiến trúc nào cứu. Chấp nhận, hoặc tìm model/tool mạnh hơn riêng cho chúng |
| R3 | ~~Triage τ_low bỏ sót bệnh~~ → **đã loại bỏ trong B thuần** (không triage) | — | N/A. Nếu sau bật triage (B+C) thì rủi ro này quay lại |
| R4 | **Report prompt** bỏ sót coverage / Gemini bịa | TB | Test riêng khâu report: feed bảng cố định, kiểm output có đủ 18 + không hallucinate |
| R5 | **Mâu thuẫn 3 model** (Claude vs CT-Chat) | TB | Quy tắc §7b; log tỉ lệ conflict; nếu cao → xem lại routing |
| R6 | **Batch đa-nhãn làm loãng độ nhạy** (1 call 6 bệnh kém hơn 6 call lẻ?) | TB | A/B: batched vs per-disease trên dev, đo chênh F1 |
| R7 | **Mất finding ngoài-18** nếu bỏ CT-Chat draft | THẤP | Giữ draft song song (§9); đo recall trên nhãn ngoài-18 nếu có |
| R8 | **Terminology không khớp labeler** — report viết tên bệnh mà RadBERT/CT-RATE labeler không bắt → mất điểm dù verify đúng | CAO | Verify ngày-1: chạy labeler trên report mẫu, lock 18 chuỗi chuẩn (Mục 3b); ép canonical_label trong report prompt; làm synonym map |
| R9 | **Trace-back đứt** — kết luận không lần ngược được về ảnh/tool call → mất faithfulness (lợi thế lõi) | CAO | Bắt buộc field `trace` cho mọi finding (Mục 6); audit ngẫu nhiên: từ câu trong report lần về tận ảnh; CI test trace completeness |

**Phải đo/khóa TRƯỚC khi build tiếp:**
1. **R1** — bảng routing có đúng không (nền móng).
2. **R6** — batch có làm tụt F1 không (cốt lõi hướng B; tụt nhiều thì tách cụm nhỏ hơn).
3. **R8** — lock 18 chuỗi nhãn chuẩn từ labeler thực tế NGAY ngày đầu (rẻ, nhưng sai là mất điểm toàn hệ).

---

## 14. Lộ trình triển khai đề xuất

1. **Pre-compute layer** — chạy TotalSegmentator + CT-CLIP cho toàn bộ dev set, cache. (Không LLM, làm trước.)
2. **Lock 18 nhãn chuẩn (R8)** — chạy labeler thực tế của bạn trên report mẫu, in label set, khóa `canonical_label` + viết synonym map. *Làm rất sớm, rẻ, chặn lỗi toàn hệ.*
3. **Bảng routing + validate (R1)** — implement split 2D/3D, đo F1 per-disease per-branch trên dev. Sửa bảng theo data.
4. **Batch slice_vqa (C1-3)** — implement 3 cụm Claude, A/B vs per-disease (R6).
5. **3D branch (C4-6)** — wire CT-Chat targeted questions.
6. **18-finding table + trace-back (R9)** — schema đầy đủ field `trace`; CI test trace completeness. Rule-critic + conflict rules (0 call).
7. **Global review critic** — review toàn cục có điều kiện (chỉ khi có flag).
8. **Gemini report (R4)** — ép canonical_label + coverage + anti-hallucination + bảng map trace-back; test riêng.
9. **CT-Chat draft ngoài-18** — thêm cuối, đo lợi ích.
10. **End-to-end eval** — macro/micro F1 (18 nhãn) + faithfulness, so với CT-Chat baseline & RadAgent.
11. *(Tùy chọn, sau khi có baseline B thuần sạch)* **Bật triage = B+C** — đo xem cắt call có làm tụt chất lượng không.

---

## 15. Cảnh báo phạm vi

Thiết kế kỹ thuật để nghiên cứu/thử nghiệm. **Không phải thiết bị y tế đã validate, không thay quyết định bác sĩ.** CT-Chat/Claude/Gemini đều có thể tự tin mà sai trên ảnh y khoa. Mọi kết luận routing ở đây là **suy luận X-quang tổng quát cần kiểm chứng bằng dữ liệu thật + validation lâm sàng phù hợp** trước khi tin. Lưu ý privacy/tuân thủ (HIPAA/GDPR) khi gửi ảnh CT bệnh nhân ra API bên thứ ba — đây thường là lý do giữ phần 3D self-host.