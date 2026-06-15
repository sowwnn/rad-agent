Câu 1: Có phải do CT-Chat 4-bit không?
Gần như chắc KHÔNG phải nguyên nhân chính. Lý do:

Bịa của CT-Chat là có hệ thống — luôn kể đúng những bệnh đó (Bronchiectasis 16/19, Emphysema 15/19...). 4-bit gây nhiễu ngẫu nhiên, không gây kiểu "lúc nào cũng ghi bronchiectasis". Đây là thói quen viết báo cáo mẫu của CT-Chat (do cách nó được train/prompt), không phải lỗi lượng tử hoá.
Muốn chắc thì A/B: chạy CT-Chat bf16 vs 4-bit chỉ riêng bước report trên vài ca. Nhưng đây là ưu tiên thấp — kể cả bf16 mà vẫn bịa theo mẫu thì không cứu được.
→ Đừng đổ cho 4-bit. Gốc là bản thân CT-Chat hay over-call + không có ai chặn.

Câu 2: slice_vqa (MedGemma) — nặng, thay bằng API?
Về F1: slice_vqa KHÔNG phải vấn đề. Lỗi FP đến từ report của CT-Chat, không phải slice_vqa. Đổi MedGemma → API sẽ không tăng F1.

Về VRAM: đổi được, nhưng lợi ít. MedGemma-4B (4-bit) chỉ ~4GB — không phải thằng nặng; CT-Chat mới nặng. Đổi slice_vqa sang Gemini API (SLICE_VQA_BACKEND=gemini, đã hỗ trợ sẵn) chỉ giải phóng ~4GB.

→ Chỉ đổi nếu cần VRAM hoặc gọn vận hành, đừng kỳ vọng F1. Có thể nhích nhẹ recall (API VLM nhìn tổn thương khu trú tốt hơn chút) nhưng không phải đòn bẩy chính.

Câu 3: Critic — tối ưu để bắt nhiều lỗi hơn?
Directive cho thấy gate vẫn bắt được kha khá, nhưng critic thất bại vì 2 lý do:

a) Directive dẫn tới "tự xác nhận lại". Lệnh hiện tại là "verify lại bằng tool khác và update" → agent gọi ct_vqa/segmentation (vẫn họ CT-Chat) → xác nhận lại chính cái bịa → FP sống sót. Critic không bao giờ được phép xoá.

b) Ngưỡng gate có "vùng chết". Trigger bắt over-call (precision-risk) chỉ chạy khi prob ≤ 0.20. Bệnh bịa có prob 0.20–0.65 lọt hết.

Cách sửa (theo thứ tự đáng làm nhất):

Đổi directive sang "mặc định XOÁ": "Classifier phản đối (prob X thấp). MẶC ĐỊNH BỎ finding này khỏi report, trừ khi segmentation cho bằng chứng khu trú rõ ràng." → đảo chiều thiên kiến từ xác nhận sang bác bỏ.

Nới gate precision: thay vì prob ≤ 0.20, flag mọi bệnh report khẳng định mà prob < 0.5. Bắt được nhiều FP hơn hẳn.

Thêm 1 bước lọc cứng (code, không cần LLM): sau report cuối, xoá thẳng bệnh nào report ghi mà classifier prob < ngưỡng. Rẻ, chắc chắn hơn critic LLM. Đây là đòn bẩy precision mạnh nhất.

Nhưng — điểm mấu chốt phía sau cả 3
Mọi cách chặn FP đều dựa vào classifier. Mà classifier đang rất yếu (sót 20/20 ca). Nếu tin nó để xoá FP, có nguy cơ xoá nhầm cả bệnh thật.

→ Gốc rễ thật sự = chất lượng disease_classifier. Nó vừa không bắt được bệnh thật (gây sót), vừa không đủ tin để chặn bịa (gây thừa). Đáng đầu tư nhất là làm classifier tốt hơn / calibrate lại ngưỡng, rồi mới đến gate precision (#2, #3).

Muốn mình phác cụ thể bước lọc cứng precision (#3) hay xem prob phân bố của classifier để chọn ngưỡng không?