# Kiểm tra sự thật: lớp chuỗi + NER đầu câu + NLI cấp câu

Sinh bởi `scripts/factcheck_report.py --semantic` từ dự đoán đã có (không sinh lại). Lớp thứ hai (`src/vnsum/semantic_check.py`) chỉ chạy trên bản tóm tắt lớp chuỗi chưa đánh dấu.

* NER: `NlpHUST/ner-vietnamese-electra-base` — đánh dấu từ viết hoa đầu câu khi NER gán PER/ORG/LOC và thực thể không có trong bài.
* NLI: `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` — premise = top-3 câu gốc theo BM25; đánh dấu khi P(contradiction) ≥ ngưỡng.
* Phiên bản lớp thứ hai: 2.

## 1. Chọn ngưỡng NLI trên bộ chỉnh quy tắc (`results/long_v2/human_eval`, 40 mục người chấm)

Ràng buộc: NLI không được đánh dấu thêm mục nào người chấm ≥ 4; trong các ngưỡng thỏa, chọn ngưỡng bắt thêm nhiều mục ≤ 2 nhất (hòa: chọn ngưỡng cao hơn). Bộ này nhỏ (9 mục ≤ 2, 30 mục ≥ 4) và đã dùng để chỉnh lớp chuỗi, nên số ở đây lạc quan.

| Ngưỡng | Đánh dấu thêm | trong đó người ≤ 2 | người = 3 | người ≥ 4 |
|---:|---:|---:|---:|---:|
| 0.50 | 10 | 4 | 0 | 6 |
| 0.60 | 9 | 3 | 0 | 6 |
| 0.70 | 7 | 2 | 0 | 5 |
| 0.80 | 7 | 2 | 0 | 5 |
| 0.85 | 6 | 2 | 0 | 4 |
| 0.90 | 6 | 2 | 0 | 4 |
| 0.95 | 4 | 1 | 0 | 3 |
| 0.97 | 1 | 0 | 0 | 1 |
| 0.98 | 0 | 0 | 0 | 0 |
| 0.99 **← chọn** | 0 | 0 | 0 | 0 |

NER đầu câu (không có tham số chỉnh) đánh dấu thêm 0 mục trên bộ này.

Ngưỡng 0.99 không bắt thêm mục ≤ 2 nào trên bộ chỉnh: không có bằng chứng NLI giúp ích; ngưỡng chỉ là mức thận trọng nhất của lưới.

## 2. Kiểm chứng độc lập: 800 mục judge đã chấm (`results/main`, ngưỡng cố định 0.99)

Độ chính xác = % bản bị đánh dấu mà judge chấm ≤ 2; độ phủ = % bản judge chấm ≤ 2 bị đánh dấu. CI 95% bootstrap theo bài gốc, phân tầng theo dataset (như `src/vnsum/eval/stats.py`). Judge có thể sai; đây là đối chiếu, không phải sự thật.

Mức nền: judge ≤ 2 ở 17.0% trong 800 mục.

| Tổ hợp | Bị đánh dấu | Độ chính xác % [CI 95%] | Độ phủ % [CI 95%] | Faithfulness TB (bị đánh dấu) |
|---|---:|---:|---:|---:|
| Chỉ lớp chuỗi | 51 | 54.9 [41.2, 68.0] | 20.6 [14.5, 27.6] | 2.73 |
| Chuỗi + NER | 54 | 55.6 [41.4, 69.1] | 22.1 [15.9, 29.5] | 2.72 |
| Chuỗi + NER + NLI | 61 | 57.4 [44.3, 69.0] | 25.7 [19.0, 33.6] | 2.69 |

### Chỉ phần đánh dấu THÊM của mỗi lớp (quyết định có nên bật, vì `drop` xóa câu)

| Lớp thêm | Đánh dấu thêm | Judge ≤ 2 trong phần thêm % [CI 95%] | Hiệu độ phủ (điểm %) [CI 95%] |
|---|---:|---:|---:|
| NER (so với chỉ chuỗi) | 3 | 66.7 [0.0, 100.0] | +1.5 [+0.0, +3.6] |
| NLI (so với chuỗi + NER) | 7 | 71.4 [42.9, 100.0] | +3.7 [+0.8, +6.9] |

## 3. Tỷ lệ bị đánh dấu theo hệ thống (toàn bộ dự đoán, % [CI])

| Hệ thống | n | Chỉ lớp chuỗi | Chuỗi + NER | Chuỗi + NER + NLI |
|---|---:|---:|---:|---:|
| `lead3` | 1,910 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.3 [0.1, 0.6] |
| `vit5_lora` | 1,910 | 4.4 [3.4, 5.4] | 4.5 [3.5, 5.5] | 6.3 [5.1, 7.6] |
| `vit5_public` | 1,910 | 12.6 [11.1, 14.1] | 12.9 [11.5, 14.4] | 13.5 [12.0, 14.9] |
| `llm_zeroshot` | 1,910 | 4.6 [3.7, 5.5] | 4.8 [3.9, 5.7] | 5.1 [4.1, 6.0] |

Lead-3 chép nguyên câu gốc nên không thể mâu thuẫn với bài: mọi bản Lead-3 lớp thứ hai đánh dấu là **báo nhầm chắc chắn** — NER 0, NLI 6 trên 1,910 bản (mức báo nhầm tối thiểu, đo không cần judge).

## 4. Độ nhạy theo ngưỡng trên tập kiểm chứng (CHỈ THAM KHẢO — không dùng để chọn ngưỡng)

| Ngưỡng | Bị đánh dấu (chuỗi + NER + NLI) | Độ chính xác % | Độ phủ % |
|---:|---:|---:|---:|
| 0.50 | 159 | 40.9 | 47.8 |
| 0.60 | 130 | 44.6 | 42.6 |
| 0.70 | 113 | 47.8 | 39.7 |
| 0.80 | 99 | 48.5 | 35.3 |
| 0.85 | 93 | 50.5 | 34.6 |
| 0.90 | 81 | 54.3 | 32.4 |
| 0.95 | 71 | 57.7 | 30.1 |
| 0.97 | 65 | 58.5 | 27.9 |
| 0.98 | 63 | 58.7 | 27.2 |
| 0.99 | 61 | 57.4 | 25.7 |

## 5. Ví dụ lớp thứ hai đánh dấu (judge đã chấm)

| Hệ thống | id | Judge | Lớp | Câu / mục |
|---|---|---:|---|---|
| `vit5_lora` | vietnews-test-17743 | 1 | NER | Tập đoàn công nghệ Trung Quốc |
| `vit5_lora` | wikilingua_vi-027b2965e0d8-0 | 1 | NLI | Để quần áo bị lem màu vào máy sấy. (P=0.99) |
| `vit5_public` | wikilingua_vi-ddd7dd154fa9-0 | 1 | NLI | Nếu đang có thói quen uống nước , bạn không nên tự uống , nhưng nếu muốn giảm cân , hãy uống nước trước các bữa ăn . (P=0.99) |
| `vit5_public` | vietnews-test-6566 | 1 | NLI | Nếu một cuộc xung đột nổ ra , Mỹ sẽ giữ nguyên cam kết an ninh với Hàn Quốc và đẩy mạnh viện trợ hạt nhân đến tay Triều Tiên . (P=0.99) |
| `vit5_lora` | wikilingua_vi-4cdfcc64932b-2 | 2 | NLI | Nhấp vào tùy chọn Mail Drop ở góc trên bên phải trang iCloud. (P=1.00) |
| `vit5_lora` | vietnews-test-18632 | 2 | NLI | Năng suất lao động của Việt Nam đạt 11.142 USD, chỉ bằng 7,3% mức năng suất của Singapore, 19% của Malaysia; 37% của Indonesia... (P=0.99) |
| `vit5_public` | vietnews-test-6928 | 2 | NER | Moskva |
| `llm_zeroshot` | vietnews-test-5134 | 5 | NLI | Vụ cháy tại tòa nhà ba tầng ở Thanh Viễn khiến nhiều người chết và 5 người bị thương; cảnh sát cho biết nguyên nhân sơ bộ là phóng hỏa. (P=0.99) |
| `llm_zeroshot` | vietnews-test-21588 | 5 | NLI | VEC kỷ luật bốn đơn vị, năm cá nhân và đình chỉ giám đốc Ban Quản lý dự án sau sự cố hư hỏng mặt đường cao tốc Đà Nẵng - Quảng Ngãi. (P=1.00) |
| `llm_zeroshot` | vietnews-test-10390 | 5 | NER | Washington |
