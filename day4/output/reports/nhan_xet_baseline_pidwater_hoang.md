# Nhận xét notebook `truonghoangeee/baseline-pidwater` (Hoàng) — Châu, 02/12

## Notebook làm gì
- Notebook private, Internet tắt, gắn dữ liệu competition, chạy CPU.
- Cell 1–2: chép nguyên `pid.py` và `pid_plus.py` của BTC (commit `1fb7560…`) vào notebook để không phụ thuộc vào gói `smart_buildings`.
- Cell 3, khi chạy trên Kaggle: `class Policy(PIDWaterResetPolicy, api.Policy)` → `SmartBuildingsInferenceServer(Policy).run(...)`.
- Cell 3, khi chạy local: so action với `PIDWaterResetPolicy` gốc trong 32 bước trên `b1/fairbanks_1` và `b2/phoenix_6` (kiểm tra dtype, shape, giá trị hữu hạn, khớp tuyệt đối).
- Đã nộp ngày 29/11 với mô tả "official PIDWaterResetPolicy, default parameters": **Public LB = 0,07414**.

## Kiểm tra độc lập
| Kiểm tra | Kết quả |
|---|---|
| Code chép so với starter-kit trên server | `pid.py`: **giống 100%** (288 dòng). `pid_plus.py`: chỉ khác 1 dòng (bỏ `import PIDPolicy`, dùng class ở cell trước) → đúng là `pid_water` gốc |
| Lượt chạy thử trên Kaggle (`b1/atlanta_2`) | Gateway: tổng −212,3799 / **8.641 bước**, TB −0,0246 |
| Bộ chấm của Châu, cùng kịch bản | tổng −212,3539 / **8.640 bước**, LB 0,024578 → **khớp**; chênh 0,026 đúng bằng reward của 1 bước thêm |
| Public LB so với tập nội bộ (`pid_water`) | Public **0,0741** · Dev 8640 **0,0760** · Val-Full 8640 **0,0591** |

## Nhận xét
1. **Notebook đạt mục tiêu.** Đây là baseline nộp được, đúng `pid_water` mặc định, và có test khớp action. Làm khung để nộp sau này là hợp lý: chỉ cần thay class trong cell 1–2.
2. **Bộ chấm nội bộ được xác nhận bằng gateway chính thức.** Đây là bằng chứng mạnh nhất từ trước tới giờ: khớp tới 1e-4 trên 1 kịch bản, và lệch nhau chỉ đúng 1 bước. Gateway chạy **8.641 bước** (thêm 1 bước sau 8.640), nên LB chính thức ≈ tổng / 8.641. Ảnh hưởng chỉ khoảng 0,01%, không đổi thứ hạng, nhưng nên ghi vào mục 3.1.
3. **Public LB 0,0741 gần Dev (0,0760) hơn Val-Full (0,0591).**
   - Tập test ẩn có vẻ khó gần bằng Dev. Val-Full (tòa 7, 8) "dễ" hơn khoảng 20%.
   - Hệ quả: so sánh nên dùng **Δ% so với `pid_water`**, không dùng LB tuyệt đối của Val để dự đoán điểm Kaggle.
4. **Test local mới kiểm 32 bước** trên 2 kịch bản. Như vậy đủ để thấy code không khác gốc, nhưng chưa thấy được lỗi trạng thái dài hạn (bộ tích phân PID, chuyển ngày, chuyển tuần).
   - Khi thay bằng policy của nhóm (PID_rule_v1, Residual RL), nên kiểm ít nhất **1 kịch bản × 8.640 bước** và so tổng reward với bộ chấm nội bộ (sai số < 1e-6 tương đối).
   - Nên thêm kiểm tra rằng policy **không đọc file ngoài và không cần Internet** (Kaggle chạy offline).
5. **Lịch sử nộp của nhóm có vài điểm cần làm rõ với Hoàng:**
   - Có 3 bài nộp điểm **0,0098–0,0116**, không có mô tả. **Đã rõ:** đây là bộ điều khiển "Physics-Optimal" của Hoàng (v7 = 0,01001, v8 = 0,00977), xem `nhan_xet_hoang_physics_v8.md`.
   - Có 1 bài nộp **đang PENDING** từ 07:47 hôm nay, chưa rõ là phiên bản nào.
   - Nên đặt quy ước: **mỗi bài nộp phải có mô tả** (tên policy, commit, LB nội bộ).
6. **Nhỏ:**
   - Notebook chép cả LICENSE vào cell markdown. Như vậy đúng giấy phép Apache, không vấn đề gì.
   - Notebook không ghi phiên bản docker. Kaggle đã cố định image qua `docker_image` trong metadata nên vẫn ổn.
