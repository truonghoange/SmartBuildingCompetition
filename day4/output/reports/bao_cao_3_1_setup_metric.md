# 3.1 Thiết lập thí nghiệm & Thước đo (nháp — Châu, Ngày 4)

## 3.1.1 Môi trường và nhiệm vụ
- Simulator HVAC của BTC (starter-kit `smart_buildings`), bước điều khiển 5 phút. 1 lượt đầy đủ = **8.640 bước (30 ngày)**, bắt đầu Chủ nhật 06:00.
- Lịch: comfort mode 06:00–19:00, thứ Hai đến thứ Sáu (156 bước/ngày). Thứ Bảy và Chủ nhật trống. Người đến/về ngẫu nhiên trong khung này, có ngày lễ Mỹ (VD Denver b7 có 1 ngày comfort mode không có người).
- Hành động: mỗi AHU (nhiệt độ gió cấp, áp suất tĩnh, tỉ lệ hồi gió, bật/tắt), nhiệt độ nước nóng, và **từng phòng/VAV** (độ mở damper, van reheat). Số phòng thay đổi theo tòa (VD tòa 2 có 85 phòng).
- Kịch bản = tòa × khí hậu (Atlanta, Denver, Fairbanks, Phoenix, Singapore).

## 3.1.2 Phần thưởng và điểm LB
- Phần thưởng mỗi bước:

  `r_t = 0,6 · npr_t − 0,2 · E_t − 0,2 · C_t`

  - `npr`: hối tiếc năng suất đã chuẩn hóa. Bằng 0 khi không có người.
  - `E`: chi phí năng lượng (điện + gas) đã chuẩn hóa.
  - `C`: phát thải carbon đã chuẩn hóa.
- **Điểm LB = |trung bình r_t trên mọi bước|**, càng thấp càng tốt. Báo cáo theo từng kịch bản và trung bình cộng các kịch bản.
- Phân rã: `r = comfort + energy + carbon` với sai số ≤ 2,4e-7 tương đối (độ chính xác float32). Nhờ vậy tách được tổn thất thành 3 phần:
  - **OccComfort**: comfort khi có người;
  - **OccE+C**: năng lượng và carbon khi có người;
  - **UnoccE+C**: năng lượng và carbon khi không có người.

## 3.1.3 Bộ chấm
- Bộ chấm do nhóm tự viết, mô phỏng đúng `run_policy()` của BTC:
  - `metrics_path=None`, `_occupancy_normalization_constant = 125`;
  - `env.reset()` không seed;
  - hành động ép kiểu float32/int32.
- Đã kiểm tra khớp **tuyệt đối** với số liệu Dev của Chiến (5/5 kịch bản `b1/singapore_8`), và khớp với `pid_water` builtin qua self-test (5/5).
- Không dùng `baseline_returns.json` của BTC: file được tạo trước bản sửa simulator nên lệch −16% đến +155% (insight D1). Mọi so sánh đều chạy lại `pid_water` bằng cùng bộ chấm, trên cùng kịch bản và cùng số bước.

## 3.1.4 Chia dữ liệu (khóa từ Ngày 3, `splits.json`)

| Tập | Tòa | Kịch bản | Bước | Dùng để |
|---|---|---|---|---|
| Dev | 1, 2 | 10 | 8.640 (sàng lọc 2.016 / 4.032) | thiết kế luật, tune tham số, Optuna |
| Val-Fast | 7, 8 | 5 (1/khí hậu) | 2.016 | **chỉ để loại** phương án tệ hơn > 20% |
| Val-Full | 7, 8 | 10 | 8.640 | **quyết định** giữ/bỏ |
| Hold-out | 4, 5 | 10 | 8.640 | khóa tới Ngày 10, chấm 1 lần |

- Không chọn ngưỡng hay tham số trên Val. VD ngưỡng setback theo thời tiết được chọn **chỉ trên Dev** (quét ngưỡng + leave-one-scenario-out).

## 3.1.5 Quy tắc ra quyết định (bảng Ablation)
- Tham chiếu: `pid_water` (`PIDWaterResetPolicy`), cùng split và cùng số bước.
- Δ LB = LB(biến thể) / LB(`pid_water`) − 1, tính trên trung bình các kịch bản. Kèm theo:
  - số kịch bản thắng;
  - Δ của kịch bản tệ nhất;
  - Δ điện quạt (blower kWh).

| Điều kiện | Kết luận |
|---|---|
| Δ LB > +20% | BỎ |
| Δ điện quạt > +10% | Cảnh báo "nổ quạt" |
| Tốt hơn trên Val-Fast 2.016 | Chỉ là ứng viên, bắt buộc chấm Val-Full 8.640 |
| \|Δ LB\| < 3% trên Val-Full | Trung tính (nhiễu seed) |
| Tốt hơn trung bình nhưng tệ hơn > 20% ở một kịch bản | Giữ có điều kiện |
| Tốt hơn ≥ 3% trên Val-Full | GIỮ |

Cơ sở của các ngưỡng:
- **Ngưỡng nhiễu 3%:** đổi seed người và đối lưu làm LB lệch 0,4–2,4% nhưng không đổi thứ hạng (D3).
- **Val-Fast không đủ để quyết định:**
  - 7 ngày từng chọn sai policy tốt nhất (D2);
  - 7 ngày phóng đại tác dụng của `no_setback` từ −32% thành −12% (D8).

## 3.1.6 Thước đo phụ (chẩn đoán, không dùng để xếp hạng)
- **Tiện nghi:**
  - độ lệch trung bình và p95 so với dải setpoint;
  - % (phòng × bước) lệch > 1 K;
  - chênh nóng–lạnh giữa các phòng (spread).
- **Thiết bị:**
  - kWh quạt, làm lạnh, gas, bơm;
  - % bước có người mà AHU đổi trạng thái;
  - % VAV mở reheat.
- **Buổi sáng và cuối tuần** (Ngày 4, `day4_morning_metrics.py`), cho E1b/E1c:
  - tổn thất comfort 06–08h và tỉ trọng của nó trong cả ca;
  - tổn thất một sáng thứ Hai so với một sáng ngày thường;
  - E+C trong khung 03–06h (chi phí bật sớm), ban đêm và cuối tuần;
  - số phút từ 06:00 tới khi ≤ 10% phòng còn lệch > 1 K.
- **Critical Points:** nhiệt độ 85 phòng và trạng thái AHU theo thời gian. Bộ 1: 3 ngày làm việc. Bộ 2: giao ca sáng 03–10h.
