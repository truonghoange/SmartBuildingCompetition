# Ngày 4 — Chấm các policy PID của Chiến (E1b / E1c / E1d) trên Dev 8640 bước

Nguồn code: GitHub nhánh `chien` (commit 7d35388) → `day4/input/chien/`.
Bọc vào bộ chấm chung: `day4/code/chien_day4_policies.py` (tái lập khớp từng chữ số điểm 2016 bước Chiến báo,
VD `ShutdownWithHeatingCapPID` atlanta_2 = 0.0195066, bản Optuna = 0.0211722).
Dev = tòa 1, 2 × 5 thành phố = 10 kịch bản, 8640 bước (30 ngày). Mốc = `pid_water` (Dev 0.0760).
Số liệu: `day4/output/chien_dev/chien_dev_8640_{policy,scenario}.csv`.

## 1. Kết quả tổng

| Policy (thí nghiệm) | Dev LB | Δ vs pid_water | Thắng /10 | Kịch bản tệ nhất |
|---|---|---|---|---|
| pid_water (mốc) | 0.0760 | — | — | — |
| E1b InnerMargin 0.3 K, không hạ nhiệt đêm | 0.0802 | +5.5% | 8 | Fairbanks +22% |
| E1b Precondition 60 phút | 0.0713 | **−6.1%** | 9 (1 hòa) | +0.1% |
| E1c Shutdown khi trống | 0.0855 | +12.6% | 4 | Singapore b2 +166% |
| E1c Shutdown + chặn áp sưởi (mặc định) | 0.0732 | −3.6% | 5 | Singapore b2 +224% |
| E1d Shutdown + chặn áp sưởi (Optuna) | **0.0615** | **−19.0%** | 5 | Singapore b2 +168% |

Δ từng kịch bản (%), âm = tốt hơn pid_water:

| Kịch bản | InnerMargin | Precond60 | Shutdown | HeatCap | HeatCap Optuna |
|---|---|---|---|---|---|
| b1 atlanta_2 | −20.6 | +0.1 | +0.1 | −1.7 | +3.6 |
| b1 denver_7 | −20.1 | −1.7 | −1.7 | −1.6 | −0.3 |
| b1 fairbanks_1 | +22.1 | −1.0 | −19.4 | −55.3 | −61.6 |
| b1 phoenix_5 | −7.1 | −18.3 | +18.3 | +10.3 | −21.0 |
| b1 singapore_8 | −30.5 | −6.5 | +65.3 | +79.5 | +24.5 |
| b2 atlanta_3 | −33.8 | −0.5 | +7.5 | +18.7 | +23.0 |
| b2 denver_8 | −9.3 | −1.6 | −3.3 | −7.0 | −5.1 |
| b2 fairbanks_2 | +21.9 | −1.1 | −5.8 | −21.4 | −22.9 |
| b2 phoenix_6 | −4.5 | −18.2 | +106.9 | +91.6 | +49.2 |
| b2 singapore_1 | −5.9 | −13.5 | +166.3 | +224.4 | +168.4 |

## 2. Phân rã (trung bình / kịch bản, đơn vị reward/bước; tổn thất buổi sáng = tổng 06–08h ngày làm việc)

| Policy | Comfort lúc có người | E+C lúc có người | E+C lúc trống | Tổn thất sáng 06–08h | E+C đêm ngày thường | E+C cuối tuần |
|---|---|---|---|---|---|---|
| pid_water | 0.0402 | 0.0238 | 0.0119 | 59.7 | 22.5 | 55.1 |
| InnerMargin | **0.0285** | 0.0188 | 0.0329 | **35.6** | 114.2 | 123.0 |
| Precond60 | 0.0365 | 0.0211 | 0.0137 | 52.1 | 22.0 | 55.9 |
| Shutdown | 0.0487 | 0.0304 | 0.0064 | 78.2 | 1.7 | 1.6 |
| HeatCap | 0.0454 | 0.0230 | 0.0048 | 74.6 | 1.1 | 1.1 |
| HeatCap Optuna | 0.0407 | **0.0168** | **0.0040** | 71.8 | 0.8 | 1.0 |

## 3. Nhận định

1. **Shutdown cắt gần hết E+C ngoài giờ** (đêm 22.5 → 1.7, cuối tuần 55 → 1.6) nhưng **khởi động lạnh/nóng**: tổn thất
   comfort buổi sáng +31%, comfort lúc có người +21%. Ở vùng nóng (Singapore, Phoenix) phòng tích nhiệt qua đêm/cuối tuần,
   60 phút làm mát sớm không đủ → thua nặng (+107% … +224%). Ở Fairbanks thì có lợi lớn (sưởi đêm rất đắt).
2. **Chặn áp sưởi (E1c/E1d)** sửa đúng điểm yếu lớn nhất của pid_water: đốt gas quá tay ở Fairbanks (−55…−62% b1).
   Optuna giảm thêm E+C lúc có người (0.0238 → 0.0168) và cứu Phoenix b1, nhưng **không sửa được lỗi Shutdown ở vùng nóng**.
3. **Điểm −19% của bản Optuna phụ thuộc nặng vào fairbanks_1** (kịch bản nặng điểm nhất Dev, pid_water 0.302):
   chỉ thắng 5/10 kịch bản. Kết quả 2016 bước của Chiến (−20.8%) tái hiện được về tổng, nhưng rủi ro tổng quát hóa cao.
4. **InnerMargin (bỏ hạ nhiệt đêm)** cho comfort tốt nhất (sáng −40%) nhưng E+C ngoài giờ ×3 → thua ở Fairbanks; tốt ở mọi nơi khác.
5. **Precond60 là thay đổi "an toàn" duy nhất**: thắng/hòa 10/10, tệ nhất +0.1%.

## 4. Đề xuất cho Chiến (vòng sau)

- **Shutdown/chặn áp theo khí hậu**: chỉ tắt khi trống nếu nhiệt độ ngoài trời đủ lạnh (VD OAT < ~10 °C) — vùng nóng giữ
  chế độ eco (không tắt hẳn) + Precond60. Kỳ vọng: giữ được −55…−62% ở Fairbanks, bỏ được +50…+224% ở Singapore/Phoenix.
- **Precondition theo độ lệch** thay vì cố định 60 phút: sau cuối tuần (sáng thứ Hai) cần sớm hơn.
- **InnerMargin chỉ khi không lạnh**: kết hợp ngưỡng OAT, tránh sưởi đêm ở Fairbanks.
- **Tune Optuna trên 8640 bước, mục tiêu có ràng buộc** (VD trung bình + phạt kịch bản tệ nhất), không chỉ trung bình 2016 bước.
- **Lưu ý khi nộp Kaggle**: Shutdown giải mã số người bằng `occupancy_constant`; bộ chấm chung dùng 0.0 (khớp cách Chiến chạy),
  nhưng gateway Kaggle có thể khác (v8 của Hoàng giải mã `(raw − min_occ)/(1 + min_occ)`) → kiểm tra trước khi nộp.

## 5. Chưa làm

- Critical Points bộ 2 (zoom 03–10h từng phòng) cần log theo phòng (`zones_*.parquet`); lượt chạy hàng loạt này chỉ lưu log
  theo bước → cần chạy lại 1–2 kịch bản có `--save-zones` (VD singapore_1, fairbanks_1) nếu muốn hình.
- Val-Full (tòa 7, 8): chưa chạy — chờ Chiến chọn bản sửa theo mục 4 (chọn trên Dev rồi mới xác nhận Val 1 lần).
- So với v8 (vật lý): mọi PID vẫn ở 0.06–0.08, v8 ở 0.0097.

## 6. Critical Points bộ 2 — giao ca sáng 03–10h (chạy lại 14 ngày có log từng phòng)

Hình: `day4/output/critical_points/fig_day4_cp2_chien_{fairbanks_1,singapore_1}.png`; số: `day4_cp2_chien_metrics.csv`.
Sáng thứ Hai = ngày 8 (tuần 2), giữa tuần = ngày 10.

| Kịch bản / buổi sáng | Chỉ số | pid_water | Precond60 | Shutdown | HeatCap Optuna |
|---|---|---|---|---|---|
| fairbanks_1 thứ Hai | nhiệt độ TB lúc 06:00 (°C) | 13.9 | **18.8** | 11.0 | 15.5 |
| | tổn thất comfort 06–09h | 11.9 | **8.5** | 28.8 | 13.7 |
| fairbanks_1 giữa tuần | nhiệt độ TB lúc 06:00 | 14.1 | 16.8 | 15.8 | **19.4** |
| | tổn thất comfort 06–09h | 15.4 | 13.1 | 15.8 | **6.4** |
| singapore_1 thứ Hai | % phòng lệch > 1 K (06–09h) | 12.7 | **5.9** | 69.5 | 71.0 |
| singapore_1 giữa tuần | % phòng lệch > 1 K (06–09h) | 9.9 | **5.5** | 48.4 | 61.5 |

Quan sát:
1. **Fairbanks, sáng thứ Hai sau Shutdown cả cuối tuần: phòng xuống ~−5 °C lúc 05:00** (tắt hẳn 2 ngày ở −20…−30 °C ngoài trời).
   Bật lại lúc 05:00 (Precondition 60 phút) không kịp: 06:00 mới 11 °C, đến 10:00 vẫn < 17 °C → cả buổi sáng thứ Hai mất comfort.
   HeatCap Optuna hồi nhanh hơn (15.5 °C lúc 06:00) nhưng vẫn thiếu. Giữa tuần (chỉ tắt 1 đêm) HeatCap Optuna lại tốt nhất.
   → Sau cuối tuần ở vùng lạnh cần bật sớm hơn nhiều giờ (theo độ lệch), hoặc không tắt hẳn mà giữ mức chống lạnh (VD 10–12 °C).
2. **Singapore: Shutdown/HeatCap gây DAO ĐỘNG mạnh sau khi bật lại** — nhiệt độ phòng lắc 17 ↔ 28 °C theo chu kỳ ~15–20 phút,
   kéo dài suốt buổi sáng (cả giữa tuần). Không phải chỉ do "không kịp làm mát": phòng đã về ~24 °C nhưng tiếp tục
   bị làm lạnh quá tay rồi lại nóng lên. pid_water và Precond60 không dao động (±1 K quanh 24 °C).
   Giả thuyết mạnh: **tích phân PID bị bão hòa (integral windup)** — khi trả lệnh AllOff, `super().get_action(obs)` vẫn được
   gọi mỗi bước nên bộ PID tiếp tục cộng dồn sai số trong lúc máy tắt (phòng 30 °C) → bật lại thì xuất lệnh cực đại, vọt lố.
   → Đề xuất Chiến: khi tắt thì reset/đóng băng tích phân của PID, hoặc khởi động lại PID mềm (bumpless transfer).
3. **Precond60 sạch nhất ở cả 2 kịch bản**: lên nhiệt/làm mát sớm 1 giờ, không dao động — khớp với việc nó thắng/hòa 10/10 trên Dev.

## 7. Val-Full (tòa 7, 8 — 8640 bước, chạy 1 lần) cho Precond60

| Kịch bản | pid_water | Precond60 | Δ |
|---|---|---|---|
| b7 atlanta_8 | 0.0472 | 0.0475 | +0.5% |
| b7 denver_5 | 0.0359 | 0.0362 | +0.9% |
| b7 fairbanks_7 | 0.0534 | 0.0543 | +1.8% |
| b7 phoenix_3 | 0.0432 | 0.0430 | −0.4% |
| b7 singapore_6 | 0.0348 | 0.0266 | −23.5% |
| b8 atlanta_1 | 0.0299 | 0.0296 | −0.9% |
| b8 denver_6 | 0.0204 | 0.0204 | −0.3% |
| b8 fairbanks_8 | 0.1114 | 0.1066 | −4.3% |
| b8 phoenix_4 | 0.1525 | 0.1118 | −26.7% |
| b8 singapore_7 | 0.0620 | 0.0278 | −55.1% |
| **Tổng** | **0.0591** | **0.0504** | **−14.7%** (thắng 7/10, tệ nhất +1.8%) |

Kết luận: Precond60 **được xác nhận trên Val** — cải thiện còn lớn hơn Dev (−14.7% so với −6.1%), lợi chủ yếu ở vùng nóng
(Singapore, Phoenix), 3 kịch bản thua đều rất nhỏ (≤ +1.8%). Đây là thay đổi PID nên giữ làm nền cho các bản sửa tiếp theo.
