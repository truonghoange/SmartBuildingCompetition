# Ngày 5 — Châu: Val-Full cho các ứng viên PID_best (để chốt sáng Ngày 6)

Nguồn: GitHub nhánh `chien` commit 7d35388 ("Day_1-5": E1a…E1d, `pid_optuna_candidate.json`).
Bọc vào bộ chấm chung: `day4/code/chien_day4_policies.py` (đã tái lập khớp từng chữ số điểm 2016 bước của Chiến).
Val-Full = tòa 7, 8 × 5 thành phố = 10 kịch bản × 8640 bước. Mốc = `pid_water`. Mỗi policy chạy Val **một lần**, không chỉnh theo Val.

## 1. Bảng đối chiếu Val-Full E0 → E1d

| Thí nghiệm | Policy | Val-Full LB | Δ vs pid_water | Thắng /10 | Kịch bản tệ nhất | Dev (đối chiếu) |
|---|---|---|---|---|---|---|
| E0 | pid_water | 0.0591 | — | — | — | 0.0760 |
| E1a | sensor_band | 0.0580 | −1.8% | 5 | +7% | — |
| E1a | no_setback | 0.0522 | −11.6% | 6 | +30% | — |
| E1a | no_setback_worst_zone | 0.0941 | +59.3% | 1 | +150% | — |
| E1b | **Precondition 60 phút** | **0.0504** | **−14.7%** | **7** | **+2%** | 0.0713 (−6.1%) |
| E1c | PID_rule_v1 = Shutdown + chặn áp sưởi (mặc định) | 0.0721 | +22.1% | 4 | +165% | 0.0732 (−3.6%) |
| E1d | pid_optuna_candidate (trial 13) | 0.0621 | +5.2% | 5 | +135% | 0.0615 (−19.0%) |
| (tham chiếu) | v8 vật lý (Hoàng) | 0.0072 | −87.9% | 10 | −81% | 0.0097 |

Δ từng kịch bản (%), âm = tốt hơn pid_water:

| Kịch bản | Precond60 | PID_rule_v1 | Optuna |
|---|---|---|---|
| b7 atlanta_8 | +0.5 | −2 | −3 |
| b7 denver_5 | +0.9 | +28 | +4 |
| b7 fairbanks_7 | +1.8 | −2 | −4 |
| b7 phoenix_3 | −0.4 | +53 | +31 |
| b7 singapore_6 | −23.5 | +165 | +135 |
| b8 atlanta_1 | −0.9 | −5 | −6 |
| b8 denver_6 | −0.3 | +20 | +15 |
| b8 fairbanks_8 | −4.3 | −33 | −39 |
| b8 phoenix_4 | −26.7 | +19 | −4 |
| b8 singapore_7 | −55.1 | +77 | +32 |

## 2. Kết luận

1. **Bản Optuna (E1d) không tổng quát hóa**: Dev −19.0% nhưng Val **+5.2%** (kém pid_water), chỉ thắng 5/10, thua tới +135%
   ở Singapore. Mức "−20.8%" Chiến báo (2016 bước) và −19% Dev 8640 đều đến chủ yếu từ fairbanks_1 (kịch bản nặng điểm nhất Dev).
   Optuna vẫn giữ được lợi ở vùng lạnh (Fairbanks b8 −39%) — đúng như phân tích Dev.
2. **PID_rule_v1 (E1c mặc định) tệ hơn pid_water** trên Val (+22.1%), cùng nguyên nhân: tắt khi trống + dao động sau khi
   bật lại ở vùng nóng (Critical Points bộ 2, giả thuyết integral windup — xem báo cáo Ngày 4 mục 6).
3. **Precondition 60 phút là ứng viên PID_best rõ ràng**: tốt nhất trên cả Dev (−6.1%) lẫn Val (−14.7%), thua tối đa +2%.
4. Thứ tự Val khớp thứ tự rủi ro thấy ở Dev (số kịch bản thắng, kịch bản tệ nhất), **không** khớp thứ tự theo Dev mean —
   bài học: chọn theo trung bình Dev bị một kịch bản nặng điểm (fairbanks_1) chi phối.

## 3. Đề xuất cho buổi chốt PID_best (Ngày 6, Cổng G2)

- **Chốt `PID_best` = Precondition60PID** (`controllers.rule_pid.Precondition60PID`, không tham số thêm).
- Nhánh sửa của Chiến (không đổi nền khi Hoàng đã train E2a): Precond60 + (a) tắt/chặn áp **chỉ khi OAT lạnh**,
  (b) reset/đóng băng tích phân PID khi tắt (sửa dao động), (c) Optuna lại trên 8640 bước với mục tiêu phạt kịch bản tệ nhất.
  Chỉ thay PID_best nếu bản sửa thắng Precond60 trên Dev **và** sau đó xác nhận Val một lần.
- Lưu ý khi nộp Kaggle bản có Shutdown: kiểm tra giải mã `occupancy_constant` trên gateway.
- Nhắc lại: mọi PID (0.05–0.07 Val) vẫn kém xa v8 vật lý (0.0072). Nếu mục tiêu là điểm Kaggle, nền cho residual nên cân nhắc v8.

Số liệu (`day5/output/val_full/`):
- `val_full_8640_policy.csv` — 1 dòng / policy: LB Val, Δ vs pid_water, số kịch bản thắng, kịch bản tệ nhất.
- `val_full_8640_scenario.csv` — 1 dòng / policy × kịch bản: LB + phân rã (comfort/E+C lúc có người & trống, độ lệch nhiệt,
  % phòng lệch > 1 K, kWh quạt/điều hòa/gas/bơm, áp suất tĩnh, bật tắt AHU…).
- `val_full_8640_lb_pivot.csv` — bảng LB kịch bản × policy.
