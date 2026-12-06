# Ngày 9 (+ đối chiếu Ngày 10) — Châu: bảng tổng kết E0 → E2c và các ca Discussion

Không chạy mô phỏng mới: tổng hợp từ Ngày 4–8 (Châu), log/điểm của Hoàng (GitHub `main` dd47bd2) và code PID của Chiến (`7d35388`).
Chiến chưa đẩy kết quả Ngày 7–9 (`PID_best_v2` / Pure Per-Zone PPO, phần Discussion) → 2 dòng đó để trống.
Code: `day9/code/day9_cases.py`. Hình + số: `day9/output/`.

## 1. Bảng tổng kết (LB càng thấp càng tốt; Δ so với `pid_water` cùng bộ chấm)

| Mã | Policy | Dev 10 × 8640 | Val-Full 10 × 8640 | Thắng Val /10 | Tệ nhất Val | Hold-out 10 × 8640 | Public LB |
|---|---|---|---|---|---|---|---|
| E0 | `pid_water` (PID_v0) | 0.0760 | 0.0591 | — | — | 0.0386 ¹ | 0.07414 |
| E1a | sensor_band | — | 0.0580 (−1.8%) | 5 | +7% | — | — |
| E1a | no_setback | — | 0.0522 (−11.6%) | 6 | +30% | — | — |
| E1a | no_setback_worst_zone | — | 0.0941 (+59.3%) | 1 | +150% | — | — |
| E1b | InnerMargin 0.3 K | 0.0802 (+5.5%) | — | — | — | — | — |
| **E1b** | **Precondition60 = PID_best** | 0.0713 (−6.1%) | **0.0504 (−14.7%)** | 7 | +1.8% | **0.0350 (−9.3%)** | **0.07231** |
| E1c | Shutdown khi trống | 0.0855 (+12.6%) | — | — | — | — | — |
| E1c | PID_rule_v1 (Shutdown + chặn áp sưởi) | 0.0732 (−3.6%) | 0.0721 (+22.1%) | 4 | +165% | — | — |
| E1d | Optuna candidate | 0.0615 (−19.0%) | 0.0621 (+5.2%) | 5 | +135% | — | — |
| E2a | **Residual PPO .sum/0.2 ck75** | — | **0.0492** (TB 3 seed; −2.8% vs PID_best) | 6/6/4 ² | — | **0.0343 (−2.0% vs PID_best)** | **0.07085** |
| E2b | Residual PPO .mean/0.2, .mean/0.4 | — | — (Val-Fast +57…+74% vs PID_best → loại) | — | — | — | — |
| E2c | AHU + VAV residual ck25 | — | 0.0502 (seed 42; −0.35% vs PID_best cùng seed) | — | — | — | — |
| — | `PID_best_v2` / Pure Per-Zone PPO (Chiến) | chưa có | chưa có | | | | |
| tham chiếu | v8 vật lý (Hoàng) | 0.00971 | 0.00717 | 10 | −81% | (đã dùng) | 0.00977 |
| tham chiếu | v10.1 vật lý (Hoàng) | 0.00929 | — | | | (đã dùng) | **0.00922** |

¹ `pid_water` Hold-out do Hoàng chạy (`holdout_pid_water.json`); Val-Full `pid_water` dùng số Châu cùng bộ chấm (xem Ngày 8 mục 4).
² Số kịch bản E2a thắng PID_best theo seed 42 / 101 / 202.

## 2. Đối chiếu Val-Full – Hold-out – Public LB (3 mốc chính)

| Mốc | Val-Full | Hold-out | Public LB | Δ vs mốc trước: Val / Hold-out / Public |
|---|---|---|---|---|
| `pid_water` | 0.0591 | 0.0386 | 0.07414 | — |
| PID_best | 0.0504 | 0.0350 | 0.07231 | −14.7% / −9.3% / −2.5% |
| E2a | 0.0492 | 0.0343 | 0.07085 | −2.8% / −2.0% / −2.0% |

- **Thứ hạng giống nhau ở cả 3 tập** (pid_water > PID_best > E2a) → chọn trên Val-Full là đáng tin về thứ tự.
- **Biên độ PID_best co lại mạnh** từ Val (−14.7%) → Hold-out (−9.3%) → Public (−2.5%): lợi của sưởi/làm mát sớm tập trung ở
  Singapore/Phoenix tòa 8 (Val) — tập ẩn có ít kịch bản kiểu này hơn. Đóng góp E2a ổn định hơn (−2.8 / −2.0 / −2.0%).
- Tách đóng góp (DoD Ngày 10): PID cải tiến ≈ −2.5% public, Residual PPO thêm ≈ −2.0% public.
- Cả nhánh PID/RL (0.07) vẫn kém nhánh vật lý (0.0092) khoảng 7.7 lần trên Public LB.

## 3. Các ca cho phần Discussion

### TC-1 (thành công) — PID_best sưởi/làm mát sớm 60 phút, Singapore b2
Hình `fig_tc1_tb1_singapore_cp2.png` (đường cam): bắt đầu làm mát lúc 05:00 → phòng vào dải trước 06:00, % phòng lệch > 1 K
lúc 06–09h giảm từ 12.7% (pid_water) xuống 5.9% (sáng thứ Hai) và 9.9% → 5.5% (giữa tuần). Không dao động.
Val-Full Singapore: −44% so với pid_water.

### TC-2 (thành công) — Residual E2a giảm gió + reheat lúc có người, Phoenix b8 (`fig_tc2_e2a_phoenix.png`)
| Val-Fast 2 016 bước | PID_best | E2a ck75 |
|---|---|---|
| LB | 0.0858 | 0.0745 (−13%) |
| Damper TB lúc có người | 0.357 | 0.315 |
| Reheat TB lúc có người | 0.108 | 0.082 |
| kWh quạt | 3 115 | 2 593 |
| kWh gas (reheat) | 2 330 | 1 751 |
| Tổn thất comfort lúc có người | 97.0 | 84.1 |
| Tổn thất năng lượng + carbon | 76.0 | 66.1 |

Cơ chế: PID_best dao động mạnh (damper 0–0.7, reheat bật/tắt theo chu kỳ, công suất quạt+lạnh ±60 kW); E2a làm phẳng dao động →
**vừa bớt năng lượng vừa bớt lệch nhiệt** (ít vọt lố). Lợi tích lũy đều suốt giờ có người (đồ thị dưới).

### TB-1 (thất bại) — E1c Shutdown khi trống, Singapore b2 (`fig_tc1_tb1_singapore_cp2.png`, đường xanh lá/đỏ)
Sau cuối tuần phòng 30 °C; bật lại lúc 05:00 thì nhiệt độ dao động 17 ↔ 28 °C chu kỳ ~15–20 phút suốt buổi sáng (cả giữa tuần);
% phòng lệch > 1 K lúc 06–09h: 48–71% (so với 6–13% của PID_best/pid_water). Giả thuyết: tích phân PID bị dồn trong lúc tắt
(integral windup). Val-Full Singapore b7 +165% (PID_rule_v1). → Code của Chiến; cần Chiến bổ sung giải thích vật lý.

### TB-2 (thất bại) — E2b .mean/0.2 mở thêm reheat khi phòng đã quá nóng (`fig_tb2_e2b_reheat.png`)
Trên cả 5 kịch bản Val-Fast, ở mọi bước phòng có người, AHU bật và **nhiệt độ trên cận trên dải**, E2b **luôn** tăng reheat
đúng +0.20 (= `delta_scale`, 100% số bước; VD Phoenix b8 room_20: reheat PID 0 → 0.10 suốt ngày trong khi phòng ~25 °C > 24.8 °C).
→ Actor E2b đã **bão hòa ở hằng số** (đầu ra tanh = +1 với mọi nhiệt độ), không còn phụ thuộc trạng thái: dấu hiệu chính sách sụp
do clip tỷ số chung ~90–100% (Ngày 8, Hình 1). Đây là bằng chứng cụ thể cho kiểu 5C.

## 4. Việc còn chờ Chiến
- `PID_best_v2` (1 vòng sửa có kiểm soát: tắt/chặn áp theo nhiệt độ ngoài trời, reset tích phân) **hoặc** Pure Per-Zone PPO → Châu chấm Val-Full.
- Giải thích vật lý cho TB-1 (code PID của Chiến) và rà soát/README code PID + Optuna.
