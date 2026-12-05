# Ngày 6 — Châu: đường cong Validation theo checkpoint E2a (residual PPO trên PID_best)

Đầu vào (GitHub `main` 3a6fa33, Hoàng): `pid_best_locked.json` = `Precondition60PID`; checkpoint E2a update 0/25/50/75/100/120
(`.sum`, `delta_scale` 0.2, train 120 update × 5 Dev-fast), actor NumPy `actor_XXXX.json` → `day6/input/e2a/`.
Code: `day6/code/e2a_residual_policy.py` (tái lập ResidualEnvWrapper + NumpyInferenceActor), `day6/code/day6_e2a_curve.py`.
Val-Fast = 5 kịch bản tòa 7/8 × 2016 bước (theo kế hoạch: chọn checkpoint trên Val-Fast, không đụng Val-Full).

## 0. Kiểm tra tái lập với số của Hoàng

- PID_best (update 0): **khớp 5/5 kịch bản** từng chữ số (VD denver_5 0.0162913).
- Checkpoint: khớp ≤ 0.01% ở 20/30 cặp; denver_5 ck75 lệch 9e-9.
  **Nhưng có cặp lệch lớn: phoenix_4 ck75 +16.8%, singapore_7 ck50 −6.2%** — dù actor và PID giống hệt.
  → Policy residual **rất nhạy với sai số số học nhỏ** (float32 ~1e-9 khuếch đại qua vòng kín → quỹ đạo khác hẳn).
  Đây là dấu hiệu bất ổn: một thay đổi vô hại về số học làm điểm một kịch bản đổi 17%.

## 1. Đường cong Val-Fast (seed mặc định)

| Update | Val-Fast LB | Δ vs PID_best | Thắng /5 |
|---|---|---|---|
| 0 (PID_best) | 0.05344 | — | — |
| 25 | 0.04931 | −7.7% | 2 |
| 50 | 0.05228 | −2.2% | 3 |
| 75 | 0.04907 | −8.2% | 3 |
| 100 | 0.04847 | **−9.3%** | 3 |
| 120 | 0.05332 | −0.2% | 2 |

(Số Hoàng: ck75 −12.2% tốt nhất; khác do mục 0.) Hình: `day6/output/fig_e2a_curve.png`.

Δ từng kịch bản (%):

| Kịch bản | 25 | 50 | 75 | 100 | 120 |
|---|---|---|---|---|---|
| b7 atlanta_8 | +1.6 | +1.4 | +0.8 | +1.8 | +2.1 |
| b7 denver_5 | +0.4 | +0.1 | +0.1 | +2.0 | +1.1 |
| b8 fairbanks_8 | +0.2 | −5.0 | −4.2 | −5.9 | −5.5 |
| b8 phoenix_4 | −20.1 | −1.6 | −13.2 | −24.6 | +3.2 |
| b8 singapore_7 | −10.9 | −3.3 | −19.4 | −1.1 | −0.9 |

- **Không có xu hướng cải thiện dần theo update**: đường cong răng cưa, update 120 (cuối) gần như = PID.
- Lợi chỉ đến từ Phoenix & Singapore và **nhảy mạnh giữa các checkpoint** (Phoenix −20 → −2 → −13 → −25 → +3%).
- Atlanta, Denver: residual luôn hơi **tệ hơn** PID (+0.1…+2%). Fairbanks: lợi ổn định −4…−6% từ update 50.

## 2. Độ bền theo seed (cùng checkpoint, đổi seed người đến/về)

| Seed | PID_best | ck75 | Δ ck75 | ck120 | Δ ck120 |
|---|---|---|---|---|---|
| mặc định | 0.05344 | 0.04907 | −8.2% | 0.05332 | −0.2% |
| 101 | 0.04848 | 0.04574 | −5.7% | 0.04903 | +1.1% |
| 202 | 0.05343 | 0.05824 | **+9.0%** | 0.05532 | +3.5% |

→ **ck75 đổi dấu theo seed** (−8.2% / −5.7% / +9.0%). Trung bình 3 seed ≈ −1.6%, độ lệch ~9 điểm %.
Mức "−12%" Hoàng báo là chọn checkpoint tốt nhất trên **một** seed của chính Val-Fast → bị lạc quan (winner's curse).

## 3. Residual sửa gì (ck75 so với PID, cùng kịch bản, seed mặc định)

| | Δ damper (0–1) | Δ reheat (0–1) | Δ reward/bước |
|---|---|---|---|
| Giờ có người | **−0.015** | **−0.007** | **+0.011** |
| Giờ trống | −0.001 | +0.003 | +0.000 |

Theo kịch bản: Phoenix (damper −0.016, reheat −0.009, reward +0.011), Singapore (−0.009, −0.006, +0.008) — residual
**giảm gió và giảm reheat lúc có người** ở vùng nóng → bớt năng lượng quạt/reheat thừa của PID. Đúng hướng vật lý (PID
cấp gió/reheat dư ở vùng nóng), nhưng ck120 lại đảo chiều (tăng damper/reheat ở Phoenix/Singapore) → actor chưa hội tụ.

## 4. Kết luận & đề xuất

1. E2a **chưa chứng minh được cải thiện thật**: đường cong không đơn điệu, đổi dấu theo seed, nhạy sai số số học.
2. Khi chọn checkpoint / so E2a–E2b phải **chấm nhiều seed (≥3)** và báo trung bình ± độ lệch, không chọn theo 1 seed.
3. Dùng **8640 bước** cho checkpoint cuối cùng (2016 bước = 1 tuần, quá ngắn với dao động hiện tại).
4. Gợi ý cho E2b (Hoàng): `.mean` / `target_kl` để ổn định cập nhật (clip_fraction 21%, approx_kl 0.017 khá cao);
   có thể giảm `delta_scale` hoặc thêm phạt |residual| để actor bớt nhảy.
5. Hướng residual "giảm gió + reheat lúc có người ở vùng nóng" là tín hiệu thật đáng giữ — có thể hiện thực bằng luật
   (PID) thay vì RL, như hướng sửa PID đã đề xuất cho Chiến.

Số liệu: `day6/output/{e2a_curve.csv, e2a_seed.csv, e2a_action_diff.csv, fig_e2a_curve.png}`.
