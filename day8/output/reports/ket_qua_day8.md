# Ngày 8 — Châu: Val-Full nhánh VAV Residual + 2 biểu đồ cốt lõi cho báo cáo

Code: `day8/code/day8_figures.py` (chạy từ gốc dự án, không cần server). Dữ liệu và hình trong `day8/output/`.
Nguồn: log train E2a/E2b (Hoàng, `training.json`), Val-Fast theo update (Hoàng, `day7/comparison.json`),
Val-Full seed 42 (Hoàng, `day9/comparison.json`), Val-Full seed 101/202 (Châu, Ngày 7), `pid_water` Val-Full (Châu, Ngày 5).

## 1. Câu trả lời DoD: VAV Residual có vượt PID_best trên Val-Full không?

**Có — E2a update 75 vượt PID_best ≈ 2.8%, ổn định qua 3 seed.**

| Policy | Val-Full (TB 10 kịch bản, 8 640 bước) | vs PID_best | Seed |
|---|---|---|---|
| PID_v0 (`pid_water`) | 0.05907 | +16.7% | 42 |
| PID_best (Precondition60) | 0.05062 (0.05038–0.05100) | — | 42/101/202 |
| **Residual PPO E2a ck75** (.sum/0.2) | **0.04918** (0.04865–0.04984) | **−2.8%** | 42/101/202 |
| E2c (AHU + VAV) ck25 | 0.05020 | −0.8% (so PID_best seed 42: −0.35%) | 42 |

Chênh lệch theo từng seed (cặp cùng seed): −3.44% / −2.29% / −2.77%. Public LB khớp hướng: Submission #3 (E2a) 0.07085
vs Submission #2 (PID_best) 0.07231 → −2.0%.

## 2. Theo khí hậu (Hình 2 — `fig2_val_full_by_climate.png`, TB tòa 7 + 8)

| Khí hậu | PID_v0 | PID_best | E2a (TB 3 seed) | E2c |
|---|---|---|---|---|
| Atlanta | 0.03856 | 0.03796 | 0.03811 | 0.03865 |
| Denver | 0.02817 | 0.02781 | 0.02790 | 0.02824 |
| Fairbanks | 0.08239 | 0.08066 | 0.07807 | **0.07785** |
| Phoenix | 0.09785 | 0.07952 | **0.07475** | 0.07893 |
| Singapore | 0.04838 | 0.02713 | 0.02709 | 0.02736 |

- PID_best so với PID_v0: lợi lớn ở **Singapore (−44%)** và **Phoenix (−19%)** nhờ sưởi/làm mát sớm 60 phút.
- E2a thêm lợi ở **Phoenix (−6%)** và **Fairbanks (−3%)**; Atlanta/Denver/Singapore ≈ PID_best (±0.4%).
- E2c ngang E2a ở Fairbanks nhưng mất phần lợi ở Phoenix → tổng kém E2a.
- Thanh lỗi Phoenix rộng (0.071–0.080 với E2a) → biến thiên theo seed lớn nhất ở vùng nóng.

## 3. Đường cong học (Hình 1 — `fig1_learning_curves.png`)

| Run | Val-Fast tốt nhất (update) | Δ vs PID_best | joint_clip_fraction | effective_action_diff |
|---|---|---|---|---|
| E2a .sum/0.2 | 0.04694 (75) | −12.2% (1 seed; Ngày 6: 3 seed TB ≈ −1.6%) | 0.10–0.42 | ≈ 0.034–0.040, phẳng |
| E2b .mean/0.2 | không update nào tốt hơn PID | +65…+74% | 0.84–1.00 | tăng 0.03 → 0.19 |
| E2b .mean/0.4 | không update nào tốt hơn PID | +57…+72% | 0.82–0.99 | tăng 0.06 → 0.24 |

- E2a: clip vừa phải (< ngưỡng 0.4 phần lớn thời gian), `effective_action_diff` nhỏ và phẳng → hiệu chỉnh nhẹ, bị chặn biên nhiều (5B).
- E2b: clip trên tỷ số chung gần 100%, hiệu chỉnh tăng liên tục vượt ngưỡng 0.05 trong khi Val-Fast xấu đi ngay từ update 25 → 5C.
- Val-Fast của E2a không đơn điệu theo update (răng cưa) → chọn checkpoint trên Val-Fast 1 seed lạc quan; Val-Full 3 seed cho mức thật ≈ −2.8%.

## 4. Lưu ý về mốc `pid_water`

`day9/comparison.json` của Hoàng ghi `pid_water` = 0.05555 = giá trị **`baseline_returns.json` (BTC gửi kèm)**, không chạy cùng bộ chấm.
Chạy cùng bộ chấm với PID_best (Ngày 5), `pid_water` = **0.05907** (khác nhiều ở fairbanks_8: 0.1114 vs 0.0772; singapore_7: 0.0620 vs 0.0541).
PID_best hai bên khớp từng chữ số → bảng trên dùng `pid_water` cùng bộ chấm. Nếu dùng số BTC, PID_best chỉ còn −8.9% so với PID_v0 và
**thua PID_v0 ở Fairbanks** — kết luận sai do so khác nguồn. Cần thống nhất mốc này trong báo cáo cuối.

## 5. Bàn giao

- Kết quả Val-Full nhánh VAV Residual (bảng mục 1–2) → cả nhóm.
- Hình: `fig1_learning_curves.png`, `fig2_val_full_by_climate.png`; số liệu: `fig1_learning_curves.csv`, `fig2_val_full_by_climate.csv`, `fig2_val_full_long.csv`.
