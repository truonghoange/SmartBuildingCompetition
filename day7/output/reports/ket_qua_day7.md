# Ngày 7 — Châu: kiểm chứng E2a nhiều seed trên Val-Full + soi toàn bộ hiệu chỉnh VAV (E2a vs E2b)

Đầu vào: GitHub `main` dd47bd2 (Hoàng) — checkpoint E2a (`.sum`/0.2), E2b (`.mean`/0.2, `.mean`/0.4); PID_best = Precondition60PID.
Code: `day7/code/day7_vav_probe.py`, `day7/code/e2a_residual_policy.py` (wrapper tái lập, khớp số Hoàng — xem Ngày 6).
Số liệu: `day7/output/data/{e2a_val_full_seeds.csv, probe_summary.csv, day7_probe.log}`.

## 1. E2a update 75 trên Val-Full (10 kịch bản × 8 640 bước), nhiều seed

| Seed | PID_best | E2a ck75 | Δ | Thắng |
|---|---|---|---|---|
| 42 (Hoàng) | 0.050382 | 0.048648 | −3.44% | 4/10 |
| 101 | 0.051003 | 0.049835 | −2.29% | 6/10 |
| 202 | 0.050466 | 0.049070 | −2.77% | 6/10 |
| **Trung bình** | | | **≈ −2.8%** | |

Δ từng kịch bản (%):

| Kịch bản | seed 101 | seed 202 |
|---|---|---|
| b7 atlanta_8 | +0.6 | +0.4 |
| b7 denver_5 | +1.5 | −0.9 |
| b7 fairbanks_7 | +0.4 | +0.4 |
| b7 phoenix_3 | +1.7 | +1.4 |
| b7 singapore_6 | −0.5 | −0.5 |
| b8 atlanta_1 | −0.2 | −0.1 |
| b8 denver_6 | −0.1 | −0.0 |
| b8 fairbanks_8 | −5.5 | −5.6 |
| b8 phoenix_4 | −5.1 | −9.6 |
| b8 singapore_7 | −3.4 | **+8.9** |

Kết luận:
- Ở 8 640 bước, lợi của E2a **ổn định hơn nhiều** so với Val-Fast 2 016 bước (Ngày 6: ck75 đổi dấu −8/−6/+9%):
  cả 3 seed đều −2.3…−3.4%. Con số −3.44% của Hoàng là hợp lý, hơi lạc quan (~0.6 điểm %).
- Lợi tập trung ở **tòa 8** (Fairbanks −5.5%, Phoenix −5…−10%); **tòa 7 hơi thua** (+0.4…+1.7%) → E2a học kiểu "tòa 8".
- Singapore b8 đổi dấu theo seed (−3.4% / +8.9%) — vẫn còn bất ổn ở vùng nóng.

## 2. Soi toàn bộ hiệu chỉnh VAV (5 kịch bản Val-Fast × 2 016 bước × mọi phòng)

Phân loại mỗi lần sửa |Δ| > 0.005 (Δ = lệnh sau residual − lệnh PID, sau khi chặn biên):

| Chỉ số (TB 5 kịch bản) | E2a ck75 (.sum/0.2) | E2b ck100 (.mean/0.2) | E2b ck25 (.mean/0.4) |
|---|---|---|---|
| **Reheat**: % phòng-bước có sửa | 42.6% | 92.9% | 93.3% |
| — độ sửa TB \|Δ\| | 0.01 | 0.19 | 0.20 |
| — % lần sửa khi AHU **tắt** (vô ích) | 68.9% | 68.0% | 67.0% |
| — phòng lệch dải: sửa **đúng** hướng | **100%** | 29.0% | 27.8% |
| — phòng lệch dải: sửa **sai** hướng | 0% | **71.0%** | **72.2%** |
| — trong dải: tăng reheat (tốn thêm) | 100% | 100% | 100% |
| — lệnh PID nằm sát biên ±1 | 88.9% | 90.0% | 90.2% |
| **Damper**: % phòng-bước có sửa | 29.8% | 88.9% | 39.8% |
| — độ sửa TB \|Δ\| | ~0.00 | 0.18 | 0.02 |
| — % lần sửa khi AHU tắt | 58.0% | 67.8% | 53.1% |
| — phòng lệch dải: đúng / sai | 57.9% / 42.1% | 93.9% / 6.1% | 46.8% / 53.2% |
| — trong dải: giảm gió (tiết kiệm) / tăng | **100% / 0%** | 0% / **100%** | 71.8% / 28.2% |
| — lệnh PID sát biên ±1 | 63.0% | 66.4% | 64.8% |

## 3. Xếp loại theo P5 (5A / 5B / 5C)

| | Kết luận | Bằng chứng |
|---|---|---|
| **E2a** | **5B là chính** (+ lợi nhỏ thật) | Lệnh PID sát biên 89% (reheat) / 63% (damper) → phần lớn hiệu chỉnh bị chặn; 2/3 lần sửa rơi vào lúc AHU tắt (vô ích); phần còn lại nhỏ (\|Δ\| ≈ 0.01) nhưng **đúng hướng** (reheat 100% đúng khi lệch dải; giảm gió khi trong dải = tiết kiệm). Val-Full ≈ −2.8% ổn định 3 seed. |
| **E2b** (.mean) | **5C** | Sửa mạnh (\|Δ\| ≈ 0.19) và **sai hướng 71–72%** với reheat khi phòng lệch dải; E2b/0.2 tăng gió 100% khi đã trong dải (tốn năng lượng) → Val-Fast kém PID 57–65% (Hoàng). |
| 5A | Không có | Trọng số đổi rõ (param_delta_norm 0.05–0.6, Hoàng). |

Khớp với nhận định của Hoàng (E2a: 5B một phần; E2b: 5C), nay có số liệu trên toàn bộ phòng-bước thay cho 25 ca.

## 4. Đề xuất

1. **Che hiệu chỉnh khi AHU tắt** (mask residual = 0 khi `supervisor_run_command` = 0): 58–69% lần sửa đang vô ích, chỉ làm nhiễu
   gradient PPO → học nhanh/ổn định hơn mà không đổi lệnh thực tế.
2. **Che kênh đã bão hòa** khi tính log-prob (hoặc chỉ cho residual tác động khi PID không ở biên) → giảm 5B.
3. Giữ E2a `.sum/0.2` làm ứng viên (Submission #3 public 0.07085 vs PID_best 0.07231 → −2.0%, khớp Val-Full ≈ −2.8%).
4. Nhắc lại bối cảnh: mọi bản PID/RL ~0.05–0.07 trên Val; nhánh vật lý v10.1 Dev 0.0093 (gấp ~6 lần tốt hơn).
