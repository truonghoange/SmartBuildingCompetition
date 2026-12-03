# Ngày 4 — Châu: phần chuẩn bị (trước khi có E1b/E1c của Chiến)

*02/12/2026. Chưa có input E1b/E1c → làm trước: công cụ chấm buổi sáng/cuối tuần, baseline 4.032 bước, CP bộ 2 cho baseline, nháp mục 3.1.*

## 0. Trạng thái

| Việc Ngày 4 của Châu | Trạng thái |
|---|---|
| Công cụ chỉ số sáng/đêm/cuối tuần (`day4_morning_metrics.py`) | ✅ chạy trên mọi log có sẵn (Dev 8640, Val-Fast 2016, Val-Full 4032/8640) |
| Baseline 4.032 bước (2 tuần) trên `b8/fairbanks_8` (lạnh) + `b8/phoenix_4` (nóng), có log từng phòng | ✅ `pid_water`, `fixed_setpoint`, `E1a_no_setback` |
| Script CP bộ 2 (`day4_critical_points_morning.py`) + hình cho baseline | ✅ chỉ cần thêm tên E1b/E1c vào `--policies` |
| Nháp mục 3.1 (Setup & Metric) | ✅ `bao_cao_3_1_setup_metric.md` |
| Chấm E1b/E1c trên Val-Fast + 4.032 bước, CP bộ 2 "sau" | ⏳ chờ code của Chiến |

## 1. Tiềm năng tối đa của E1b/E1c (trần lợi ích, Dev 8640, `pid_water`)

Tính bằng tỉ lệ tổn thất của `pid_water` nằm trong mỗi khung giờ. Đây là **trần**: luật hoàn hảo xóa hết tổn thất khung đó mà không tốn thêm gì.

| Khung | Dev (10 kịch bản) | Ghi chú |
|---|---|---|
| Comfort 06–08h ngày làm việc (→ E1b pre-conditioning) | **9,1%** tổng tổn thất | 2 giờ đầu = 15,4% thời lượng ca; tỉ trọng thực 13–20% → buổi sáng **chỉ hơi tệ hơn trung bình**, trừ Fairbanks/Denver b2 (~20%) |
| E+C đêm ngày thường (→ E1c tắt đêm) | 5,6% | chủ yếu `b1/fairbanks_1` (10,8%), các kịch bản khác ≤ 2,5% |
| E+C cuối tuần/lễ (→ E1c tắt cuối tuần) | 8,4% | chủ yếu `b1/fairbanks_1` (16,6%), Fairbanks b2 5,7%, khí hậu khác ≤ 3,5% |

- **Sáng thứ Hai KHÔNG tệ hơn sáng ngày thường** trên Dev (tỉ lệ 0,74 lần). Trên Val-Full là 1,13 lần, và chỉ rõ ở `b8/fairbanks_8` (7,0 so với 4,8 mỗi sáng).
  - → Nỗi lo "tắt cuối tuần làm hỏng sáng thứ Hai" chủ yếu đúng với **khí hậu lạnh**, nên kiểm tra 4.032 bước ở Fairbanks là đúng chỗ.
- Ngưỡng G3/P1 trong kế hoạch là "bác bỏ nếu LB không giảm > 3%".
  - E1b có trần ~9%, nên có thể vượt ngưỡng.
  - E1c tắt đêm có trần ~1–3% ở mọi khí hậu trừ Fairbanks → **nên làm E1c chỉ khi trời lạnh**, hoặc chấp nhận rằng nó gần như chỉ có tác dụng ở Fairbanks.

## 2. Critical Points bộ 2 — baseline (Val-Full 4.032, sáng thứ Hai tuần 2 và giữa tuần)

Hình: `critical_points/fig_day4_cp2_fairbanks_8.png`, `fig_day4_cp2_phoenix_4.png`; số liệu `day4_cp2_metrics.csv`.

**Fairbanks b8 (lạnh):**
- `pid_water` thả phòng nguội về sát đáy dải eco (~15–16°C).
- 06:00 dải nhảy lên 20,9°C → nhiệt độ TB 14,7°C. Mất **~1 giờ** để lên tới dải (tốc độ gia nhiệt TB ~6 K/h), sau đó dao động 17–21°C tới 9h.
- Sáng thứ Hai, 80% phòng lệch > 1 K trong 06–09h, tổn thất comfort 11,6 (giữa tuần 5,9).
- `fixed_setpoint` giữ 21–22°C cả đêm: buổi sáng gần sạch (1,8), nhưng E+C đêm ngày thường gấp ~5 lần (66 so với 12) và cuối tuần cao hơn 28%. LB 2 tuần vẫn thấp hơn (0,075 so với 0,101).
- → **E1b có đất diễn rõ ở đây**: bật sưởi sớm ~60–90 phút trước 06:00 (theo `comfort_mode_soon`). Chiến cần đo tốc độ gia nhiệt trên Dev để chọn thời điểm bật.

**Phoenix b8 (nóng):**
- Vấn đề **không nằm ở giao ca**. Nhiệt độ TB cả tòa dao động răng cưa ±3–4 K với chu kỳ ~20 phút **suốt cả ngày**, khớp với AHU bật/tắt liên tục.
- Đây là "hunting" (dao động bật/tắt) đã thấy ở Ngày 3. Buổi sáng chỉ chiếm 12% comfort ca.
- → Pre-conditioning ít tác dụng ở Phoenix. Luật nên ưu tiên là **chống hunting**: AHU bật tối thiểu N phút, có trễ (hysteresis) — ưu tiên 3/3b trong `tong_hop_insight.md`.
- Đây là 1 kịch bản Val, chỉ dùng để chẩn đoán; thời gian bật tối thiểu cụ thể phải chọn trên Dev.

## 3. Cách chấm E1b/E1c khi Chiến gửi (mỗi biến thể ~10 phút máy)

```bash
python day3_ablation.py --name E1b_xxx --policy-file rule_pid.py --class X --params e1b_xxx.json --split val_fast
python day3_ablation.py --name E1b_xxx ... --split val_full --only building_train_8/fairbanks_8 building_train_8/phoenix_4 \
       --steps 4032 --save-zones
python day4_morning_metrics.py                               # cột sáng / thứ Hai / đêm / cuối tuần + so với pid_water
python day4_critical_points_morning.py --policies pid_water fixed_setpoint E1b_xxx E1c_xxx
python day3_ablation.py --name E1b_xxx ... --split val_full  # ứng viên → 8640, quyết định
```

Tiêu chí bổ sung cho E1b/E1c, ngoài luật ablation chung:
- E1c không được làm `mon_morn_per_day` tăng > 20% so với `pid_water` ở Fairbanks.
- Lợi E+C đêm/cuối tuần phải lớn hơn phần tổn thất comfort tăng thêm buổi sáng.
- E1b phải giảm `morn_comfort_loss`, và giá phải trả `preheat_ec_loss` (03–06h) phải nhỏ hơn phần comfort giảm được.
