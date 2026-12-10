# v07 & v07c — Differential-RLS Smith Predictor, Đồng hồ `t+5m` & Tích lạnh sàn

- **Mã nguồn:** [controller_v7.py](controller_v7.py) | [controller_v7c.py](controller_v7c.py)
- **5 nút cổ chai của v06b được phá giải ở v07/v07c:**
  1. **Differential-RLS không bị kẹp trôi:** v06b kẹp `drift` ở `[-1.2, +1.2] K/step` trong khi mùa đông tụt tới `-3.5..-5.0 K/step` → làm `G_eff` ước lượng vọt gấp `2.1×` và gây dao động răng cưa `6.8 K`. v07 lấy **sai phân liên tiếp** để triệt tiêu tải nền khi nhận dạng `G_cap`, đồng thời mở rộng dải `drift`.
  2. **Khớp đồng hồ chấm điểm `t + 5 phút`:** Simulator cộng `+5 phút` trước khi chấm phạt ở `env.step()`! Vì thế quan sát lúc `05:55` sẽ bị chấm tiện nghi cho ca `06:00` → v07 căn lệch pha này, xóa đỉnh phạt `06:00` trên mọi khí hậu.
  3. **Diurnal Thermal Battery (v07c):** Ở khí hậu nóng chênh lệch ngày-đêm lớn (Phoenix), tranh thủ làm mát khối bê tông sàn (`slab`, hằng số thời gian ~4h) lúc sáng sớm (`06:00–11:55`) khi điện `18¢` & trời mát hơn `6–18 K`, giúp lướt qua đỉnh `45°C` buổi chiều (`20¢`).
  4. **Pre-heat riêng cho từng AHU có phòng góc lớn (`v07c`):** Chỉ đánh thức sớm AHU phục vụ phòng lớn chậm nóng.
- **Kết quả:** All-30 chính thức `(8.640) = 0.007052` (Dev `0.009901`, Val `0.007347`, Holdout `0.003908`), **Kaggle Public LB = `0.01001` (`59060884`)**.
