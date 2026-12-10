# v01 — Bộ điều khiển vật lý sơ khởi (`PhysicsOptimalPolicy`)

- **Mã nguồn:** [controller.py](controller.py)
- **Vấn đề nền (`pid_water` BTC):** PID tuyến tính chỉ nhìn nhiệt độ trung bình, bỏ qua ngưỡng band, lịch nghỉ lễ và vận hành ban đêm tốn kém (`Dev-5, 2.016 bước = 0.116490`, Public LB `0.07414`).
- **Ý tưởng v01:** Xây bộ điều khiển đảo phương trình vật lý đầu tiên: đọc metadata tòa nhà, dự báo nhiệt độ 1 bước, ước lượng công suất nhiệt (Watt) cần bù và chuyển ngược sang lệnh AHU/VAV chuẩn hóa `[-1, 1]`.
- **Hàm đáng đọc:** `get_action()`.
- **Kết quả & bài học (Negative Result quan trọng):**
  - `Dev-5 (2.016 bước) = 0.170406` (kém hơn PID gốc `0.116490`!).
  - Dù giảm `UnoccE+C` ban đêm (`0.0109` vs `0.0248`), nhưng sai số mô hình nhiệt & lệch pha trễ quan sát 1 bước làm `OccComfort` (`0.0667`) và `OccE+C` (`0.0928`) nổ nặng ban ngày.
  - Chính kết quả âm này thúc đẩy bước nhảy `v02` (Backward Euler + nhận dạng nhiệt trực tuyến).
