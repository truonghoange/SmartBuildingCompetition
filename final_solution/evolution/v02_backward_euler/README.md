# v02 — Đảo mô hình Backward Euler & Nhận dạng độ cứng nhiệt online (`PhysicsOptimalPolicyV2`)

- **Mã nguồn:** [controller.py](controller.py)
- **Giả thuyết sau thất bại của v01:** v01 tính chưa đúng quan hệ giữa công suất nhiệt cấp vào phòng và biến thiên nhiệt độ qua các bức tường/sàn có hằng số thời gian khác nhau giữa các phòng.
- **Cơ chế mới:**
  - Dùng phép đảo Backward Euler ổn định theo bước thời gian 300s (`STEP_SEC`).
  - Bổ sung ước lượng trực tuyến đặc tính nhiệt từng phòng `G_eff` (`_update_online_model()`).
- **Kết quả:** `Dev-5 (2.016 bước) = 0.038186` — **giảm 4.46× tổn thất** so với v01 (`0.170406`), vượt xa PID BTC (`0.116490`).
- **Giới hạn còn lại:** Chưa bù độ trễ 1 bước giữa `action` và `obs`, và mùa đông quạt chạy mạnh hút thêm gió lạnh ngoài trời khi cuộn reheat VAV đã chạm trần `35°C`.
