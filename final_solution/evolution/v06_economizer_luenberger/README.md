# v06 & v06b — Economizer theo tổng công suất (Watt) & Luenberger Smith Predictor

- **Mã nguồn:** [controller_v6.py](controller_v6.py) | [controller_v6b.py](controller_v6b.py)
- **Đột phá v06:**
  - Chọn tỷ lệ gió hồi (`recirc`) & `SAT` bằng cách tính **tổng công suất thực `P_fan + P_chiller` (Watt)**, tránh sai lầm "mở full gió ngoài cho mát nhưng điện quạt cấp + quạt thải vượt tiền điện chiller" (`_choose_cooling_sat_and_recirc()`).
  - Bổ sung sàn bảo vệ chống đóng băng khối nhiệt (`OAT < 260 K`) trước ngày làm việc.
- **Đột phá v06b (Luenberger Smith Predictor):**
  - Sửa lỗi *predictor hallucination*: phòng lớn giáp ngoài khiến dự báo 1 bước cao hơn thực tế `2–4 K`, làm bộ điều khiển tưởng phòng đã ấm và giữ quạt ở `200 Pa` trong khi phòng đang lạnh `289 K`.
  - Công thức phản hồi Luenberger `e_pred = obs(t) - T_hat(t-1)` triệt tiêu hiện tượng kẹt nhiệt mà không gây dao động.
- **Kết quả:** `Dev-5+Val-5 (2.016) = 0.013502`, All-30 chính thức `(8.640) = 0.008474`, **Kaggle Public LB đầu tiên nhóm v6b = `0.01158` (`59035079`)**.
