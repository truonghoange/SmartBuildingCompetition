# v04 & v05 — Hai nhánh thử nghiệm xử lý sai lệch kéo dài (Ablation)

- **Mã nguồn:** [controller_v4.py](controller_v4.py) | [controller_v5.py](controller_v5.py)
- **Vấn đề cần giải:** Trên nền v03, các phòng góc lớn giáp tường ngoài (như `room_25` ở Fairbanks & Phoenix) vẫn bị *steady-state droop* (lệch nhiệt kéo dài do mất nhiệt ra vách/nền chậm).
- **Hai hướng thử độc lập trên nền v03:**
  - **v04 (`PhysicsOptimalPolicyV4`):** Bổ sung bộ quan sát nhiễu nhiệt `Q_dist` (Watt) cộng thẳng vào dự báo Smith Predictor + thử đệm sáng `06:00` & thả trôi cuối ngày (`Dev-5 + Val-5 = 0.016080`).
  - **v05 (`PhysicsOptimalPolicyV5`):** Thay `Q_dist` bằng bộ tích phân vi phạm có giới hạn `I_viol` (chỉ tích lũy khi lệch khỏi band, tự suy giảm khi vào trong band để tránh dao động) (`Dev-5 + Val-5 = 0.015277`).
- **Bài học thiết kế:** Không phải mọi thay đổi đều gộp nối tiếp máy móc; nhiều ý tưởng ở v04 làm tăng dao động khi chưa kiểm soát đúng vòng phản hồi, từ đó dẫn đến thiết kế phản hồi sai số Luenberger sạch ở v06b.
