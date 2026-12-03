# Đối chiếu Kaggle

- [Ảnh Leaderboard ngày 26/11/2026](2026-11-26-leaderboard-team-0.06144.png) xác nhận đội `truonghoangeee` có điểm `0.06144` và hạng 419 tại thời điểm chụp.
- [Ảnh Submissions ngày 27/11/2026](2026-11-27-submissions.png) xác nhận `notebook8270ea0ca7 - Version 1` đạt Public Score `0.06144`.
- Kế hoạch ghi mốc Top 150 ngày 26/11/2026 là `0.00981`. Cần bổ sung ảnh gốc của mốc này.

## Kiểm tra policy của Version 1

Liên kết trong tab Submissions mở notebook có tên hiển thị `testrankingv1`. Đã tải đúng Version 1 và đối chiếu nội dung cả 6 cell với [notebook tiền trạm trong repo](../../../runs/cam_nang_v1/Hoang_Submission_v1.ipynb). [Phiên bản Kaggle](https://www.kaggle.com/code/truonghoangeee/testrankingv1?scriptVersionId=373982990)

`Policy` của notebook gọi `CamNangResidualController`. Bộ điều khiển dùng `PIDWaterResetPolicy` với tham số đã chỉnh bằng Optuna, rồi cộng hiệu chỉnh của Residual PPO vào action với `delta_scale = 0.2`. Điểm `0.06144` là kết quả tiền trạm. Baseline chính thức sẽ lấy từ lượt nộp notebook sạch chạy `PIDWaterResetPolicy` gốc vào Ngày 2.
