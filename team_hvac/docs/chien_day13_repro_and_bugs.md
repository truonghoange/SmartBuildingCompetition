# Day 13 — Kiểm thử tái lập độc lập, sổ tay lỗi và ghi nhận đóng góp

## 1. Kiểm thử tái lập độc lập trên máy Chiến

Đã sao chép riêng mã `team_hvac/`, các tệp khóa cuối và `starter-kit/` sang thư mục trống `output/day13_chien_clean_20261209_170221`, bỏ `PYTHONPATH` và chạy lại từ đầu trên máy Chiến (`Python 3.12.10`, `NumPy 2.0.2`, khác máy Hoàng dùng `Python 3.13.7`, `NumPy 2.2.6`):

- **4 bài kiểm tra cô lập đều qua (`returncode = 0`):** đường dẫn import nằm đúng trong bản sao, `10/10` unit test chạy xanh, mã băm SHA-256 khớp `g5_lock.json`.
- **Chấm mẫu `384` bước (`denver_5`, `seed = 42`):** đạt đúng **`0,008688616268311003`**, chênh lệch so với kết quả trên máy Hoàng là **`0,0`**.
- **Đối chiếu `Final_Submission.ipynb` (`384` bước):** sai số lệnh tối đa **`0,0`**, thời gian suy luận P95 đạt **`0,538 ms`/bước**.

[Script kiểm thử](../tools/day13_chien_clean_repro.py) · [Biên bản máy Chiến](../results/day13/chien_clean_repro.json) · [Biên bản máy Hoàng](../results/day13/clean_repro.json)

## 2. Sổ tay các lỗi kỹ thuật thực tế đã xử lý

- **Thiếu thư viện `nbformat` khi kiểm tra notebook trên máy thứ hai:** Môi trường `.venv` trên máy Chiến không cài `nbformat` nên script đọc `.ipynb` ban đầu báo `ModuleNotFoundError`. Đã sửa sang đọc cấu trúc `.ipynb` bằng thư viện chuẩn `json` của Python, giúp kiểm tra notebook không phụ thuộc gói ngoài.
- **Nguy cơ rò trạng thái `eco_temp_window` giữa các bước:** `Precondition60PID` đổi tạm dải tiết kiệm sang dải tiện nghi trước giờ làm 60 phút; đã bọc trong khối `try ... finally` và kiểm chứng `0` lần rò qua `51.840` bước gọi lệnh.
- **Giải mã số người và cập nhật trạng thái PID khi tắt ngoài giờ:** `num_occupants` trong observation đã bị chuẩn hóa nên phải đổi ngược theo `obs * (c + 1) + c` trong `ShutdownWhenEmptyPID`. Ngoài ra, gọi `super().get_action(obs)` trước khi trả lệnh tắt làm trạng thái bên trong PID vẫn cập nhật lúc hệ thống nghỉ.
- **Lệch một bước khi đối chiếu chuỗi log nhiệt độ và reward:** Logger ban đầu ghi nhiệt độ trước khi gọi `env.step`, nên khi ghép với reward sau bước phải căn lại đúng chỉ số thời gian.
- **So sánh lệch thang `clip_fraction` giữa `.sum` và `.mean`:** Chia tỷ số log xác suất cho số kênh làm khoảng clip trên toàn tòa rộng ra nhiều lần, nên nhóm phải ghi thêm `joint_clip_fraction` để so sánh công bằng.

## 3. Ghi nhận đóng góp và minh bạch

- **Phần việc trên nhánh `chien`:** Triển khai và chạy các biến thể PID `E1a–E1c` (`rule_pid.py`, `day4_pid.py`), tối ưu Optuna 25 trial `E1d`, phân tích bão hòa van VAV & ánh xạ AHU (Day 7), chạy thử đối chứng Pure PPO (Day 8), phân tích ca thành công/thất bại (Day 9), kiểm toán biên an toàn `8.640` bước (Day 10), thử nghiệm sàng lọc `E4_PID` (Day 11), soạn mục báo cáo tầng PID (Day 12) và kiểm thử tái lập trên máy thứ hai (Day 13).
- **Minh bạch giờ làm và công cụ:** Khung `6 giờ/ngày` trong kế hoạch là ngân sách dự kiến; nhóm không có sổ bấm giờ thực tế nên không điền số giờ ước chừng làm số đo thực. Quá trình viết script kiểm toán, chạy tự động và biên tập tài liệu có sử dụng AI hỗ trợ, mọi con số đều được chạy thật và đối chiếu trực tiếp với tệp CSV/JSON trong repo.
