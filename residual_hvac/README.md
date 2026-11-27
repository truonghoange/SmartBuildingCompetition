# Optuna và Residual PPO cho Smart Buildings

Bộ điều khiển nền kế thừa PID Water Reset từ starter kit. Optuna chọn sáu tham số PID, damper, reheat và nhiệt độ nước. PPO dùng 14 đặc trưng cho mỗi zone, chia sẻ trọng số actor giữa các zone và lấy trung bình biểu diễn zone cho critic. PPO hiệu chỉnh hai lệnh VAV là damper và van reheat, còn bộ điều khiển nền phát lệnh AHU và hệ nước nóng.

Pure PPO là đối chứng điều khiển toàn bộ không gian hành động. Actor dùng 12 đặc trưng, bỏ hai lệnh PID khỏi đầu vào. Mỗi zone phát lệnh cho VAV của mình và góp phiếu cho AHU và hệ nước nóng. Lệnh liên tục dùng Gaussian và tanh, lệnh bật/tắt dùng Bernoulli.

## Chạy local

Dùng Python đã cài các phụ thuộc của starter kit, PyTorch, Optuna và nbformat. Các lệnh dưới đây chạy từ thư mục gốc dự án.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m residual_hvac.experiment tune --steps 864 --trials 12 --output runs/reproduce/optuna.json
& $py -m residual_hvac.train --params runs/reproduce/optuna.json --delta-scale 2 --output runs/reproduce/residual_e2_s42
& $py -m residual_hvac.train --mode pure --output runs/reproduce/pure_s42
& $py -m residual_hvac.experiment evaluate --params runs/reproduce/optuna.json --actors runs/reproduce/pure_s42/pure_s42.json runs/reproduce/residual_e2_s42/residual_e2_s42.json --components --output runs/reproduce/validation.json
& $py -m residual_hvac.notebook --actor runs/reproduce/residual_e2_s42/residual_e2_s42.json --output runs/reproduce/kaggle_submission.ipynb
```

Huấn luyện mặc định luân phiên giữa `building_train_1/fairbanks_1` và `building_train_2/phoenix_6`. Đánh giá mặc định giữ riêng `building_train_7/denver_5` và `building_train_8/atlanta_1`, với 8.640 bước mỗi kịch bản. Dùng `--scenarios` để chạy trên tập khác. Các kịch bản trong starter kit bắt đầu vào Chủ nhật. Đợt chạy nhanh 576 bước bao gồm một ngày làm việc và dùng để sàng lọc. Điểm là trị tuyệt đối của reward trung bình mỗi bước, càng thấp càng tốt.

Để chạy ablation, thay `--delta-scale` lần lượt bằng `0.5`, `1`, `2` và `4`, rồi lặp theo các `--seed` riêng. Giữ nguyên cấu hình train và bộ kịch bản đánh giá để so sánh các lượt.

## Nộp Kaggle

Nhập notebook tạo ở trên vào một Kaggle Notebook thuộc Smart Buildings Competition. Gắn dữ liệu cuộc thi, tắt Internet và dùng **Save Version → Save & Run All**. Notebook mang sẵn code và trọng số suy luận. Gateway của cuộc thi quản lý simulator, vòng lặp chấm và kết quả. Sau khi notebook hoàn tất, dùng **Submit to Competition** để hệ thống chấm và hiện điểm public.
