# Audit 59570854 và một lượt Final Cloud RL

Mốc ban đầu là submission **59570854**, public **0.00916**. Điểm càng thấp càng tốt. Mã suy luận và actor được lấy từ notebook đã nộp, không lấy một bản controller đang sửa trên máy.

- Notebook SHA-256: `3ede2862eb7c7b04c96d73d2f08d118990f6dc208933b9f6751159e839ee1a6c`.
- Actor SHA-256: `de64bced63353ec1bca6375fdc15956bee51429221fad30feda43b94c477ced6`.
- Holdout: 10 × 8.640 bước; Stress: 7 × 2.880 bước. Mỗi kịch bản chạy bản đã nộp và đối chứng cùng mạng khi tắt weather, tổng 34 rollout / 213.120 bước.
- Các tòa Holdout từng được xem trong lịch sử. Lượt này khóa checkpoint trước khi đo; không dùng Holdout/Stress để tối ưu hoặc chọn ứng viên mới.

## Đọc kết quả

Khi đo xong, đọc [Critical_Loss_Autopsy.md](Critical_Loss_Autopsy.md), [paired_scores.csv](paired_scores.csv) và `audit_score_verification.json`. Biểu đồ là `loss_autopsy.png`. `audit_both.json` chứa số tổng hợp; thư mục `audit/` giữ summary và reward từng bước.

Stress là phép đo 10 ngày, không so trực tiếp điểm tuyệt đối của nó với Holdout 30 ngày hoặc public leaderboard.

Kết quả đã xác thực ngày 09/12/2026:

| Split | Loss bản 59570854 | Delta so với cùng ES tắt weather | FP room-steps | Max lệch K |
|---|---:|---:|---:|---:|
| Holdout-10 × 8.640 | 0.003422243 | +0.0378% | 0 | 0.583 |
| Stress-7 × 2.880 | 0.020849739 | -0.0215% | 19 | 4.414 |

Delta âm là tốt hơn. E+C chiếm 99,48% loss Holdout và 98,00% loss Stress. 91,45% phạt tiện nghi Stress nằm trong buổi sáng; có các đợt xấu sau bước 1.728, gồm phục hồi sau cuối tuần. 19 FP thuộc room_24 của building_1206/minneapolis_1 và xuất hiện ở cả hai bản.

## Code phục vụ việc gì

| File | Vai trò |
|---|---|
| `audit_weather.py` | Nạp mã nhúng đã khóa; `run_job()` đo một rollout, kiểm tra action và phân rã reward/room comfort. File được giữ nguyên để bảo toàn fingerprint. |
| `resume_audit.py` | Điểm chạy chính cho audit: dùng cache có fingerprint khớp, chạy phần còn lại rồi tổng hợp. |
| `complete_audit.py` | Cộng lại CSV reward, kiểm tra đủ bước/occupancy và tính metric độc lập; không cần bảng baseline của các kịch bản có sẵn. |
| `summarize_audit.py` | Tổng hợp loss theo thành phần, giai đoạn, OAT, phòng, thiết bị và các đợt tiện nghi xấu. |
| `joint_es_weather.py` | `WeatherActor` suy luận với ngưỡng học được; `payload()` ánh xạ 391 biến; `evaluate_one()` chạy CRN; `metrics()` tính objective và guard; `main()` chạy ES, chọn Dev, xác nhận Val. |
| `build_cloud.py` | Đóng gói mã và checkpoint vào một notebook riêng tư, khóa commit starter-kit và SHA từng file. Không push. |
| `finish_and_launch.py` | Kiểm tra audit/test/headroom và SHA notebook; ghi receipt trước khi push để ngăn chạy cloud lần hai. |
| `package_final.py` | Chỉ xuất notebook suy luận nếu ứng viên qua đủ gate Dev và Val; kiểm tra actor xuất ra khớp từng đầu ra và giữ nguyên physics/server. |
| `plot_autopsy.py` | Vẽ phân rã loss và delta weather cho hai horizon riêng biệt. |

Tiếp tục audit từ thư mục gốc dự án:

```powershell
./.venv/Scripts/python.exe -u temp/rl_v10_pro/final_weather_20261209/resume_audit.py
```

## Lượt cloud duy nhất

Tối ưu đồng thời **388 trọng số head + 3 tham số `t_lo_c`, `t_hi_c`, `factor`**, trong lúc weather được bật trên mọi rollout. Physics, encoder PPO và controller config giữ nguyên. Weather chỉ co phần hiệu chỉnh zone-margin của RL; không trực tiếp đặt toàn bộ biên tiện nghi.

Train trên sáu kịch bản Dev của building 1/2, đủ năm khí hậu. Tối đa sáu vòng ES, hai cặp antithetic/vòng, horizon 2.880, bốn worker. Ngân sách tìm kiếm tối đa sáu giờ, tổng mục tiêu 10,8 giờ; số vòng thực tế phụ thuộc hiệu năng.

Đánh giá tối đa hai center trên Dev-10. Yêu cầu mean loss giảm ít nhất 0,05%, không thêm false release, mỗi kịch bản không xấu quá 0,5%, maxDev không tăng quá 0,25 K. Một ứng viên được chọn trên Dev mới được xác nhận một lần trên Val-Full 10 × 8.640; gate tương tự. Không dùng Holdout/Stress trong trainer.

Trạng thái chạy thật nằm trong `cloud_launch.json`; file này chỉ xuất hiện khi có lần push. [Notebook Kaggle](https://www.kaggle.com/code/truonghoangeee/smart-buildings-final-weather-joint-es).

Đã push một lần lúc 23:16 ngày 09/12/2026 (Asia/Saigon), version **1**; đã xác nhận **RUNNING**. SHA notebook chạy: `b3626e88f9ede4f4d554d4a298a0708c4bdbe7917c9b1447a9506bb5ddac828c`. Đây là trạng thái tại thời điểm khởi chạy; chưa phải kết quả huấn luyện hoặc điểm Kaggle mới.

Output cloud chính: `summary.json`, `history.jsonl`, `dev_selection.json`, `val_full.json` nếu có xác nhận, và `verified_submission/` chỉ khi qua gate. Không có thao tác tự nộp bài cuộc thi. Nếu không có cải thiện được xác nhận, giữ submission 59570854.

Các smoke test trong `joint_smoke.json`, `pool_smoke.json`, `packager_smoke.json` chỉ kiểm tra triển khai; không phải bằng chứng tăng điểm.

## Kết quả train và yêu cầu submit thử ngày 10/12

Job train đã COMPLETE sau 5,35 giờ, thực hiện ba vòng ES. Center 3 tốt nhất trên sáu kịch bản train: loss giảm 0,04375%. Trên Dev-10, loss tăng 0,01266%, thêm 6 FP; vì vậy gate chọn **baseline**, không chạy Val-Full và không tự xuất bản nâng cấp.

Regression lớn nhất là building_train_1/singapore_8: loss +0,65463%, FP 0 → 6, maxDev 0,0887 → 1,4395 K. Đây là lý do không coi center 3 là cải thiện đã được xác nhận.

Theo yêu cầu mới của người dùng “submit thử”, center 3 được đóng gói riêng dưới nhãn thử nghiệm bằng `package_trial.py`; các gate nâng cấp trong `package_final.py` được giữ nguyên. Trọng số được đối chiếu fingerprint với Dev và kiểm tra parity 768 bước cold/hot. Ngưỡng học được: 4,3571°C–8,6524°C, factor 0,620968.

[Notebook inference thử nghiệm](https://www.kaggle.com/code/truonghoangeee/smart-buildings-v10-joint-weather-es-trial), version 1. Trạng thái/điểm nộp thật nằm trong `kaggle_submission_trial/submission_record.json`. `publish_trial.py` ghi receipt trước mỗi thao tác ghi để tránh push/submit trùng.
