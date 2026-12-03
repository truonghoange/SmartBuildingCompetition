# Nhật ký nhóm HVAC

## Ngày 1

- Khung `team_hvac/` dùng cho mã chính thức của nhóm. Các thư mục `cam_nang_v1/` và `residual_hvac/` lưu kết quả tiền trạm để đối chiếu.
- Sổ theo dõi các lượt nộp ở [kaggle_submissions.csv](kaggle_submissions.csv). Ảnh đối chiếu và tình trạng xác minh phiên bản ở [leaderboard_snaps/README.md](leaderboard_snaps/README.md).

### Benchmark simulator của Hoàng

Lượt kiểm tra tuần tự chạy đủ 120 bước trên từng kịch bản.

| Kịch bản | Số phòng | Khởi tạo (giây) | ms/bước |
| --- | ---: | ---: | ---: |
| `building_train_8/phoenix_4` | 30 | 6,381 | 74,17 |
| `building_train_1/fairbanks_1` | 39 | 9,637 | 143,72 |
| `building_train_2/phoenix_6` | 85 | 13,392 | 326,09 |

Lượt so sánh worker dùng cùng 9 job cho mỗi cấu hình, gồm 3 kịch bản × 3 lần lặp × 120 bước. Giờ máy đo theo thời gian thực từ lúc mở pool đến khi cả lô xong. [Script benchmark](../tools/benchmark_hw.py)

| Worker | Số bước | Thời gian cả lô (giây) | Bước/giây |
| ---: | ---: | ---: | ---: |
| 1 | 1.080 | 287,0 | 3,76 |
| 4 | 1.080 | 136,6 | 7,91 |
| 8 | 1.080 | 122,6 | 8,81 |

Trên máy Hoàng, 8 worker hoàn thành nhanh nhất, giảm 14,0 giây (10,2%) so với 4 worker. Dùng 8 worker làm cấu hình ban đầu cho các lô mô phỏng tương tự trên máy này.

### Notebook baseline PID gốc

Codex hỗ trợ đóng gói mã PID từ starter kit và viết phần kiểm tra local trong [Baseline_PIDWater.ipynb](../Baseline_PIDWater.ipynb). Notebook dùng `PIDWaterResetPolicy` với tham số mặc định. Đã chạy các cell trong môi trường Python của dự án trên Fairbanks (tòa 1) và Phoenix (tòa 2), mỗi kịch bản 32 bước. Ở cả 64 bước, hai mảng action liên tục và rời rạc khớp chính xác với lớp PID gốc.

## Ngày 2 — Hoàng

- Notebook `baseline_PIDWater` Version 1 đã được Kaggle chấm **0.07414 Public Score**. Mã lượt nộp là `59109838`. [Sổ theo dõi](kaggle_submissions.csv) · [Notebook trên Kaggle](https://www.kaggle.com/code/truonghoangeee/baseline-pidwater)
- [ZoneFeatureExtractor](../rl/features.py) lấy các chỉ số cảm biến nhiệt độ phòng từ metadata, đổi giá trị chuẩn hóa về Kelvin và trả một cột nhiệt độ theo thứ tự phòng. Hoàng đã lưu phần triển khai theo ví dụ Codex gợi ý. Codex chạy kiểm tra đối chiếu với hàm đổi Kelvin của PID gốc trong môi trường local.

| Kịch bản | Shape ở cả 17 observation | 3 phòng đầu sau reset (K) | 3 phòng đầu sau 16 bước (K) |
| --- | --- | --- | --- |
| `building_train_1/fairbanks_1` | `(39, 1)` | 294.0, 294.0, 294.0 | 293.7321, 294.0669, 293.8788 |
| `building_train_8/phoenix_4` | `(30, 1)` | 294.0, 294.0, 294.0 | 294.6232, 294.2630, 294.3144 |

Kiểm tra từ observation lúc reset đến observation sau 16 bước điều khiển PID. Chỉ số khớp với tên cảm biến trong metadata và mỗi hàng có giá trị hữu hạn. Sai lệch tuyệt đối lớn nhất khi so từng phòng với PID gốc khoảng `2.98e-8 K` ở cả hai tòa. Hai đầu việc của Hoàng trong Ngày 2 đã hoàn tất.

## Ngày 3 — Hoàng

- Codex hỗ trợ triển khai [ResidualEnvWrapper](../rl/wrapper.py) và [bộ kiểm tra](../tests/test_residual_wrapper.py). Wrapper trả đặc trưng từng phòng từ `ZoneFeatureExtractor` và nhận ma trận residual `(số phòng, 2)` với hai cột damper và reheat. Nó ghép hiệu chỉnh vào đúng kênh VAV của lệnh từ `base_controller.get_action(obs)` và chặn lệnh đã hiệu chỉnh trong `[-1, 1]`.
- Trên Fairbanks (39 phòng) và Phoenix (30 phòng), hai trường hợp `delta_scale = 0` và residual toàn 0 đều khớp từng giá trị action liên tục, action rời rạc và reward của PID gốc trong **64 bước mỗi trường hợp**, với dung sai reward `1e-7`. Test tổng hợp kiểm tra chặn cả hai biên, ánh xạ theo thứ tự cảm biến và xử lý thiết bị thiếu kênh reheat.
- Kiểm tra nhanh với residual khác 0 trên Fairbanks. Simulator nhận lệnh hợp lệ, cả **78 kênh VAV** thay đổi và các kênh khác giữ giá trị từ bộ điều khiển nền.

Lệnh chạy bộ kiểm tra từ gốc repo.

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s team_hvac/tests -p test_residual_wrapper.py -v
```

## Ngày 4 — Hoàng

- Codex triển khai mạng `PerZoneActorCritic`, vòng cập nhật PPO + GAE và phần ghi năm chỉ số P5. Cả **6 test Ngày 3–4** đều qua, gồm kiểm tra hoán vị phòng và batch trộn 30, 39, 85 phòng.
- Chạy kiểm tra **4 update, 1.024 bước** trên CPU local trong **95,95 giây**, dùng PID gốc làm nền ở Fairbanks và Phoenix. Bốn update có trọng số thay đổi và lệnh VAV thay đổi sau khi chặn biên. [Báo cáo kết quả và hướng dẫn đọc code](bao_cao_ngay_4_ppo.md)

## Ngày 5 — Hoàng

- Hai lượt chẩn đoán `.sum` và `.mean` đã chạy đủ 20 update, cùng seed 42, 64 bước mỗi tòa mỗi update, tổng 2.560 bước mỗi lượt trên Fairbanks và Phoenix. PID nền là `pid_water` gốc. Kiểm tra trên 432 bước mỗi kịch bản cho sai số NumPy/PyTorch lớn nhất `2,09e-7`, đạt ngưỡng `1e-6`. [Điểm và sai số](../results/day5_ppo/evaluation.json)
- Điểm Dev trung bình trên 432 bước là `0,056640` cho PID gốc, `0,062231` cho `.sum` và `0,057233` cho `.mean`, thấp hơn là tốt hơn. Cả hai actor cải thiện ở Fairbanks và mất điểm ở Phoenix. Hai kịch bản này cũng được dùng để train nên kết quả chỉ mô tả lượt chẩn đoán.
- `.sum` có `clip_fraction` trung bình `21,8%`. `.mean` là `0%` theo tỷ số đã chia số kênh điều khiển, nhưng là `57,5%` khi tính lại trên tỷ số chung, so với `21,8%` của `.sum`. Cần giữ `joint_clip_fraction` và `joint_approx_kl` cạnh các chỉ số của từng objective khi so sánh. [Log `.sum`](../results/day5_ppo/sum/training.json) · [Log `.mean`](../results/day5_ppo/mean/training.json)

## Chuẩn bị ngày 6–8

- [Lệnh chạy E2](../rl/run_e2.py) dùng `dev_fast`, `val_fast` và `val_full` theo [tệp chia tập](../../day3/input/splits.json). Lệnh `train` nhận cấu hình PID, `.sum` hoặc `.mean`, và `delta_scale` `0.2` hoặc `0.4`. Mặc định xuất checkpoint ở update 0, mỗi 25 update và ở update cuối. Lệnh `score --checkpoints` đọc lại PID và `delta_scale` của lượt train để chấm PID nền và từng actor NumPy trên cùng kịch bản.
- Ứng viên [Optuna E1d](../../results/e1d_dev/pid_optuna_candidate.json) đã có 25 trials. Cần kết quả `Val-Full` và xác nhận của nhóm ở G2 trước khi gọi một cấu hình là `PID_best`. Lượt thử E2 dùng ứng viên này làm PID tạm để kiểm tra việc lưu và đọc checkpoint.
- Ba lượt thử `.sum/0.2`, `.mean/0.2` và `.mean/0.4` đều hoàn thành 2 update trên 5 kịch bản Dev, lưu checkpoint 0, 1 và 2. Mỗi lượt có 160 bước tổng cộng, chủ yếu kiểm tra luồng train vì reward bằng 0 trong đoạn đầu. Đã đọc và chấm cả ba checkpoint của `.sum/0.2` cùng PID nền trong 384 bước ở Denver thuộc `Val-Fast`. [Kết quả chấm thử](../results/e2_pilot/checkpoint_score/scores.json)
- Trên `building_train_7/denver_5`, khi đặt `delta_scale = 0` và cấp residual toàn 1, lệnh liên tục và rời rạc qua wrapper khớp từng phần tử với ứng viên Optuna điều khiển trực tiếp ở cả 384 bước. Có 70 bước bật ít nhất một thiết bị. [Kết quả đối chiếu](../results/e2_pilot/zero_scale_parity.json)
- Với E2c, metadata của starter kit đã có `ahu_zone_assignments`, từ ID AHU đến danh sách ID phòng. Để ghép vào encoder, lấy ID phòng từ tên cảm biến theo đúng thứ tự `zone_temp_indices`, chuẩn hóa tiền tố `VAV_` về `room_` nếu cần, kiểm tra mỗi phòng có đúng một AHU, rồi dùng chỉ số nhóm đó khi gộp mean/max. [Nguồn metadata](../../starter-kit/smart_buildings/evaluate.py#L344)

## Ngày 6 — Hoàng

- Đã đồng bộ nhánh Chiến ở `7d35388` và gộp nhánh Châu đến `057322e` vào `main` local. Tệp PID và cấu hình Optuna khớp từng byte với bản Châu lưu làm đầu vào. Bảng Val-Full có đủ 80 dòng, 8 policy × 10 kịch bản thuộc đúng hai tòa 7–8, mỗi dòng 8.640 bước. Điểm từng dòng và trung bình khớp khi tính lại. [Bảng Val-Full](../../day5/output/val_full/val_full_8640_policy.csv)
- `Precondition60PID` đạt `0,050382` so với `0,059071` của `pid_water` do Châu chạy cùng bộ chấm. Mức giảm `14,709%` còn thiếu `0,291` điểm phần trăm so với ngưỡng tối thiểu 15% của G2. Thua nhiều nhất `1,784%`, trong ngưỡng 3%. Hai bản E1c/E1d kém mốc lần lượt `22,136%` và `5,159%`. Số `pid_water` trong `starter-kit/baseline_returns.json` khác mốc Châu đo, nên các so sánh trên dùng cùng một bảng của Châu. Hoàng ủy quyền hoàn thành ngày 6, nên đã khóa `Precondition60PID` với ngoại lệ G2 được ghi rõ. [Báo cáo Châu](../../day5/output/reports/ket_qua_day5_val_full.md) · [Cấu hình đã khóa](../controllers/pid_best_locked.json)
- Đóng gói notebook [Submission #2](../results/day6/Submission_2_Precondition60.ipynb). Với `delta_scale=0` và residual toàn 1, cả hai mảng lệnh khớp chính xác với lớp `Precondition60PID` trong repo qua 384 bước Denver, gồm 12 bước trong khung preconditioning. Bản sao gateway trong workspace thiếu `proto_compiler`, nên kiểm tra đầu cuối bằng notebook offline trên Kaggle sau khi kiểm tra lệnh trên simulator local. [Log kiểm tra](../results/day6/notebook_verification.log)
- E2a giữ `.sum` và `delta_scale=0.2` để làm đối chứng cho thay đổi mục tiêu PPO ở E2b. Lượt chạy hoàn tất đủ 120 update và 38.400 bước mô phỏng trên 5 kịch bản Dev. Có đủ 5 chỉ số P5 và 6 checkpoint ở mốc 0, 25, 50, 75, 100 và 120. Sai số lớn nhất giữa NumPy và PyTorch khi kiểm tra các checkpoint là `4,47e-8`. [Cấu hình lượt chạy](../results/day6/e2a_precondition60_provisional/run.json) · [Kiểm tra E2a](../results/day6/e2a_audit.json)
- Đã chấm PID nền và cả 6 checkpoint E2a trên `Val-Fast` (5 kịch bản × 2.016 bước). Update 75 đứng đầu với `0,046939`, tốt hơn PID nền `0,053445` khoảng `12,17%`. Update 120 đạt `0,053563`, kém PID nền `0,22%`. Mức giảm lớn nhất ở update 75 là Phoenix (`25,65%`) và Singapore (`19,41%`). Dùng mốc 75 làm ứng viên E2a khi đối chiếu E2b. [Điểm Val-Fast theo checkpoint](../results/day6/e2a_val_fast/scores.json)
- Notebook riêng tư trên Kaggle chạy bằng CPU, tắt Internet và gắn dữ liệu cuộc thi để kiểm tra đúng môi trường nộp bài. Phiên bản 1 dừng trước khi chạy code vì thiếu tên kernel. Đã bổ sung `python3`, giữ nguyên mã PID và chạy thành công phiên bản 2. Kaggle tiếp nhận Submission #2 với mã `59304501` lúc 20:40 ngày 03/12/2026 (giờ Việt Nam). Khi chốt nhật ký, trạng thái là `PENDING` và chưa có điểm public. [Bằng chứng từ API Kaggle](../results/day6/kaggle_submission_status.json) · [Notebook Kaggle](https://www.kaggle.com/code/truonghoangeee/day-6-precondition60-pid)
- Hoàng quyết định thứ tự triển khai và cho phép chốt ngoại lệ G2. Codex hỗ trợ triển khai, đóng gói và chạy kiểm thử. Số liệu được đối chiếu lại với CSV của Châu, action simulator, checkpoint và phản hồi từ API Kaggle.

Lệnh tái chạy E2a và chấm Val-Fast từ gốc repo với môi trường Python đã cài phụ thuộc của dự án:

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m team_hvac.rl.run_e2 --pid-policy precondition60 --output team_hvac/results/e2a_repro train --updates 120 --rollout-steps 64 --checkpoint-every 25 --reduction sum --delta-scale 0.2
& $py -m team_hvac.rl.run_e2 --output team_hvac/results/e2a_repro_val_fast score --split val_fast --checkpoints team_hvac/results/e2a_repro --workers 5
```

## Đọc trước nhánh nâng cấp — v1 trong `temp`

- `PhysicsOptimalPolicy` chia điều khiển thành ba tình huống: giờ cần giữ tiện nghi, chuẩn bị nhiệt trước khi mở cửa và thời gian tắt thiết bị. Trong giờ tiện nghi, v1 dự báo nhiệt độ từng phòng từ nhiệt độ hiện tại và biến thiên 5 phút, rồi dùng độ lệch khỏi dải mục tiêu để ước lượng công suất nhiệt và chọn lệnh AHU/VAV. Mã gốc do AI hỗ trợ nằm trong `temp/physics_controller.py` ở workspace local.
- Bản ghi cũ trên 5 Dev × 2.016 bước cho `pid_water` đạt `0,116490` và v1 đạt `0,170406`. V1 giảm chi phí ngoài giờ (`0,024821` xuống `0,010908`) nhưng tăng phạt tiện nghi (`0,050374` lên `0,066746`) và chi phí trong giờ có người (`0,041295` lên `0,092752`). Nên bắt đầu phân tích vì sao quy tắc bật thiết bị và ước lượng công suất làm tăng chi phí trong giờ có người. Hai bản ghi gốc ở `temp/res_pid_water_dev5.json` và `temp/res_phys_v1_dev5.json` trong workspace local.
- Lượt chạy lại khớp điểm gốc ở cả 5 kịch bản. Fairbanks là kịch bản duy nhất v1 cải thiện so với `pid_water`. Singapore mất điểm nhiều nhất theo chênh lệch tuyệt đối (`0,036380` lên `0,173111`). [Kết quả tái lập](../results/temp_v1_dev5_repro.json)

## Mẫu ghi theo thành viên

- Ngày và thành viên
- Giờ người (đọc và thiết kế, tự code và debug, phân tích và viết) và giờ máy thực tế theo `run_id`
- Commit, tệp tự viết và đầu ra bàn giao
- Kết quả kiểm thử hoặc đường dẫn log
- Nội dung có hỏi AI, nếu có, và cách tự kiểm chứng
