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
- Kiểm tra lại ngày 04/12/2026, Kaggle đã chấm `0,07231`. Mức giảm so với `pid_water` gốc trên Kaggle (`0,07414`) là khoảng 2,47%, nhỏ hơn mức giảm 14,71% trong lô Val-Full của Châu. Điểm Kaggle hiện chỉ có trung bình nên chưa xác định được khí hậu nào gây chênh lệch.
- Hoàng quyết định thứ tự triển khai và cho phép chốt ngoại lệ G2. Codex hỗ trợ triển khai, đóng gói và chạy kiểm thử. Số liệu được đối chiếu lại với CSV của Châu, action simulator, checkpoint và phản hồi từ API Kaggle.

Lệnh tái chạy E2a và chấm Val-Fast từ gốc repo với môi trường Python đã cài phụ thuộc của dự án:

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m team_hvac.rl.run_e2 --pid-policy precondition60 --output team_hvac/results/e2a_repro train --updates 120 --rollout-steps 64 --checkpoint-every 25 --reduction sum --delta-scale 0.2
& $py -m team_hvac.rl.run_e2 --output team_hvac/results/e2a_repro_val_fast score --split val_fast --checkpoints team_hvac/results/e2a_repro --workers 5
```

## Ngày 7 — Hoàng

- Đã kiểm tra mã băm của PID đã khóa và đối chiếu cấu hình với E2a. Hai lượt E2b dùng `Precondition60PID`, seed 42 và cùng 5 kịch bản Dev, 120 update × 64 bước mỗi kịch bản. `.mean/0.2` chỉ đổi cách tính tỷ số PPO theo số kênh VAV điều khiển được, giữ nguyên entropy. `.mean/0.4` tăng riêng biên độ hiệu chỉnh để đo tác động của `delta_scale` trong nhánh `.mean`.
- Chấm các mốc 0, 25, 50, 75, 100 và 120 trên cùng 5 kịch bản `Val-Fast` × 2.016 bước. Hai actor ở mốc 0 khớp actor khởi tạo của E2a và xuất residual bằng 0, nên dùng lại điểm PID nền `0,053445`. Mốc đối chứng tốt nhất của E2a là update 75, đạt `0,046939`. [Script chấm và đối chiếu](../rl/run_day7.py)
- Chẩn đoán E2a trước khi so sánh: 13 update có `clip_fraction > 0,4`, nhưng `param_delta_norm` ở nhóm này vẫn nằm trong `0,0457–0,5876`, nên chưa có dấu hiệu trọng số đứng yên do clip (5A). Có `36,85%` hiệu chỉnh thử bị biên van chặn hoàn toàn, nhưng `effective_action_diff` trung bình vẫn đạt `0,03494` (`0,03482` ở update 76–80), cho thấy (5B) chỉ giải thích một phần. Điểm Val-Fast của update 120 kém hơn PID nền `0,22%`, nhưng `effective_action_diff` trong train chưa vượt `0,05`; chưa đủ bằng chứng cho (5C) theo ngưỡng trong kế hoạch. [Log E2a](../results/day6/e2a_precondition60_provisional/training.json)
- Chạy lại PID nền và checkpoint E2a 75 trên Val-Fast để đo riêng damper và reheat gần biên `|a| ≥ 0,99`, kiểm tra ánh xạ phòng → AHU và lưu các ca can thiệp mạnh trong khung tiện nghi. Hướng lệnh reheat chỉ là dấu hiệu theo nhiệt độ hiện thời. Lệnh damper còn phụ thuộc nhiệt độ gió cấp và trạng thái thiết bị. [Script đối chiếu lệnh](../tools/day7_vav_probe.py)
- Hai lượt replay khớp điểm Val-Fast gốc qua cả 5 kịch bản. Ánh xạ phòng → AHU phủ đủ 36 phòng/4 AHU ở Tòa 7 và 30 phòng/3 AHU ở Tòa 8. Trong khung tiện nghi, PID nền đặt damper gần biên ở `43,4–57,6%` mẫu lệnh và reheat gần biên ở `53,2–98,5%`, tùy kịch bản. Trong 25 ca reheat có độ sửa lớn nhất đã lưu, 14 ca sửa về phía dải tiện nghi khi AHU đang bật và 11 ca xảy ra khi AHU tắt. Đây là phân tích dấu lệnh tại từng bước. [Kết quả replay và các ca cụ thể](../results/day7/vav_probe.json)
- Hai lượt E2b hoàn tất 120 update mỗi lượt. Mốc đã train tốt nhất của `.mean/0.2` đạt `0,088432` tại update 100, còn `.mean/0.4` đạt `0,083691` tại update 25. Cả hai kém PID nền `0,053445`. Ở hai lượt `.mean`, clip tính trên tỷ số đã chuẩn hóa đạt trung bình `11,88%` và `3,12%`, còn clip tính trên tỷ số chung là `93,09%` và `90,20%`. `effective_action_diff` tăng lên `0,15553` và `0,19022`. Trọng số vẫn cập nhật và lệnh thực tế đổi nhiều trong khi Val-Fast giảm, phù hợp nhất với (5C) trong bộ cấu hình này. Nhánh `0.4` đã chạy đủ ngân sách trước khi đối chiếu G3, dù ba mốc 25/50/75 xấu dần và đều kém PID nền hơn 5%. Chọn E2a `.sum/0.2` update 75 để tiếp tục. [Bảng so sánh](../results/day7/comparison.json) · [Đường cong Val-Fast](../results/day7/val_fast_learning_curve.png)

## Ngày 8 — Phiên 04/12/2026

- Đồng bộ GitHub. Tại thời điểm kiểm tra, nhánh Chiến vẫn ở `7d35388` và nhánh Châu vẫn ở `057322e`. Đã có PID khóa, bảng Val-Full ngày 5, file chia tập, lệnh day 7 và ánh xạ AHU để tiếp tục. Chưa phát hiện đầu vào thiếu cần hỏi nhóm Zalo.
- Chấm lại PID đã khóa và E2a update 75 trên đúng 10 kịch bản Val-Full × 8.640 bước, dùng cùng bộ chấm, seed 42 và quyền điều khiển. Chấm cặp để so sánh trực tiếp, vì mốc lưu trước của Châu và mốc shipped cho PID không giống nhau. [Log Val-Full](../results/day8/e2a_val_full.log)
- Val-Full đã xong. E2a update 75 đạt `0,048648` so với PID nền `0,050382`, giảm `3,44%` và thắng 4/10 kịch bản. Lợi ích tập trung ở Phoenix (Tòa 8, giảm `11,39%`) và Singapore (Tòa 8, giảm `6,16%`). Cuộc cải thiện trên Val-Full nhỏ hơn mức `12,17%` ở Val-Fast. [Điểm từng kịch bản](../results/day8/e2a_val_full/scores.json)
- E2c dùng encoder, VAV head và critic của E2a update 75, khởi tạo AHU head với lệnh suy luận bằng 0. Gộp mean và max các phòng thuộc từng AHU để chỉnh hai chỉ số `supply_air_temp` và `static_pressure` với biên chuẩn hóa `0,15`, giữ VAV ở `0,2`. Học bằng tỷ số PPO `.sum` do kết quả ngày 7. [Kiến trúc](../rl/ahu_ppo.py) · [Cấu hình và log E2c](../results/day8/e2c/run.json)
- Chấm E2c sau mỗi 25 update. Kiểm tra xu hướng G3 ở update 80 và chỉ kéo dài từ 120 đến 150 nếu update 120 tốt hơn điểm Val-Fast tốt nhất trước đó ít nhất 1%. Ngưỡng 1% là quy ước vận hành của phiên này để xác định có cải thiện rõ. Giữ nguyên PID đã khóa cho toàn bộ so sánh. Điểm public của Submission #2 là điểm gộp, còn Val-Full do Châu chấm chỉ cho thấy mức thua lớn nhất `1,784%` ở từng kịch bản, chưa đủ bằng chứng để sửa PID theo khí hậu.
- E2c đã qua kiểm tra hoán vị, đối chiếu NumPy với PyTorch và kiểm tra `delta_scale = ahu_scale = 0` trên simulator trong 384 bước. Đã tạo [biểu đồ chẩn đoán](../results/day8/e2_diagnostics.png) từ điểm Val-Fast, `joint_clip_fraction` và `effective_action_diff` của E2a/E2b.
- Checkpoint E2c đầu tiên đạt `0,050134` ở update 25. Điểm còn tốt hơn PID nền `0,053445`, nhưng kém điểm khởi tạo từ E2a `0,046939`. Đây là một mốc sàng lọc, chưa dùng để chọn ứng viên G4. [Đường cong E2c đang cập nhật](../results/day8/e2c/val_fast.json)

## Ngày 9–10 — Phiên chạy nối tiếp

- Quy trình đợi cả hai kết quả Val-Full rồi gọi bộ chấm BTC, xác minh notebook NumPy của bản residual có điểm tốt nhất, và khóa ứng viên G4 theo điểm Val-Full của ba lượt chấm cặp. Các tòa Hold-out chỉ được chạy sau khi ghi khóa G4. [Quy trình](../rl/run_day10.py) · [Log phiên](../results/day9/to_day10.log)
- Kiểm tra trước luồng xuất notebook ở Denver. Notebook E2a khớp từng lệnh qua 384 bước, P95 suy luận cả PID khoảng `0,74 ms`. Notebook E2c với checkpoint chạy thử khớp qua 32 bước, P95 khoảng `0,89 ms`. Lượt này xác minh luồng đóng gói, còn ứng viên E2c sau huấn luyện sẽ được đo trong quy trình ngày 9 nếu thắng.
- Ca tham khảo cho Discussion lấy từ replay E2a update 75: VAV_28 Fairbanks và VAV_30 Singapore ở khoảng `292,02–292,03 K`, thấp hơn biên `294 K`. Cả hai được tăng reheat khoảng `0,0184` khi AHU bật. VAV_35 Denver và VAV_36 Atlanta cũng được tăng reheat khoảng `0,0183–0,0184` nhưng AHU tắt. Điều này cho thấy một giới hạn của nhánh chỉ sửa VAV. Các ca này đo dấu lệnh và trạng thái hệ ở từng bước, chưa đo riêng tác động nhân quả lên reward. [Replay](../results/day7/vav_probe.json)
- Ghi chú phương pháp cho báo cáo. Với các kênh Gaussian độc lập có điều kiện, `.sum` lấy tổng chênh lệch log xác suất và cho đúng tỷ số xác suất đồng thời `r`. `.mean` dùng `r^(1/d)` với `d` là số kênh khả dụng. Cùng khoảng clip `[0,8; 1,2]` trên tỷ số đã lấy căn tương ứng với khoảng rộng hơn rất nhiều `[0,8^d; 1,2^d]` trên tỷ số cả tòa. Điều này giải thích vì sao log clip của hai cách không thể so trực tiếp. Trong E2b chỉ chuẩn hóa tỷ số, giữ nguyên entropy và các siêu tham số khác giữa hai lượt cùng `delta_scale`.
- Nếu một bản residual thắng PID ở Val-Full, lượt Kaggle cần duyệt chính notebook đã khóa trước khi tải lên. Bộ xét duyệt tự động từ chối lệnh chờ và tự nộp trước khi xác định tệp cụ thể. Script nộp yêu cầu mã SHA-256 của notebook đã duyệt. Nếu G4 giữ PID, dùng lại điểm Submission #2 vì thuật toán và cấu hình PID giống hệt. [Luồng Kaggle](../tools/submit_day10.ps1)

## Ngày 9 — Kết quả Val-Full

Cập nhật từ kết quả chạy máy lúc 13:41 04/12/2026 (giờ Việt Nam).

- Chấm cặp trên 10 kịch bản × 8.640 bước. PID nền `0.050382`, E2a `0.048648`, E2c `0.050205`. Chọn `e2a` cho G4 theo điểm nhỏ nhất. [Số liệu](../results/day9/comparison.json) · [Biểu đồ](../results/day9/val_full_by_climate.png)
- E2c dừng sau 80 update và chọn mốc 25 theo Val-Fast. [Quyết định kéo dài hoặc dừng](../results/day8/e2c/selection.json)
- Notebook của residual `e2a` khớp simulator với sai số lệnh tối đa `0`. P95 suy luận gồm cả PID tối đa `0.734 ms` trong hai lượt local. [Notebook](../results/day9/Residual_Val_Full_Winner.ipynb)

## Ngày 10 — Kết quả Hold-out

Cập nhật từ kết quả chạy máy lúc 15:48 04/12/2026 (giờ Việt Nam).

- Đã khóa G4 trên Val-Full trước khi mở Hold-out. Không dùng Hold-out để đổi cấu hình. [Khóa G4](../results/day10/g4_lock.json)
- Đã chấm 10 kịch bản mới × 8.640 bước. Điểm trung bình gồm `pid_water` `0.038582`, `pid_best` `0.035006`, `e2a` `0.034299`. [Bảng đối chiếu](../results/day10/holdout_comparison.json)
- Notebook Submission #3 đã được chuẩn bị và phải được duyệt tệp cụ thể trước khi tải lên.
- Hoàng duyệt notebook E2a update 75 vào phiên 04/12/2026. Kaggle nhận phiên bản 1 của notebook riêng tư và báo `RUNNING`. Notebook dùng CPU, tắt Internet và gắn dữ liệu cuộc thi. Tiến trình CLI đang chờ notebook chạy thành công để nộp đúng phiên bản 1. [Notebook Kaggle](https://www.kaggle.com/code/truonghoangeee/day-10-smart-buildings) · [Log tải lên](../results/day10/kaggle_push.log) · [Trạng thái đã xác minh](../results/day10/kaggle_upload_status.json)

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

## Ngày 11 — Hoàn tất trong phiên 06/12/2026

- Phân tích 20 kịch bản Val-Full + Hold-out của E2a và xuất `results/day11/worst20.csv`. Điểm còn cao tập trung ở Fairbanks/Phoenix Tòa 8 và Singapore Tòa 5. Bảng này phục vụ phân tích, không dùng tune trên Hold-out.
- Thực hiện đúng một ứng viên E4: giữ actor E2a update 75, chỉ giảm scale suy luận VAV từ 0,2 xuống 0,1. `results/day11/protocol.json` được ghi trước kết quả; chỉ nâng cấp nếu Dev-Fast và Val-Fast cùng tốt hơn ít nhất 1%, sau đó mới chấm Val-Full. Không mở thêm quét scale.
- Đã chạy cặp mỗi tập 5 kịch bản × 2.016 bước, seed 42. Dev-Fast: scale 0,2 đạt `0,101891571`, scale 0,1 đạt `0,104785487` (kém 2,840%). Val-Fast: scale 0,1 kém 11,044%. Loại E4 ngay ở sàng lọc, không mở lượt Hold-out mới. Giữ E2a update 75, scale 0,2. [Quyết định](../results/day11/decision.json).
- Không tuyên bố đã đọc/tái cài lời giải công khai. Báo cáo tham khảo tài liệu gốc PPO, GAE, Deep Sets và phân tích lỗi nội bộ. Codex triển khai và chạy phiên này theo yêu cầu hoàn tất kế hoạch của người dùng.

## Ngày 12 — Khóa G5 và đối chiếu Kaggle, 06/12/2026

- Khóa ứng viên E2a checkpoint 75, scale 0,2; sao chép actor vào `final/actor_numpy.json`; tạo `Final_Submission.ipynb`. Tệp cuối khớp từng byte notebook đã tải lên ngày 10, SHA-256 `fb236867ec1b20e61265deced7c4b1e4b7952344592d535121483ec3fb22f0e7`. Ghi mã băm các nguồn thuật toán trong [G5](../results/day12/g5_lock.json).
- Kiểm tra API Kaggle xác nhận Submission #3 ref `59343573` đã COMPLETE, Public Score `0,07085`. Tái dùng chính lượt này vì notebook cuối giống hệt; không nộp thêm bản trùng. Lưu phản hồi ở `results/day12/kaggle_status.json`.
- Bảng xếp hạng công khai tải lúc 19:08 ngày 06/12/2026 (giờ Việt Nam) ghi đội `INT3405E2-HackaThree`, TeamId `17403658`, hạng **93/804**, điểm **0,00922**; mốc hạng 150 là `0,00943`. Thành tích này thuộc nhánh riêng của đội, không gán cho E2a. Lưu ảnh chụp dữ liệu CSV trong zip và `results/day12/leaderboard.json`.
- Giữ nguyên thuật toán starter-kit và nhánh physics trong temp. Không xóa các mã cũ cần truy nguồn. Kaggle CLI hiện có không cung cấp thao tác select hai bài Private LB; chưa đánh dấu thao tác này đã xong.

## Ngày 13 — Kiểm tra tái lập và số liệu, 06/12/2026

- Đã chạy 10 unit test trên workspace: tất cả qua. Notebook cuối khớp từng action qua 384 bước Denver và 384 bước Phoenix Tòa 2: sai số tối đa 0; P95 suy luận cao nhất khoảng `0,762 ms`. [Biên bản notebook](../results/day13/notebook_verification.json).
- Tạo bản sao riêng của nguồn nhóm, simulator và dữ liệu. Lượt đầu phát hiện `build_day6_notebook.py` phụ thuộc `residual_hvac.notebook` chỉ để lấy đường dẫn và slug. Đã tách các hằng số vào module nhóm, không thay thuật toán hay byte notebook đã nộp.
- Lượt bản sao sau sửa đã qua đủ 4 kiểm tra: nguồn import nằm trong bản sao; 10 unit test; chấm mẫu 384 bước; notebook parity 384 bước. Điểm smoke Denver `0,008688616`. Dùng cùng môi trường Python đã cài; không tuyên bố đã cài sạch trên máy khác hoặc có một thành viên khác tự kiểm tra. [Biên bản tái lập](../results/day13/clean_repro.json).
- Kiểm toán trung bình Val/Hold-out, đúng tập/bước, actor/PID hash, phân rã E0 và bảng PID 80 dòng/8 policy: qua. Không trộn baseline BTC lưu sẵn với baseline Châu chạy lại. Ghi rõ một seed, thiếu Pure PPO và nhánh physics từng xem All-30. [Kiểm toán số](../results/day13/number_audit.json).

## Ngày 14 — Bộ bàn giao local, 06/12/2026

- Soạn báo cáo `output/day14/Report.pdf` (13 trang), bản nội dung HTML, 6 hình 300 DPI, README tái lập, requirements theo môi trường thực và ghi chú vấn đáp `docs/ghi_chu_bao_ve.md`. Báo cáo ghi đúng phần hỗ trợ Codex và không điền giờ người chưa đo.
- Đã render và xem toàn bộ 13 trang, kiểm tra tiếng Việt, bảng và hình. Gói cuối gồm `code.zip`, báo cáo, notebook, ghi chú bảo vệ và nguồn bằng chứng; kiểm tra ZIP và mã băm trước bàn giao.
- Phạm vi hoàn thành là bộ sản phẩm local và bài Kaggle đã xác minh. Những việc cần thao tác/người thực: select hai bài Private LB trên giao diện Kaggle, cả nhóm đọc/hiệu chỉnh và luyện bảo vệ, nộp cho giảng viên tại địa chỉ/hệ thống thật. Chưa có bằng chứng các việc này đã thực hiện nên không đánh dấu đã nộp học phần hoặc đã bảo vệ.
