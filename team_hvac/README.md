# Smart Buildings: PID cải tiến và Residual PPO

Ứng viên nghiên cứu ngày 10 là `Precondition60PID + E2a checkpoint 75`, residual scale 0,2. Thử nghiệm E4 ngày 11 chỉ xét scale 0,1; cấu hình cuối và SHA-256 nằm trong `results/day12/g5_lock.json` sau khi quyết định xong. Không dùng nhánh `temp/` để thay số cho nhánh PID/PPO này.

## Môi trường và dữ liệu

Chạy các lệnh từ **thư mục cha của `team_hvac/`**, cạnh `starter-kit/` và `day3/`. Dữ liệu mô phỏng của BTC không được nhúng vào `code.zip`; cần có thư mục `starter-kit/smart_buildings/training_scenarios/`.

Môi trường local đã kiểm tra: Windows, Python 3.13. Commit starter kit: `1fb75606d12e016463fbc63de704967c5b2bf9d5`. Các pin trong `team_hvac/requirements.txt` là phiên bản thực tế của môi trường đã dùng, khác một số pin trong `starter-kit/pyproject.toml`. Không tự nâng phiên bản simulator khi đối chiếu số cũ.

Để chuẩn bị một môi trường mới, lấy starter kit tại commit trên, có đầy đủ các tệp protobuf sinh sẵn và các kịch bản. Lệnh cài gợi ý sau **chưa được kiểm chứng bằng một lượt cài sạch trên máy khác**:

```powershell
py -3.13 -m venv .venv
./.venv/Scripts/python.exe -m pip install -r team_hvac/requirements.txt
```

`open_scenarios()` tự thêm đường dẫn starter kit và chuyển thư mục khi nạp config; không cần sửa mã BTC. Nếu thiếu phụ thuộc, đối chiếu `results/day13/environment.json` và hướng dẫn BTC. Notebook nộp Kaggle tự chứa mã suy luận NumPy, không cần cài PyTorch.

## Kiểm tra nhanh và chấm bản cuối

```powershell
./.venv/Scripts/python.exe -m unittest discover -s team_hvac/tests -v
./.venv/Scripts/python.exe -m team_hvac.evaluate_final --steps 384 --workers 1 --output results/repro_smoke.json
./.venv/Scripts/python.exe -m team_hvac.evaluate_final --split val_full --steps 8640 --workers 5 --output results/repro_val_full.json
./.venv/Scripts/python.exe -m team_hvac.evaluate_final --split holdout --steps 8640 --workers 5 --output results/repro_holdout.json
```

Hai lượt cuối là chấm đầy đủ, cần thời gian máy. Hold-out chỉ dùng xác nhận mô hình đã khóa, không dùng đổi tham số. `--split val_fast --steps 2016` chạy sàng lọc 7 ngày; không so trực tiếp điểm đó với bảng 30 ngày.

## Tái tạo thí nghiệm

### PID và Optuna E1d

[`rule_pid.py`](controllers/rule_pid.py) chứa các biến thể PID, gồm `Precondition60PID`. [`day4_pid.py`](controllers/day4_pid.py) chứa luật tắt HVAC khi tòa trống và giới hạn áp suất khi sưởi. Giữ nguyên hai file này khi tái tạo kết quả đã khóa.

Chạy các lệnh sau trong PowerShell từ thư mục `starter-kit/`:

```powershell
..\.venv\Scripts\python.exe ..\team_hvac\run_e1d_baselines.py
..\.venv\Scripts\python.exe ..\team_hvac\run_e1d_tune.py --trials 25
```

Lệnh đầu chấm các bản PID trên 5 kịch bản Dev, mỗi kịch bản 2.016 bước, và ghi lại bảng điểm đối chứng. Chỉ chạy lệnh này khi cần tạo lại bảng đó.

Lệnh thứ hai dùng Optuna TPE với seed 42. `--trials 25` là tổng số trial cần hoàn tất. Nếu dùng SQLite đã bàn giao, script đọc lại 25 trial và in kết quả tốt nhất là **Trial 13, điểm 0,065064**. [Lịch sử Optuna](../results/e1d_dev/optuna_trials.csv)

Tham khảo: [PPO](https://arxiv.org/abs/1707.06347), [GAE](https://arxiv.org/abs/1506.02438), [Deep Sets](https://arxiv.org/abs/1703.06114). Giới hạn: một seed cho đối chiếu PPO cuối, không có Pure PPO, Val-Fast dùng chọn checkpoint, nhánh physics đã xem All-30. Các kết luận không thay thế được kiểm chứng trên dữ liệu ẩn.

Huấn luyện lại E2a (ghi vào thư mục mới; không ghi đè nguồn bằng chứng):

```powershell
./.venv/Scripts/python.exe -m team_hvac.rl.run_e2 --pid-policy precondition60 --output results/e2a_repro train --updates 120 --rollout-steps 64 --checkpoint-every 25 --reduction sum --delta-scale 0.2
./.venv/Scripts/python.exe -m team_hvac.rl.run_e2 --output results/e2a_repro_val score --split val_fast --checkpoints results/e2a_repro --workers 5
```

Thay `--reduction mean` và `--delta-scale 0.4` để tái tạo hai cấu hình E2b, luôn dùng thư mục mới. Khác phiên bản thư viện hoặc phần cứng có thể làm trọng số train lại khác; bản bàn giao suy luận bằng checkpoint có SHA-256 đã khóa.

E4 có protocol được viết trước kết quả, chỉ một ứng viên scale 0,1. Lệnh sau tiếp tục các job chưa có; không sửa `decision.json` để chọn kết quả thuận ý:

```powershell
./.venv/Scripts/python.exe -m team_hvac.rl.run_day11 --workers 8
./.venv/Scripts/python.exe -m team_hvac.tools.prepare_final
./.venv/Scripts/python.exe -m team_hvac.tools.clean_repro
./.venv/Scripts/python.exe -m team_hvac.tools.finalize_project
```

`finalize_project` cần `reportlab`, `pypdf`, Pillow và matplotlib. Trong workspace hiện tại, hai thư viện PDF được đặt ở `output/build_deps`; ở máy mới có thể cài riêng chúng để xuất lại báo cáo. `clean_repro` tạo bản sao nguồn và simulator/dữ liệu; dùng cùng các phụ thuộc đang cài, không phải cài môi trường mới.

## Đường đi của mã

- `controllers/rule_pid.py`: các luật PID; bản nền cuối là `Precondition60PID`.
- `rl/features.py`, `rl/wrapper.py`: giải mã nhiệt độ và ghép residual đúng kênh thiết bị.
- `rl/per_zone_actor_critic.py`, `rl/ppo_trainer.py`: actor/critic chia sẻ, GAE, PPO và chẩn đoán P5.
- `rl/numpy_actor.py`: suy luận chỉ dùng NumPy từ actor JSON.
- `rl/ahu_ppo.py`, `rl/ahu_inference.py`: ứng viên E2c, không phải mô hình E2a cuối.
- `final/`: actor và cấu hình đã khóa; `Final_Submission.ipynb`: notebook tự chứa.
- `results/day11/`: protocol E4, điểm và quyết định; `day12/`: G5 và bằng chứng Kaggle; `day13/`: kiểm toán và tái lập.

## Kết quả đã xác minh

| Tập                  |                    PID gốc | Precondition60 | Precondition60 + E2a |
| --------------------- | --------------------------: | -------------: | -------------------: |
| Val-Full, 10 × 8.640 | 0,059071 (Châu chạy lại) |       0,050382 |             0,048648 |
| Hold-out, 10 × 8.640 |                    0,038582 |       0,035006 |             0,034299 |
| Kaggle public         |                     0,07414 |        0,07231 |              0,07085 |

Điểm càng thấp càng tốt. E2a giảm thêm 3,44% so với PID cải tiến trên Val-Full, 2,02% trên Hold-out và 2,02% trên Public LB. Số PID gốc ở `baseline_returns.json` đi kèm BTC khác lượt Châu chạy lại; không trộn chúng. E4 và quyết định cuối xem JSON nguồn; không cập nhật tay số trong bảng cũ thành số của mô hình khác.

Bảng xếp hạng tải lúc 19:08 ngày 06/12/2026 (giờ Việt Nam) ghi đội **INT3405E2-HackaThree hạng 93/804, điểm 0,00922** từ nhánh riêng. Mốc hạng 150 là 0,00943. Đây là thành tích thi của đội, không phải điểm E2a 0,07085; nguồn ở `results/day12/leaderboard.json`.

## Nộp Kaggle và phạm vi hoàn thành

Notebook: CPU, Internet OFF, gắn competition `neurips-2026-smart-buildings`. Nếu G5 giữ scale 0,2, notebook cuối giữ nguyên byte của notebook đã tải lên ở ngày 10 và **tái dùng submission ref 59343573**, score 0,07085; không cần tiêu tốn lượt nộp cho bản giống hệt.

Không có thao tác select hai bài Private LB qua Kaggle CLI đang dùng. Vào trang My Submissions để kiểm tra/chọn bài cuối theo quy định cuộc thi và bằng chứng nhánh physics riêng. Bộ bàn giao local không chứng nhận nhóm đã bảo vệ, kiểm tra trên một máy vật lý khác hay nộp cho giảng viên.

## Nguồn và minh bạch

BTC cung cấp simulator và PID nền; mã nhóm kế thừa/import nguồn đó. Nhật ký ghi Codex hỗ trợ viết wrapper, RL, test và đóng gói. Phiên hoàn tất ngày 11-14 dùng Codex để triển khai E4, chạy kiểm tra, tổng hợp số liệu và soạn báo cáo. Không tuyên bố mọi dòng do sinh viên tự gõ. Số giờ/ngày trong kế hoạch là dự kiến; chưa có sổ giờ người xác minh.

Tham khảo: [PPO](https://arxiv.org/abs/1707.06347), [GAE](https://arxiv.org/abs/1506.02438), [Deep Sets](https://arxiv.org/abs/1703.06114). Giới hạn: một seed cho đối chiếu PPO cuối, không có Pure PPO, Val-Fast dùng chọn checkpoint, nhánh physics đã xem All-30. Các kết luận không thay thế được kiểm chứng trên dữ liệu ẩn.
