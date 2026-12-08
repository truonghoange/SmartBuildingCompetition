# Day 8 — Thiết kế đối chứng Pure PPO

## Mục tiêu

Kiểm tra trên cùng các kịch bản xem bộ điều khiển học hoàn toàn bằng PPO đạt điểm thế nào so với PID thuần và PPO hiệu chỉnh lệnh PID. Giữ `Precondition60PID` làm `PID_best` vì trên Val-Full bản này giảm điểm trung bình 14,71% so với `pid_water`, với mức tăng điểm lớn nhất ở một kịch bản là 1,78%. [Cấu hình PID đã khóa](../controllers/pid_best_locked.json)

## Ba bộ điều khiển

1. **PID_best** dùng `Precondition60PID` để phát lệnh HVAC theo luật và phản hồi nhiệt độ. Đây là mốc cho phép so sánh tác động của việc thêm PPO. [Mã bộ điều khiển](../controllers/rule_pid.py)
2. **Pure Per-Zone PPO** dùng mô hình học để phát lệnh cho VAV, AHU và hệ nước nóng mà không có PID nền. Mỗi phòng tạo lệnh VAV của mình và đóng góp vào lệnh dùng chung. [Mã Pure PPO](../../residual_hvac/pure.py) · [Mô tả cơ chế](../../residual_hvac/README.md)
3. **Residual PPO E2a** dùng `PID_best` để phát lệnh nền. PPO chỉ hiệu chỉnh cửa gió `damper` và van sưởi lại `reheat` tại từng phòng. Lệnh sau hiệu chỉnh được chặn trong khoảng chuẩn hóa `[-1, 1]`. Lệnh AHU và hệ nước nóng vẫn do PID phát. Dùng checkpoint update 75 làm mốc E2a. [Cách ghép lệnh](../rl/wrapper.py) · [Kết quả chọn checkpoint E2a](../results/day6/e2a_val_fast/scores.json)

## Quy trình chấm

- Chạy thử luồng huấn luyện và suy luận Pure PPO trên Dev. Ghi lại danh sách kịch bản, seed, checkpoint và số bước mô phỏng dùng để huấn luyện của cả hai bản PPO.
- Đề xuất đối chiếu nhanh trên **Val-Fast**, gồm cùng 5 kịch bản và 2.016 bước cho mỗi bản. Giữ cùng cấu hình mô phỏng, seed đánh giá và cách tính điểm. [Danh sách kịch bản và số bước](../../day3/input/splits.json)
- Tính điểm mỗi kịch bản bằng `abs(mean_reward)` và lấy trung bình các điểm kịch bản. Điểm thấp hơn là tốt hơn. Báo cáo cả điểm trung bình và điểm từng kịch bản để thấy kết quả có tập trung vào một khí hậu hay không.

## Cách đọc kết quả

So `PID_best` với E2a để đo thay đổi khi thêm hiệu chỉnh VAV vào cùng PID nền. So Pure PPO với E2a để đối chiếu hai hệ điều khiển hoàn chỉnh. Hai bản PPO khác cả việc sử dụng PID nền lẫn tập thiết bị mà mô hình được quyền điều khiển, nên chênh lệch điểm giữa hai bản phản ánh tổng hợp các khác biệt đó. Nếu ngân sách huấn luyện khác nhau, ghi rõ khi diễn giải.

## Kết quả chạy thử trên Dev

Lượt `day8_pure_smoke_20261208_230630` dùng seed 42, chạy một update trên mỗi kịch bản `building_train_1/fairbanks_1` và `building_train_2/phoenix_6`. Tổng ngân sách huấn luyện là **1.152 bước**. Reward trung bình trong hai rollout huấn luyện lần lượt là −0,0425583 và −0,2020883. [Log huấn luyện](../../runs/day8_pure_smoke_20261208_230630/training.csv)

Sau khi nạp lại trọng số từ JSON, Pure PPO chạy đủ **576 bước suy luận** trên `building_train_1/fairbanks_1` với seed 42. Tổng reward là **−0,328541**, tương ứng điểm `abs(mean_reward)` **0,0005703835**. Thời gian chạy được ghi là 23,44 giây. [Trọng số suy luận](../../runs/day8_pure_smoke_20261208_230630/day8_pure_smoke_20261208_230630.json) · [Kết quả chạy thử](../../runs/day8_pure_smoke_20261208_230630/smoke_eval.json)

Kết quả xác nhận luồng huấn luyện, xuất trọng số và suy luận hoạt động.

## Kết quả đối chứng trên Val-Fast

Checkpoint Pure PPO ở trên được chấm với seed 42 trên 5 kịch bản Val-Fast, mỗi kịch bản 2.016 bước. Hai mốc `PID_best` và E2a update 75 lấy từ lượt chấm cùng tập, seed và số bước. Điểm càng thấp càng tốt. [Kết quả Pure PPO](../../runs/day8_pure_smoke_20261208_230630/val_fast.json) · [Kết quả PID và E2a](../results/day6/e2a_val_fast/scores.json)

Điểm dưới đây theo thứ tự **PID_best / Pure PPO / E2a update 75**.

- `building_train_7/denver_5` — 0,016291 / 0,149579 / 0,016303.
- `building_train_7/atlanta_8` — 0,049031 / 0,114099 / 0,049415.
- `building_train_8/fairbanks_8` — 0,075922 / 0,734596 / 0,072808.
- `building_train_8/phoenix_4` — 0,085824 / 1,577763 / 0,063806.
- `building_train_8/singapore_7` — 0,040155 / 0,805350 / 0,032363.

Trung bình 5 kịch bản lần lượt là **0,053445 / 0,676278 / 0,046939**. Pure PPO có điểm cao hơn hai mốc ở cả 5 kịch bản, cao nhất tại Phoenix.

Pure PPO mới trải qua 1.152 bước huấn luyện trên 2 kịch bản Dev. E2a đã trải qua 24.000 bước ở update 75 trên 5 kịch bản Dev. Hai policy cũng khác phạm vi điều khiển. Kết quả mô tả hiệu năng của các checkpoint đã chấm. Để đo riêng tác động của PID nền cần đối chứng với cùng ngân sách, kịch bản huấn luyện và phạm vi điều khiển. [Cấu hình huấn luyện E2a](../results/day6/e2a_precondition60_provisional/run.json)
