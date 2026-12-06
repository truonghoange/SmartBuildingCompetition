# Day 7 — Phân tích lệnh VAV và ánh xạ phòng → AHU

## Tỷ lệ lệnh VAV sát biên

Tổng hợp log của `PID_best` (`Precondition60PID`) trên 5 kịch bản Val-Fast, mỗi kịch bản 2.016 bước. Một lệnh được tính là sát biên khi giá trị chuẩn hóa ≤ −0,99 hoặc ≥ +0,99. Mỗi mẫu là một lệnh của một phòng tại một bước mô phỏng.

Trong giờ tiện nghi, tỷ lệ sát biên của damper / reheat lần lượt là:

- Denver — 45,65% / 97,64%
- Atlanta — 57,61% / 72,40%
- Fairbanks — 48,83% / 53,18%
- Phoenix — 52,19% / 94,93%
- Singapore — 43,37% / 98,52%

Ở Singapore, 95,86% số lệnh reheat trong giờ tiện nghi nằm sát biên dưới. Nếu PPO muốn giảm thêm lệnh ở những mẫu này, giới hạn −1 khiến mức giảm thực hiện được rất nhỏ. PPO vẫn có thể điều chỉnh theo chiều tăng.

## Ánh xạ phòng → AHU

Starter kit cung cấp `ahu_zone_assignments` theo chiều AHU → danh sách phòng. Chuẩn hóa các ID như `room_1` và `VAV_1` về cùng một dạng, rồi đảo ánh xạ để tìm AHU của từng phòng. Kiểm tra mỗi phòng có đúng một AHU và giữ đúng thứ tự phòng trong đầu vào mô hình.

Ví dụ, ở tòa 7, `VAV_1` thuộc `ahu_1` và `VAV_10` thuộc `ahu_2`. Ánh xạ này dùng để gộp đặc trưng các phòng theo AHU cho thí nghiệm Day 8.

[Nguồn số liệu Day 7](../results/day7/vav_probe.json) · [Script đo và kiểm tra ánh xạ](../tools/day7_vav_probe.py)
