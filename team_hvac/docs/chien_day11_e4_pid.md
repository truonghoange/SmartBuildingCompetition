# Day 11 — Phân tích kịch bản mất điểm và thử nghiệm E4_PID

## Vấn đề ở các kịch bản mất điểm cao

Trong 20 kịch bản `Val-Full + Hold-out` của mô hình G4, các kịch bản mất điểm nặng nhất là `b8/fairbanks_8` (`0,102592`), `b8/phoenix_4` (`0,099025`), `b5/singapore_4` (`0,055781`), `b7/fairbanks_7` (`0,054339`) và `b4/denver_2` (`0,053397`). [Bảng worst20](../results/day11/worst20.csv)

Kiểm tra trên tập Validation cho thấy các tòa này có chênh lệch nhiệt độ giữa các phòng lớn (`5,5–9,5 K`) và phạt tiện nghi lúc có người chiếm `56%–77%` tổng phạt. Vì `Precondition60PID` điều khiển AHU theo nhiệt độ trung bình các phòng, khi nhiệt độ trung bình vừa vào dải `[294, 297] K` thì AHU tắt sớm, dù một số phòng vẫn còn quá nóng hoặc quá lạnh. [Số liệu Val-Full](../../day5/output/val_full/val_full_8640_scenario.csv)

## Thử nghiệm `OccupiedQuantilePID`

Thử một bản sửa `OccupiedQuantilePID`: trong giờ có người và 60 phút làm mát/sưởi sớm, AHU tính sai số theo phân vị nhiệt độ `85% / 15%` thay vì trung bình; ban đêm vẫn giữ trung bình để không tốn điện ngoài giờ. Chấm đối chứng với `Precondition60PID` trên `Dev-Fast` và `Val-Fast` (`5` kịch bản × `2.016` bước, `seed = 42`). 

Kết quả điểm trung bình (thấp hơn là tốt hơn):

- `Dev-Fast` — `0,104438` tăng lên `0,113865`
- `Val-Fast` — `0,053445` tăng lên `0,080221`

Bản mới giảm phạt mạnh ở khí hậu mát/lạnh như `b1/denver_7` (`−71,5%`), `b7/atlanta_8` (`−58,9%`) và `b2/atlanta_3` (`−28,4%`), nhưng lại mất điểm nặng ở khí hậu nóng như `b8/singapore_7` (`+147,9%`) và `b8/phoenix_4` (`+99,3%`).

## Nguyên nhân và quyết định

Ở Phoenix và Singapore, chạy AHU theo nhóm `15%` phòng nóng nhất làm gió cấp lạnh sâu hơn; phần lớn phòng còn lại bị lạnh xuống dưới `294 K` nên mở van `reheat` sưởi ngược lại, gây tốn điện và gas. Vì điểm trung bình xấu đi trên cả hai tập sàng lọc, nhóm bỏ `OccupiedQuantilePID` và giữ nguyên `Precondition60PID + E2a (checkpoint 75, scale = 0,2)` cho Ngày 12. [Kết quả JSON](../results/day11/chien_e4_pid.json)
