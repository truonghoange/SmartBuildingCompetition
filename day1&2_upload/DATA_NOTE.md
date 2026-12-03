# Ghi chú dữ liệu Ngày 1–2 của Chiến

## Nguồn và phạm vi

Dữ liệu lấy từ các lượt chạy cục bộ bằng starter kit commit [`1fb7560`](https://github.com/smart-buildings-2026/starter-kit/commit/1fb75606d12e016463fbc63de704967c5b2bf9d5). Mỗi bước mô phỏng dài 5 phút. Lượt 288 bước dùng để kiểm tra môi trường chạy và các file log. Lượt 8.640 bước dùng để đối chiếu bộ điều khiển ở cùng thời lượng 30 ngày.

- `smoke_288_metrics.csv` có 2 dòng, gồm `pid_water` và `fixed_setpoint` trên `building_train_1/fairbanks_1`.
- `day2_e0_full_8640_metrics.csv` có 7 dòng. Fairbanks và Phoenix mỗi kịch bản có 2 bộ điều khiển. Singapore có thêm `pid` để so tác động của dải nhiệt ngoài giờ.
- `day2_singapore_comfort_by_hour.csv` có 24 dòng, mỗi dòng là một giờ mô phỏng trong ngày, cộng gộp qua 30 ngày của cặp `pid` và `fixed_setpoint` trên `building_train_1/singapore_8`.
- `day2_singapore_comfort_windows.csv` gộp cùng dữ liệu thành ba khung giờ. Tổng số bước của ba dòng là 8.640 cho mỗi bộ điều khiển.

Phạm vi là các lượt E0 trên Dev của Chiến. Bộ chấm độc lập của Châu, Val và Locked Hold-out thuộc các kết quả khác.

## Ngày 1 Đọc bộ điều khiển

- **`pid`** chọn dải tiện nghi trong giờ làm việc của ngày trong tuần và dải tiết kiệm ngoài giờ. AHU quyết định bật hoặc tắt theo nhiệt độ trung bình các khu nó phục vụ. Mỗi VAV chỉnh cửa gió theo độ lệch nhiệt của khu riêng. Van sưởi nhận lệnh mở hết khi khu thiếu nhiệt và đóng khi khu hết thiếu nhiệt. [`pid.py`](https://github.com/smart-buildings-2026/starter-kit/blob/1fb75606d12e016463fbc63de704967c5b2bf9d5/smart_buildings/baselines/pid.py)
- **`fixed_setpoint`** dùng lại logic của `pid` với dải tiện nghi áp dụng cả ngoài giờ. Đây là cặp đối chứng cho câu hỏi về dải nhiệt ngoài giờ. [`fixed_setpoint.py`](https://github.com/smart-buildings-2026/starter-kit/blob/1fb75606d12e016463fbc63de704967c5b2bf9d5/smart_buildings/baselines/fixed_setpoint.py)
- **`pid_water`** bổ sung điều chỉnh tỷ lệ gió hồi, mở van sưởi theo mức thiếu nhiệt và điều chỉnh nhiệt độ nước nóng theo tải. Hai cờ `USE_SENSOR_BAND` và `USE_WORST_ZONE` mặc định tắt ở bản đã đọc. [`pid_plus.py`](https://github.com/smart-buildings-2026/starter-kit/blob/1fb75606d12e016463fbc63de704967c5b2bf9d5/smart_buildings/baselines/pid_plus.py)
- **Đường truyền nhiệt.** AHU trộn gió ngoài với gió hồi và làm mát khi cần. VAV dùng nước nóng để sưởi lại gió trước khi đưa vào khu. Giới hạn nhiệt độ gió ra khi sưởi lại mặc định là `308.15 K` (35°C). Vì thế cần đọc cả nhiệt độ gió ra lẫn lưu lượng khi kiểm tra giả thuyết hạ áp suất quạt. [`air_handler.py`](https://github.com/smart-buildings-2026/starter-kit/blob/1fb75606d12e016463fbc63de704967c5b2bf9d5/smart_buildings/smart_control/simulator/air_handler.py), [`vav.py`](https://github.com/smart-buildings-2026/starter-kit/blob/1fb75606d12e016463fbc63de704967c5b2bf9d5/smart_buildings/smart_control/simulator/vav.py)

## Ngày 2 Kết quả E0

- **Fairbanks `building_train_1/fairbanks_1`.** Tổng reward của `pid_water` là −2607,41, của `fixed_setpoint` là −1381,65. Phần chênh lớn nhất là phạt tiện nghi.
- **Phoenix `building_train_2/phoenix_6`.** `pid_water` đạt −587,39, `fixed_setpoint` đạt −1836,84. Chi phí năng lượng đóng góp phần chênh lớn nhất.
- **Singapore `building_train_1/singapore_8`.** `fixed_setpoint` đạt −229,96, `pid_water` đạt −254,55 và `pid` đạt −271,45. So riêng `pid` với `fixed_setpoint`, tổng phạt giảm **15,28%**.

### Phạt tiện nghi theo giờ ở Singapore

Nguồn là `results/e0_full/building_train_1/singapore_8/{pid,fixed_setpoint}/reward_components.csv`. Hai chuỗi có cùng 8.640 dấu thời gian, từ `2023-11-26T06:05:00` đến `2023-12-26T06:00:00`. Phân nhóm theo giờ ghi trong log mô phỏng, giữ nguyên các ngày và giờ đã ghi. Mỗi khung gồm mốc bắt đầu và loại mốc kết thúc. Khung 19:00–06:00 đi qua nửa đêm.

- **06:00–08:00:** phạt tiện nghi từ **25,913 xuống 20,262**, giảm **5,651 điểm**, tương đương **17,85%** phần cải thiện tiện nghi toàn lượt.
- **08:00–19:00:** phạt tiện nghi từ **145,764 xuống 119,754**, giảm **26,010 điểm**, tương đương **82,15%** phần cải thiện tiện nghi. Đây là khung dài 11 giờ. Xét từng giờ, khung **06:00–07:00** có mức giảm lớn nhất, **4,800 điểm**.
- **19:00–06:00:** phạt tiện nghi ghi nhận bằng 0 ở cả hai lượt. Nhận xét này chỉ nói về thành phần tiện nghi. Chi phí năng lượng và phát thải dùng các cột riêng.

Như vậy mức giảm tiện nghi có xuất hiện đầu giờ sáng, đồng thời kéo dài sau 08:00. Hai file theo giờ dùng để kiểm tra thời điểm thay đổi. Muốn giải thích cơ chế ở từng phòng cần đối chiếu thêm nhiệt độ khu, lịch có người và trạng thái thiết bị.

## Cách đọc số

- `score_per_step = abs(avg_reward)`. Điểm càng thấp càng tốt. `total_reward` càng gần 0 càng tốt. So tổng reward giữa các lượt có cùng số bước.
- `comfort_loss = -0.6 × normalized_productivity_regret` ở mỗi bước. Các bảng cộng các giá trị này theo giờ hoặc khung giờ. `energy_loss` và `carbon_loss` ở bảng E0 là tổng của thành phần chuẩn hóa nhân trọng số 0,2 tương ứng. Các khoản phạt là điểm chuẩn hóa.
- `comfort_loss_reduction = pid_comfort_loss − fixed_setpoint_comfort_loss`. Số dương nghĩa là `fixed_setpoint` giúp giảm phạt tiện nghi. `share_of_net_comfort_reduction_pct` chia khoản giảm ở khung đó cho khoản giảm của toàn lượt.

## Cách chạy lại E0

Từ thư mục `starter-kit`, dùng Python trong môi trường của dự án. Các file gốc nằm dưới `results/<tên lượt>/<tòa nhà>/<thời tiết>/<bộ điều khiển>/`, cạnh thư mục `starter-kit`.

```powershell
python -m smart_buildings.evaluate --policies pid_water fixed_setpoint --buildings building_train_1 --weathers fairbanks_1 --steps 288 --results-dir ../results/e0_smoke
python -m smart_buildings.evaluate --policies pid_water fixed_setpoint --buildings building_train_1 --weathers fairbanks_1 --steps 8640 --results-dir ../results/e0_full
python -m smart_buildings.evaluate --policies pid_water fixed_setpoint --buildings building_train_2 --weathers phoenix_6 --steps 8640 --results-dir ../results/e0_full
python -m smart_buildings.evaluate --policies pid_water fixed_setpoint pid --buildings building_train_1 --weathers singapore_8 --steps 8640 --results-dir ../results/e0_full
```

Các bảng tổng hợp dùng `summary.json` từ những lượt trên. Bảng theo giờ dùng log từng bước của hai bộ điều khiển Singapore. Tổng điểm và tổng phạt tiện nghi của hai chuỗi đã được đối chiếu với `summary.json` trước khi phân nhóm. Bảng `baseline_returns.json` trong starter kit có lịch sử cập nhật sớm hơn các thay đổi mô phỏng ở bản `1fb7560`, nên các kết quả ở đây truy về lượt chạy cục bộ.
