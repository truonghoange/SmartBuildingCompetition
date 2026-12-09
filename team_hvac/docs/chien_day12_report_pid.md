# Day 12 — Kiểm tra tái tạo sau khóa mã và nội dung Báo cáo phần PID

## Kiểm tra tái tạo và khóa mã (Phần 1)

Đã kiểm tra sau Cổng G5 bằng script tự động: mã băm của `rule_pid.py`, `day4_pid.py`, `pid_best_locked.json`, `final/actor_numpy.json` và `Final_Submission.ipynb` đều khớp bản khóa G2/G5. Chạy lại `run_e1d_tune.py --trials 25` đọc đúng 25 trial từ SQLite, khớp Trial 13 (`0,065064`) và cả 6 tham số với sai số `0,0`. Đối chiếu `Final_Submission.ipynb` với pipeline local qua `128` bước trên `denver_5` và `singapore_8` cho sai số lệnh tối đa `0,0` (`< 1e-6`), độ trễ P95 dưới `0,49 ms`. [Script kiểm tra](../tools/day12_pid_repro_check.py) · [Biên bản JSON](../results/day12/chien_day12_repro.json)

## 2.2. Phương pháp điều khiển PID

Nhóm dùng `pid_water` của ban tổ chức làm mốc. Bộ điều khiển `Precondition60PID` kế thừa mốc này và thay đổi thời điểm áp dụng dải nhiệt tiện nghi. Ở mỗi bước, nó đọc hai tín hiệu lịch `comfort_mode_now` và `comfort_mode_soon`. Khi hiện tại còn ngoài giờ tiện nghi và lịch cho biết sau đúng 60 phút sẽ vào giờ tiện nghi, bộ điều khiển tạm dùng dải tiện nghi để tính lệnh ngay. HVAC có thêm thời gian đưa nhiệt độ phòng về dải mục tiêu trước giờ sử dụng. Lệnh sưởi hay làm mát vẫn phụ thuộc vào nhiệt độ đo được. [Mã `Precondition60PID` (dòng 65)](../controllers/rule_pid.py#L65)

Về mặt vật lý, công suất nhiệt luồng gió truyền vào phòng xấp xỉ $\dot{Q} = \dot{m}_{\text{gió}} c_p (T_{\text{cấp}} - T_{\text{phòng}})$. Trong mô phỏng, VAV có giới hạn mặc định `308,15 K` (`35 °C`) cho nhiệt độ gió ra khi sưởi lại. Khi đã chạm giới hạn này, giảm lưu lượng gió sẽ giảm công suất sưởi tối đa đưa vào phòng. Vì vậy, hạ áp suất quạt có thể giảm điện quạt, đồng thời làm giảm khả năng cấp nhiệt khi phòng cần sưởi nhiều. [Mô hình VAV (dòng 67)](https://github.com/smart-buildings-2026/starter-kit/blob/1fb75606d12e016463fbc63de704967c5b2bf9d5/smart_buildings/smart_control/simulator/vav.py#L67-L79)

## 4. Thực nghiệm tầng PID

Châu chấm độc lập trên Val-Full, gồm 10 kịch bản thuộc tòa 7–8, mỗi kịch bản `8.640` bước. Điểm càng thấp càng tốt. So với `pid_water` đạt `0,059071`, các biến thể cho kết quả sau:

- **E1a, dải nhiệt theo cảm biến từng phòng** — `0,058027`, giảm `1,77%`. Bản giữ dải tiện nghi cả ngoài giờ giảm `11,62%`. Khi thêm luật ưu tiên phòng lệch nhất vào bản này, điểm tăng `59,31%` so với `pid_water`.
- **E1b, chuẩn bị nhiệt trước 60 phút** — `0,050382`, giảm `14,71%`, thắng `7/10` kịch bản. Mức xấu đi lớn nhất là `1,78%`. Nhóm khóa `Precondition60PID` làm `PID_best` theo ngoại lệ G2 đã ghi nhận, vì mức cải thiện thiếu `0,29` điểm phần trăm so với ngưỡng `15%`.
- **E1c, tắt khi tòa trống kết hợp giới hạn áp suất khi sưởi** — `0,072147`, tăng `22,14%`.
- **E1d, Optuna Trial 13** — giảm `20,77%` trên Dev so với bản E1c dùng tham số mặc định. Trên Val-Full, Trial 13 đạt `0,062119`, cao hơn `5,16%` so với `pid_water`. Hai tỷ lệ dùng hai mốc so sánh khác nhau.

[Bảng Ablation của Châu](../../day5/output/val_full/val_full_8640_policy.csv) · [Kết quả Optuna trên Dev](../../results/e1d_dev/pid_optuna_candidate.json) · [Cấu hình PID đã khóa](../controllers/pid_best_locked.json)

## Thảo luận theo khí hậu

- **Fairbanks.** Giới hạn áp suất khi sưởi giảm tổng phạt khoảng `49%` trong lượt thử `2.016` bước ở tòa 1 (`0,378666` xuống `0,193035`). Trên Val-Full, `Precondition60PID` giảm điểm `4,29%` ở tòa 8 và tăng `1,78%` ở tòa 7. Ngay trong cùng khí hậu lạnh, hiệu quả của việc chuẩn bị nhiệt sớm thay đổi theo tòa. [Log Fairbanks trên Dev](../../results/e1a_fairbanks_pressure/building_train_1/fairbanks_1/pid_heating_pressure_cap/summary.json)
- **Phoenix.** Ở tòa 8, `Precondition60PID` giảm điểm `26,73%`. Điện quạt (`24.093` xuống `17.711 kWh`) và phạt tiện nghi trong giờ có người (`761,5` xuống `544,2`) cùng giảm trong lượt này.
- **Singapore.** Ở tòa 8, `Precondition60PID` giảm điểm `55,13%`. Trong ca phân tích riêng ở tòa 2, tỷ lệ phòng lệch dải hơn `1 K` từ `06:00` đến `09:00` sáng thứ Hai giảm từ `12,7%` xuống `5,9%` khi chuẩn bị nhiệt sớm. Với bản tắt HVAC khi tòa trống, tỷ lệ đó lên `69,5%`. Chuỗi nhiệt độ có dao động khi bật lại. Tích tụ sai số tích phân là một giả thuyết cần log trạng thái PID để xác nhận. [Điểm từng kịch bản Val-Full](../../day5/output/val_full/val_full_8640_scenario.csv) · [Phân tích đầu giờ](chien_day9_discussion.md)
