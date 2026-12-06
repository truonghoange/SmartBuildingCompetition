# Day 6 — Phương pháp và thực nghiệm PID

## Phương pháp điều khiển

Bộ điều khiển `Precondition60PID` kế thừa `pid_water` của starter kit. Ở mỗi bước mô phỏng, nó đọc `comfort_mode_now` và `comfort_mode_soon`. Tín hiệu thứ hai cho biết thời điểm sau đúng 60 phút có thuộc giờ tiện nghi hay không. Khi hiện tại còn ngoài giờ tiện nghi và tín hiệu sau 60 phút bật, policy tạm áp dụng dải nhiệt tiện nghi để tính lệnh cho bước hiện tại. Ở các bước khác, policy dùng lịch điều khiển gốc. Luật này cho HVAC thêm thời gian đưa phòng về dải mục tiêu trước giờ sử dụng. Lệnh thực tế vẫn phụ thuộc vào nhiệt độ và trạng thái hệ thống. [Mã policy](../controllers/rule_pid.py)

VAV điều chỉnh lưu lượng gió và có thể sưởi lại luồng gió cấp. Công suất nhiệt do gió cấp truyền vào phòng xấp xỉ `Q̇ = ṁ_air × c_p × (T_cấp − T_phòng)`. Mô hình mặc định giới hạn nhiệt độ gió ra của VAV khi sưởi lại ở **308,15 K (35 °C)**. Khi đạt giới hạn này trong chế độ sưởi, lưu lượng thấp hơn làm giảm công suất nhiệt tối đa đưa vào phòng. Vì vậy, khi đánh giá luật hạ áp suất sưởi, cần đối chiếu đồng thời lưu lượng, nhiệt độ và các thành phần phạt. [Mô hình VAV](https://github.com/smart-buildings-2026/starter-kit/blob/1fb75606d12e016463fbc63de704967c5b2bf9d5/smart_buildings/smart_control/simulator/vav.py)

## Tinh chỉnh và độ nhạy trên Dev

Chiến chạy Optuna TPE với **6 tham số và 25 trial** trên 5 kịch bản Dev, mỗi kịch bản **2.016 bước**. Mục tiêu là trung bình của trị tuyệt đối reward trung bình theo bước của từng kịch bản. Điểm thấp hơn là tốt hơn. Mốc đối chứng là bộ điều khiển tắt khi tòa trống và giới hạn áp suất sưởi với tham số mặc định. Trial 13 giảm điểm từ **0,082119** xuống **0,065064**, tương đương **20,77%**. Phoenix, Fairbanks và Singapore đóng góp lần lượt **47,5%**, **32,3%** và **22,4%** vào mức giảm ròng. Điểm phạt ở Denver và Atlanta tăng nhẹ về giá trị tuyệt đối, làm giảm một phần mức cải thiện trung bình. [Cấu hình Trial 13 và điểm theo kịch bản](../../results/e1d_dev/pid_optuna_candidate.json)

Phân tích fANOVA với seed 42 trên 25 trial ước tính mức quan trọng của sáu tham số theo thứ tự giảm dần:

- Trần áp suất quạt khi sưởi (`HEATING_PRESSURE_CAP`), **44,0%**.
- Ngưỡng độ lệch nhiệt để mở hết cửa gió VAV (`zone_damper_full_k`), **31,9%**.
- Dải thiếu nhiệt tương ứng với thành phần nhu cầu nước nóng tối đa (`RESET_FULL_K`), **7,4%**.
- Ngưỡng thiếu nhiệt để mở hết van sưởi lại (`REHEAT_FULL_K`), **7,0%**.
- Phân vị tải sưởi giữa các AHU (`RESET_EFFORT_QUANTILE`), **5,5%**.
- Trọng số tải sưởi của AHU trong điều khiển nước nóng (`RESET_EFFORT_WEIGHT`), **4,2%**.

Hai tham số đầu chiếm khoảng **75,9%** tổng mức quan trọng ước tính. Kết quả mô tả độ nhạy trên các trial và khoảng tham số đã khảo sát trên Dev. [Lịch sử 25 trial](../../results/e1d_dev/optuna_trials.csv) · [Script tối ưu](../run_e1d_tune.py)

## Kết quả Val-Full và quyết định khóa

Châu đánh giá độc lập trên **10 kịch bản thuộc tòa 7–8, mỗi kịch bản 8.640 bước**. So với `pid_water` (**0,059071**), bản giới hạn áp suất với tham số mặc định đạt **0,072147**, tăng **22,14%**, còn Trial 13 đạt **0,062119**, tăng **5,16%**. `Precondition60PID` đạt **0,050382**, giảm **14,71%**, thắng **7/10** kịch bản và có mức tăng điểm phạt lớn nhất **1,78%**. Kết quả Val-Full ủng hộ việc dùng quy tắc điều hòa trước giờ làm PID nền cho thí nghiệm PPO. [Báo cáo Val-Full của Châu](../../day5/output/reports/ket_qua_day5_val_full.md)

Nhóm khóa `Precondition60PID` làm `PID_best`. File cấu hình ghi ngoại lệ G2 đã được Hoàng duyệt vì mức cải thiện trung bình thiếu **0,29 điểm phần trăm** so với ngưỡng 15%, trong khi mức xấu đi lớn nhất theo kịch bản vẫn dưới 3%. [Cấu hình PID đã khóa](../controllers/pid_best_locked.json)

## Phân công

Chiến triển khai các biến thể PID, chạy thí nghiệm trên Dev và tinh chỉnh tham số bằng Optuna. Châu đánh giá độc lập trên Val-Full. Kết quả và cấu hình khóa được dùng để bàn giao PID nền cho Hoàng.
