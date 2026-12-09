# Day 14 — Phản biện chéo Báo cáo và ghi chú bảo vệ phần của Chiến

## 1. Biên bản phản biện chéo công thức, đơn vị và văn bản

Đã rà soát chéo `output/day14/Report.html`, `team_hvac/README.md` và các bảng CSV/JSON:

- **Công thức hàm reward (Mục 1 Báo cáo):** Bản viết tắt `r = 0,6 × regret − 0,2 × energy − 0,2 × carbon` đúng giá trị số vì tổng trọng số mặc định `0,6 + 0,2 + 0,2 = 1,0`; khi trình bày tổng quát nên nêu rõ phép chia cho `w_p + w_e + w_c` và cả ba hạng tử đều đã chuẩn hóa không thứ nguyên.
- **Đơn vị vật lý (`K`, `°C`, `Pa`, `W`, `kWh`):** Trần gió xả VAV `308,15 K (35 °C)` và phép chuẩn hóa nhiệt độ actor `(T − 295) / 5` (với `T` ở đơn vị `K` sau giải chuẩn hóa) đã nhất quán. Khi thuyết trình bảng CSV của Châu cần lưu ý: `ac_kwh` mang dấu âm theo quy ước nhiệt làm lạnh lấy ra của simulator, áp suất tĩnh thật tính bằng `Pa` (`200–2.000 Pa`) còn lệnh điều khiển gửi vào môi trường là số không thứ nguyên trong `[-1, 1]`.

## 2. Ghi chú vấn đáp bảo vệ (Phần Vật lý HVAC, PID & Optuna)

- **Câu 1 — Cơ chế AHU/VAV và vì sao hạ quạt mùa đông dễ thiếu nhiệt?**
  AHU chỉ trộn gió (tối đa `70%` gió hồi, tối thiểu `30%` gió ngoài) và làm lạnh bằng chiller (`COP = 3,5`); sưởi do van nước nóng `reheat` ở từng VAV đảm nhận. Vì nhiệt độ gió ra khỏi VAV bị chặn ở `308,15 K (35 °C)`, công suất sưởi cực đại vào phòng là $\dot{Q}_{\max} = \dot{m}_{\text{gió}} c_p (308,15 - T_{\text{phòng}})$. Hạ áp suất quạt giúp bớt điện quạt nhưng làm giảm lưu lượng $\dot{m}_{\text{gió}}$, khiến phòng không đủ nhiệt vào ngày cực lạnh.
- **Câu 2 — Vì sao `Precondition60PID` được khóa làm `PID_best` thay vì các luật khác?**
  Trên `Val-Full` (`10` kịch bản × `8.640` bước), `Precondition60PID` giảm `14,71%` so với `pid_water` (`0,059071` → `0,050382`), thắng `7/10` kịch bản và kịch bản xấu nhất chỉ tăng `1,78%`; sang `Hold-out` thắng cả `10/10` kịch bản (`−9,27%`). Nó bật dải tiện nghi sớm đúng `60` phút nhờ `comfort_mode_soon` để bù quán tính nhiệt đầu ca, tránh tốn điện cả đêm như `NoSetback` (`−11,62%`, xấu nhất `+29,74%`), tránh chạy quạt quá tải vì một phòng biên như `WorstZone` (`+59,31%`) và tránh tích nhiệt/dao động sau khi bật lại như `Shutdown` (`+22,14%`).
- **Câu 3 — Vì sao Optuna Trial 13 thắng trên Dev (`−20,77%`) nhưng thua trên Val-Full (`+5,16%`)?**
  Optuna tối ưu 6 tham số trên nền `ShutdownWithHeatingCapPID` trong `2.016` bước (7 ngày), bị kịch bản lạnh nặng điểm nhất `b1/fairbanks_1` chi phối (`HEATING_PRESSURE_CAP` và `zone_damper_full_k` chiếm `75,9%` độ quan trọng fANOVA). Khi sang `Val-Full` `8.640` bước (30 ngày, nhiều dịp cuối tuần), Trial 13 vẫn giảm `39%` ở `b8/fairbanks_8` nhưng tăng phạt `135%` ở `b7/singapore_6` vì chỉnh tham số không sửa được lỗi tích nhiệt của luật tắt đêm ở vùng nóng ẩm.
- **Câu 4 — Bão hòa van VAV (Day 7) và kết quả âm `E4_PID` (Day 11) cho thấy điều gì?**
  Trong giờ tiện nghi, `Precondition60PID` đã đặt van `reheat` sát biên `±1` ở `53%–98,5%` số mẫu, nên dư địa cho Residual PPO sửa thêm ở cấp VAV là hẹp nhưng ổn định (`−3,44%` trên Val-Full, `−2,02%` trên Hold-out). Khi thử `OccupiedQuantilePID (85%)` ở Ngày 11, điểm giảm sâu `28%–72%` ở Denver/Atlanta nhưng tăng phạt `72%–148%` ở Phoenix/Singapore do gió cấp chung quá lạnh làm các phòng nội khu mở `reheat` đốt nước nóng ngược lại chiller.
- **Câu 5 — Bằng chứng nào đảm bảo code nộp cuối an toàn và tái lập được?**
  Đã kiểm thử `51.840` bước trên đủ 6 tòa (`30`–`85` phòng): `0` lệnh `NaN` hay vượt `[-1, 1]`, không rò bộ nhớ. Chạy tái lập cô lập trên máy thứ hai của Chiến (`Python 3.12.10`, `NumPy 2.0.2`) khớp điểm mẫu với máy Hoàng (`Python 3.13.7`, `NumPy 2.2.6`) với độ lệch `0,0` và khớp lệnh `Final_Submission.ipynb` với sai số `0,0`.
