# Day 10 — Nhiệt động lực học, Ablation PID và rà soát an toàn Submission #3

## Nhiệt động lực học HVAC

Trong simulator, AHU chỉ trộn gió và làm lạnh (`COP = 3,5`), hồi gió tối đa `r_recirc ≤ 0,7` (luôn lấy ít nhất `30%` gió ngoài). Điện quạt cấp và thải tăng theo `P_fan = Q_total × P_static × (2 − r_recirc) / η_fan`.

Mỗi VAV chỉnh lưu lượng `Q_z = d_z × Q_max × sqrt(P_static / P_design)` (`d_z ≥ 0,1`) và sưởi lại bằng nước nóng. Gió ra VAV bị chặn trần ở **`308,15 K` (`35 °C`)**, nên công suất sưởi tối đa cấp cho phòng là `Q̇_heat,max = ρ_a × c_p,a × Q_z × (308,15 − T_z)`. Hạ áp suất quạt mùa đông tiết kiệm điện quạt nhưng làm giảm `Q_z`, gây thiếu nhiệt ngày cực lạnh. Ngoài giờ có người, phạt tiện nghi bằng `0` nhưng kết cấu sàn/tường tích hoặc mất nhiệt, tạo phạt lớn đầu ca sáng nếu không điều hòa sớm.

## Ablation tầng PID trên Val-Full và Hold-out

Điểm `LB Score = abs(mean_reward)` (thấp hơn tốt hơn) trên **Val-Full** (`10` kịch bản Tòa 7–8 × `8.640` bước):

- `pid_water` (E0) — `0,059071` (mốc đối chiếu).
- `E1a_sensor_band` — `0,058027` (`−1,77%`, thắng `5/10`, xấu nhất `+6,71%`).
- `E1a_no_setback` — `0,052206` (`−11,62%`, thắng `6/10`, xấu nhất `+29,74%`): giảm tích nhiệt đêm ở vùng nóng ẩm nhưng tốn năng lượng đêm ở vùng lạnh/ôn hòa.
- `E1a_no_setback_worst_zone` — `0,094106` (`+59,31%`, thắng `1/10`, xấu nhất `+149,76%`): chạy AHU theo một phòng lệch nhất làm nổ chi phí điện quạt.
- **`Precondition60PID` (E1b)** — **`0,050382`** (**`−14,71%`**, thắng **`7/10`**, xấu nhất **`+1,78%`**): bật dải tiện nghi sớm 60 phút theo `comfort_mode_soon`, được khóa làm `PID_best`.
- `ShutdownWithHeatingCapPID` (E1c) — `0,072147` (`+22,14%`, thắng `4/10`, xấu nhất `+164,64%`): tắt hẳn ngoài giờ gây dao động/mất tiện nghi đầu ca ở vùng nóng ẩm.
- `Optuna Trial 13` (E1d) — giảm `20,77%` trên Dev 7 ngày (`0,082119` → `0,065064`), nhưng đạt `0,062119` (`+5,16%`) trên Val-Full 30 ngày do không sửa được hạn chế cấu trúc của luật tắt đêm.

Trên **Hold-out** (`10` kịch bản Tòa 4–5 × `8.640` bước), `Precondition60PID` giảm điểm từ **`0,038582`** (`pid_water`) xuống **`0,035006`** (`−9,27%`, thắng **`10/10`** kịch bản); ghép thêm `E2a (checkpoint 75)` giảm tiếp `2,02%` xuống **`0,034299`** (tổng giảm `11,10%`). 

## Rà soát an toàn ứng viên nộp Kaggle (Submission #3)

Kiểm tra `NotebookResidualPolicy` (`Precondition60PID` + `actor_0075.json`, `vav_scale = 0,2`, SHA-256 `fb236867...`):

- **Mã nguồn:** Trọng số hữu hạn, `temperature_std > 0`, đầu ra actor qua `np.tanh`, phép chia economizer được chặn mẫu dương, kênh VAV khóa bằng `np.clip(..., -1, 1)`, `eco_temp_window` khôi phục trong `try ... finally`, không lưu danh sách tích lũy theo bước.
- **Kiểm thử 8.640 bước × 6 tòa (`51.840` bước, `30`–`85` phòng):** `0` lệnh `NaN`/`Inf`, `0` lệnh vượt `[-1, 1]`, `0` lệnh rời rạc ngoài `{0, 1}`, `0` lần rò `eco_temp_window`. Bộ nhớ `tracemalloc` từ bước `100` đến `8.640` chỉ lệch `−228` đến `+1.140` bytes (`≤ 1,14 KB`), đỉnh `106.020` bytes.
- **Simulator thật (`128` bước):** Sai số lệnh tối đa `0,0`; độ trễ P95 đạt `0,364 ms` (`denver_5`, 36 phòng) và `0,772 ms` (`phoenix_6`, 85 phòng).
- **Chích lỗi biên:** Gán `NaN` vào `1` cảm biến phòng làm đúng `2` kênh VAV của phòng đó ra `NaN`, không lan sang phòng khác; an toàn trên simulator chuẩn (luôn trả giá trị hữu hạn).
