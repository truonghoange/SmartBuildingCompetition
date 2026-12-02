# Kết quả Ngày 3 — Châu (Critical Points bộ 1 + chấm E1a)

*30/11/2026 · Dữ liệu: log E1a của Chiến (`Train_Log_E1A.zip`, Dev, 2016 bước) + lượt chạy của Châu (Dev, Val-Fast, Val-Full)*

## 0. Tình trạng

| Việc Ngày 3 | Trạng thái |
|---|---|
| (1) Critical Points bộ 1 — baseline (`pid_water`, `fixed_setpoint`, `pid`), tòa 85 phòng, 8640 bước | ✅ `fig_day3_cp1_*.png`, `day3_cp1_metrics.csv` |
| (1) Critical Points bộ 1 — thêm các biến thể E1a (từ log Chiến) | ✅ `fig_day3_e1a_*.png`, `e1a_dev_table.csv` |
| Kiểm tra log của Chiến | ✅ Tổng reward `pid_water` khớp tuyệt đối với bộ chấm của Châu (3/3 kịch bản); nhiệt độ phòng khớp tuyệt đối sau khi dịch 1 bước (log Chiến ghi nhiệt độ *trước* bước) |
| Khung chấm Ablation `day3_ablation.py` | ✅ Tự kiểm tra: policy nạp từ file ngoài cho kết quả trùng tuyệt đối `--builtin pid_water` (5/5); khớp số Ngày 2 |
| Mốc Ablation: baseline trên Val-Fast 2016 + `pid_water` Val-Full 8640 | ✅ Val-Full `pid_water` = **0,0591** (khớp bảng chính thức) |
| (2) **Chấm độc lập E1a trên Val-Fast / Val-Full** | ✅ Nhận `rule_pid.py` (`Parameters.zip`); tái hiện số Dev của Chiến **khớp tuyệt đối 5/5**; chấm Val-Fast 5 biến thể + Val-Full 8640 cho 3 biến thể → **mục 5** |

## 1. E1a trên Dev (log Chiến, 2016 bước) — so với `pid_water`

| Kịch bản | `sensor_band` | `worst_zone` | `sensor_band + worst_zone` | `no_setback` | `no_setback + worst_zone` |
|---|---|---|---|---|---|
| `b1/singapore_8` (39 phòng) | −13,9% | **+17,0%** | **+81,0%** | −19,0% | **−28,8%** |
| `b2/singapore_1` (85 phòng) | — (thiếu) | −0,8% | — (thiếu) | −1,7% | +2,2% |
| `b2/phoenix_6` (85 phòng) | +0,03% | — (thiếu) | — | — (thiếu) | — (thiếu) |

(âm = tốt hơn; chênh < ~3% coi là nhiễu theo insight D3)

### Nhận xét
1. **Kết quả chỉ mạnh ở tòa 1** (−14% đến −29%); ở tòa 2 mọi biến thể nằm trong vùng nhiễu (±2%). Phoenix chỉ có `sensor_band`, và biến thể này không đổi gì (+0,03%). → **Chưa thể kết luận cho Phoenix**, vì ma trận 2×2 chưa chạy.
2. **Đúng như dự đoán từ insight B3 (quán tính vỏ ngoài).** Tòa 1 nặng nhất (`ρ·cp/k` = 8,8) nên giữ dải nhiệt ban đêm (`no_setback`) có lợi. Tòa 2 nhẹ (1,6) nên gần như không có tác dụng. Val có tòa 7 rất nhẹ (0,7) và tòa 8 trung bình (3,6) → **dễ không lặp lại trên Val**.
3. **`no_setback` mua tiện nghi bằng năng lượng ban đêm:** phạt năng lượng lúc vắng người tăng gấp 2,9–3,7 lần (b1: 1,98 → 5,74 / 7,27). Đây chính là kiểu thay đổi mà **7 ngày đánh giá quá cao**. Ví dụ ở Val-Fast 2016, `fixed_setpoint` tốt hơn `pid_water` −33%, nhưng ở 30 ngày lại thua (insight D2).
4. **Worst-Zone gây mất ổn định.** Ở `b1/singapore_8`, từ ngày thứ 2 nhiệt độ phòng dao động **15 ↔ 30°C** (`worst_zone`, `sensor_band + worst_zone`). `no_setback + worst_zone` cũng bắt đầu dao động như vậy vào chiều ngày thứ 3. AHU bật nhiều hơn (75–88% so với 60%), chênh nóng–lạnh tăng 2,7 → 4,3–6,9 K. → Kết quả tốt sau 7 ngày của `no_setback + worst_zone` **có rủi ro sụp ở 30 ngày**.
5. `sensor_band` không làm điện quạt hay AHU tệ đi. Đây là thay đổi "an toàn" duy nhất, nhưng tác dụng chỉ thấy ở tòa 1.

### Đề xuất quyết định từ Dev (ĐÃ THAY bằng kết quả Val ở mục 5)
| Luật | Đề xuất |
|---|---|
| `USE_SENSOR_BAND` | Ứng viên → chấm Val-Fast, rồi Val-Full 8640 |
| `Worst-Zone` (đơn lẻ, hoặc kèm `sensor_band`) | **Bỏ**: tệ hơn +17% / +81% và gây dao động |
| `No-setback` (bỏ Eco Setback) | Ứng viên, nhưng **bắt buộc Val-Full 8640** (rủi ro D2 + B3) |
| `No-setback + Worst-Zone` | Chỉ giữ nếu Val-Full 8640 tốt hơn **và** không dao động sau ngày 7 |

## 2. Critical Points bộ 1 — baseline, tòa 85 phòng (8640 bước, Dev)

| Kịch bản | Policy | LB | Lệch TB (K) | Chênh nóng–lạnh (K) | AHU đổi trạng thái (% bước có người) |
|---|---|---|---|---|---|
| `phoenix_6` | `pid_water` | 0,068 | 0,91 | 8,3 | 81% |
| | `fixed_setpoint` | 0,213 | 1,98 | 14,6 | 79% |
| | `pid` | 0,102 | 1,45 | 12,0 | 81% |
| `singapore_1` | `pid_water` | 0,027 | 0,39 | 3,3 | 81% |
| | `fixed_setpoint` | 0,057 | 0,63 | 6,3 | 83% |
| `fairbanks_2` | `pid_water` | 0,090 | 1,45 | 16,7 | 64% |
| | `fixed_setpoint` | 0,095 | 1,45 | 17,5 | 74% |
| | `pid` | 0,089 | 1,53 | 17,5 | 76% |

- **Phoenix:** cùng lúc có phòng nóng ~30°C và phòng lạnh 15–21°C trong giờ có người. Một nhiệt độ gió cấp chung cho cả AHU không thỏa được cả hai đầu → luật chỉ nhìn phòng nóng nhất (Worst-Zone) sẽ làm phòng lạnh lạnh thêm (khớp với kết quả E1a ở trên).
- **Fairbanks:** 4 phòng (`room_9`, `room_26`, `room_49`, `room_19`) lạnh kinh niên 12–16°C với **cả 3 baseline**, chiếm ~20% độ lệch của cả tòa; `room_22` nóng ~27,7°C liên tục. → **Chẩn đoán ở mục 2b: chủ yếu do AHU tắt (logic); chỉ 2 phòng lớn là giới hạn phần cứng.**
- AHU đổi trạng thái ~80% số bước có người ở cả 3 baseline (khớp insight B2).

## 2b. Chẩn đoán từng VAV — phòng lệch do phần cứng hay do logic? (Dev, 8640 bước, 3 baseline)

Mỗi bước có người, mỗi phòng lệch > 0,5 K được gán 1 nguyên nhân: AHU tắt (`no_air`); reheat 100% và chạm trần xả 35°C (`cap_35C`); reheat chưa mở hết (`logic_reheat`); reheat đang mở khi phòng nóng (`reheat_on`); ... (`day3_vav_diag.py`, `day3_vav_analysis.py`).

**Tỷ trọng độ lệch theo nguyên nhân (% tổng độ lệch khi có người):**

| Kịch bản | Policy | Lạnh: AHU tắt | Lạnh: trần 35°C | Lạnh: reheat chưa mở hết | Nóng: AHU tắt | Nóng: reheat đang mở |
|---|---|---|---|---|---|---|
| `fairbanks_2` | `pid_water` | **43%** | 15% | 6% | **32%** | 0% |
| | `pid` | **46%** | 2% | 9% | **34%** | 5% |
| | `fixed_setpoint` | **46%** | 1% | 5% | **41%** | 3% |
| `phoenix_6` | `pid_water` | 0% | 0% | **36%** | 25% | **25%** |
| | `pid` | 0% | 0% | **30%** | 13% | **48%** |
| | `fixed_setpoint` | 0% | 0% | **33%** | 8% | **53%** |

### Kết luận

1. **Fairbanks: phòng lạnh kinh niên chủ yếu do AHU tắt, phần cứng chỉ là phần nhỏ.** Đây là **sửa lại** giả thuyết "giới hạn phần cứng" ở mục 2.
   - AHU phục vụ 4 phòng lạnh chỉ bật 2–28% thời gian có người (cả tòa: 24–35%). AHU tắt thì phòng chỉ còn 12–15°C. AHU bật thì phòng lên 16–22°C.
   - `room_9` và `room_19` (phòng nhỏ): khi AHU bật thì gần đạt dải (19,6–21,7°C) → **lỗi logic bật AHU**.
   - `room_26` và `room_49` (2 phòng **lớn nhất**, 6486 và 4046 ô): AHU chạy liền ≥ 1 giờ vẫn chỉ 14,8–16,7°C, gió xả đã chạm 35°C → **giới hạn phần cứng thật**. Mọi VAV có cùng lưu lượng tối đa 2,0 m³/s, bất kể diện tích phòng.
   - `room_22` (phòng trong, lớn) nóng 28°C khi AHU tắt, vì thiếu gió thông thoáng. AHU chạy ≥ 1 giờ thì xuống 21,6°C → logic.
   - Với `pid` và `fixed_setpoint`, mỗi lần AHU bật kéo dài tối đa 25–30 phút. `pid_water` giữ được tới 4 giờ, đó cũng là lý do duy nhất nó chạm trần 35°C nhiều hơn (15%).
2. **Phoenix: 100% do logic, không có giới hạn phần cứng.**
   - Các phòng tệ nhất **lật qua lại** giữa lạnh và nóng (~50% / 50% số bước lệch). Khi lạnh thì reheat chưa mở hết; khi nóng thì reheat vẫn còn mở (sưởi ký sinh, 25–53% độ lệch) → vòng điều khiển reheat/damper từng phòng **dao động (hunting)**.
   - Cộng thêm phần AHU tắt khi phòng nóng (8–25%), đúng cơ chế B2.
3. **Phòng giáp tường ngoài tệ hơn ở cả 2 khí hậu.** Tương quan tỷ lệ giáp ngoài với % thời gian lạnh: +0,86 đến +0,90 (Fairbanks). Với độ lệch TB: +0,68 đến +0,80 (Phoenix). Củng cố insight B4. Diện tích phòng ảnh hưởng yếu (|ρ| ≤ 0,24 với độ lệch TB).

### Hệ quả cho điều khiển
- **Fairbanks:** đòn bẩy lớn nhất là **giữ AHU chạy khi có phòng lạnh trong giờ có người**, không phải ép quạt hay nước. Trần 35°C chiếm 1–15% độ lệch, chủ yếu ở 2 phòng lớn (2 phòng này ~10% độ lệch của tòa).
  - Lưu ý cho M3: hạ áp suất quạt sẽ làm giảm lưu lượng, nên 2 phòng lớn càng thiếu nhiệt.
  - Lưu ý về năng lượng: AHU chạy nhiều hơn thì quạt và gas tăng, nên cần chấm LB thực tế.
- **Phoenix:** cần **chống hunting từng phòng**: hysteresis/deadband cho reheat, khóa reheat khi phòng đã trên điểm giữa dải. Đây là việc ở cấp VAV, nên **PPO residual từng phòng hoặc luật VAV mới chạm được**, còn luật cấp AHU (Worst-Zone) thì không.
- Chiến nên đưa vào E1b/E1c: (a) luật "AHU không được tắt khi có phòng lệch lạnh > 1 K và có người"; (b) khóa reheat khi phòng nóng (E1c đã có trong kế hoạch).

## 3. Mốc Ablation (Châu chạy)

| Split | Policy | LB TB | so với `pid_water` | Điện quạt so với `pid_water` | Kết luận tự động |
|---|---|---|---|---|---|
| Val-Fast 2016 | `pid_water` | 0,0733 | — | — | mốc |
| Val-Fast 2016 | `fixed_setpoint` | 0,0490 | −33% (thắng 3/5) | −44% | "ứng viên" — **nhưng ở 8640 bước lại thua** (0,0822 so với 0,0675) → ví dụ sống cho D2 |
| Val-Fast 2016 | `pid` | 0,0991 | +35% | +40% | bỏ |
| **Val-Full 8640** | `pid_water` | **0,0591** | — | — | **mốc quyết định** |

## 4. Còn thiếu từ Chiến
1. Ma trận E1a trên Dev chưa đủ (Phoenix chỉ có `sensor_band`). Không còn cần cho quyết định E1a, vì Val đã trả lời.
2. Kết quả M3 (Fairbanks, áp suất quạt).
3. `best_optuna_params.json` (pilot 5 trials) **chưa chấm**: file ghi rõ "không dùng cho E1a". Chờ ứng viên E1d chính thức.

## 5. Bảng Ablation dòng 1–2 — E1a chấm độc lập trên Val (Châu)

**Kiểm tra trước khi chấm:** chạy lại `rule_pid.py` trên `b1/singapore_8` (2016 bước) cho tổng reward trùng tuyệt đối 5/5 với log của Chiến → bộ chấm và code giống nhau.

### Val-Fast (5 kịch bản × 2016 bước) — sàng lọc
| Biến thể | Dev (Chiến, singapore_8) | Val-Fast so với `pid_water` | Điện quạt | Kết luận |
|---|---|---|---|---|
| `sensor_band` | −14% | +4,6% | +5% | không cải thiện |
| `worst_zone` | +17% | +8,1% | **+76%** | **BỎ** (nổ quạt) |
| `sensor_band + worst_zone` | +81% | +15,9% | **+87%** | **BỎ** (nổ quạt) |
| `no_setback` | −19% | **−31,8%** | −34% | ứng viên → Val-Full |
| `no_setback + worst_zone` | **−29%** | **+54,6%** | **+232%** | **BỎ** |

### Val-Full (10 kịch bản × 8640 bước) — quyết định. Mốc `pid_water` = **0,0591**
| Dòng | Biến thể | LB TB | so với `pid_water` | Thắng | Kịch bản tệ nhất | Điện quạt | Kết luận |
|---|---|---|---|---|---|---|---|
| 1 | `USE_SENSOR_BAND` | 0,0580 | −1,8% | 5/10 | +6,7% | −2% | **TRUNG TÍNH**: chỉ `b8/singapore_7` −22,6%, 9 kịch bản còn lại trong ±7%, phần lớn ±1% |
| 2a | `no_setback` (bỏ Eco Setback) | **0,0522** | **−11,6%** | 6/10 | **+29,7%** | −12% | **GIỮ CÓ ĐIỀU KIỆN**: xem bên dưới |
| 2b | `no_setback + worst_zone` | 0,0941 | +59,3% | 1/10 | +150% | **+270%** | **BỎ** |
| 2c | `worst_zone`, `sensor_band + worst_zone` | — | — | — | — | — | BỎ ngay ở Val-Fast (nổ quạt) |

**`no_setback` theo từng kịch bản (Val-Full):**

| | Atlanta | Denver | Fairbanks | Phoenix | Singapore |
|---|---|---|---|---|---|
| Tòa 7 | **+24,1%** | −0,4% | **+27,9%** | −0,7% | **−24,6%** |
| Tòa 8 | **+12,3%** | −0,7% | **+29,7%** | **−55,6%** | **−61,0%** |

### Nhận xét
1. **Worst-Zone bị loại ở mọi tổ hợp.** Điện quạt +76% đến +270%. Riêng `no_setback + worst_zone` tốt nhất trên Dev (−29%) nhưng tệ nhất trên Val (+59%). Có 3 phía cùng xác nhận: Critical Points (dao động 15 ↔ 30°C), chẩn đoán VAV (lỗi nằm ở cấp phòng, không ở cấp AHU) và Val.
2. **`sensor_band` không có tác dụng thật.** Mức −1,8% nằm trong vùng nhiễu (< 3%) và đến từ 1 kịch bản. Kết quả −14% trên Dev là do tòa 1.
3. **`no_setback` là con dao hai lưỡi theo khí hậu, giống `fixed_setpoint`.**
   - Thắng lớn ở khí hậu nóng ẩm/nóng: Singapore −25% / −61%, Phoenix tòa 8 −56%.
   - Thua ở khí hậu có mùa sưởi: Fairbanks +28% / +30%, Atlanta +12% / +24%.
   - Mức −11,6% trung bình phần lớn nhờ `b8/phoenix_4` (0,153 → 0,068).
   - Phạt năng lượng lúc vắng người tăng gấp 3,2 lần (430 → 1390), nhưng phạt tiện nghi giảm 23% và năng lượng lúc có người giảm 52%.
   - Cơ chế có thể là: giữ dải ban ngày suốt đêm → AHU không phải kéo nhiệt lớn mỗi sáng khi trời nóng; khi trời lạnh thì sưởi suốt đêm tốn gas. *Giả thuyết, chưa kiểm.*
4. **7 ngày đánh giá quá cao:** `no_setback` từ −31,8% (Val-Fast) xuống còn −11,6% (Val-Full). Đây là ví dụ thứ hai cho insight D2, sau `fixed_setpoint`.

### Đề xuất (chờ nhóm chốt)
- **Không đưa `no_setback` vào `PID_rule_v1` dưới dạng luật toàn cục.** Nó thua tới 30% ở 4/10 kịch bản Val; tòa ẩn trên Kaggle có thể nghiêng về phía thua.
- Hướng hợp lý hơn: **setback có điều kiện theo thời tiết** (vd giữ dải ban đêm khi nhiệt độ ngoài trời cao, vẫn hạ dải khi trời lạnh). Nhưng luật phải được **thiết kế và tune trên Dev** (chạy `no_setback` 8640 bước trên 10 kịch bản Dev). **Không được chọn ngưỡng dựa trên bảng Val ở trên**, vì như vậy Val không còn là tập kiểm tra độc lập.
- `sensor_band`: không giữ (không có tác dụng). Có thể bật nếu không tốn gì, nhưng không ghi là cải thiện.

## 6. Thiết kế luật "setback theo thời tiết" — CHỈ từ Dev (10 kịch bản × 8640 bước)

**Dev, chạy cả lượt:** `no_setback` cho LB **+0,7%** so với `pid_water` (0,0760), thắng 6/10 kịch bản, điện quạt +16%.
- Thắng: Phoenix −47% / −25%, Singapore −10% / −16%.
- Thua: Fairbanks +21% / +28%, Denver tòa 2 +7%.
- Cùng kiểu với Val, nhưng trên Dev lợi và hại triệt tiêu nhau.

**So cặp theo từng khối ngày** (19:00 → 19:00, cùng kịch bản, cùng thời tiết; Δ > 0 là `no_setback` tốt hơn):

| Nhiệt độ ngoài trời TB ban đêm | Số khối | Σ Δ reward | % khối `no_setback` thắng |
|---|---|---|---|
| < −10°C | 41 | **−639** | 12% |
| −10 đến 0°C | 23 | −73 | 26% |
| 0 đến 25°C | 119 | ≈ +5 (gần 0) | 56–68% |
| 25 đến 30°C | 64 | +148 | 70% |
| > 30°C | 43 | **+578** | 72% |

- **Lợi ích chỉ có khi đêm nóng (> 25°C). Tác hại chỉ có khi đêm lạnh dưới 0°C.** Ở giữa hai mức này, setback hay không gần như không khác nhau.
- Khi đêm nóng: giữ dải suốt đêm giúp giảm phạt tiện nghi (+405) và cả năng lượng (+173). Lý do có thể là không phải kéo nhiệt lớn mỗi sáng.
- Khi đêm lạnh sâu: sưởi suốt đêm tốn năng lượng (−785).

**Quét ngưỡng (ước lượng):** luật "bỏ setback khi OAT đêm > T" cho LB khoảng **−11%** so với `pid_water` trên Dev. Mức này **gần như không đổi với mọi T từ −5°C đến 25°C** (−11,0% đến −11,3%). So sánh: luôn bỏ setback chỉ được −0,3%.
- **Kiểm tra chéo bỏ-1-kịch-bản** (chọn T trên 9 kịch bản, áp lên kịch bản thứ 10): **−11,1%**. T được chọn = 5°C ở 9/10 lần.
- **Ngưỡng đề xuất: T ≈ 15°C**, nằm giữa vùng phẳng 0–25°C. Lý do: Dev không có đủ đêm 10–25°C có hiệu ứng để xác định chính xác, nên chọn giữa vùng cho an toàn với tòa ẩn.

⚠️ **Đây là ước lượng.** Phép so cặp theo khối bỏ qua tác động lan sang ngày hôm sau, và luật thật quyết định theo từng bước chứ không theo TB đêm. Cần làm tiếp:
1. Code luật (Chiến, E1b/E1c): trong giờ eco, nếu OAT hiện tại > T thì dùng `comfort_temp_window`, ngược lại dùng `eco_temp_window`. Có thể thêm trễ (hysteresis) ±2 K để tránh đổi qua lại.
2. Châu chấm: Dev 8640 (xác nhận ước lượng) → Val-Full 8640 (một lần, không chỉnh T theo Val).

Ngưỡng được chọn **hoàn toàn trên Dev**, chưa nhìn nhiệt độ của Val, nên Val vẫn là tập kiểm tra độc lập.

## File
- `server_out/day3/`: `fig_day3_cp1_{phoenix_6,singapore_1,fairbanks_2,dist}.png`, `day3_cp1_metrics.csv`
- `server_out/day3/e1a_dev/`: `fig_day3_e1a_{singapore_8,singapore_1,phoenix_6,dist}.png`, `e1a_dev_table.csv`, `e1a_check.csv`
- `server_out/day3/ablation/`: `ablation_table.csv` + `<biến thể>/<split>_<bước>/{per_scenario.csv, manifest.json}`
- `server_out/day3/nosetback_dev/`: `blocks.csv`, `by_bin.csv`, `threshold_scan.csv`, `loso.csv`, `fig_nosetback_dev.png`
- `server_out/day3/vav/`: `vav_cause.csv`, `vav_chronic_rooms.csv`, `vav_area_vs_dev.csv`, `static_*.csv`
- Code: `server_scripts/day3_ablation.py`, `day3_critical_points.py`, `day3_e1a_dev_analysis.py`, `day3_vav_diag.py`, `day3_vav_analysis.py`, `day3_nosetback_dev_analysis.py`, `selftest_ext_policy.py`
