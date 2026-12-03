# Tổng hợp insight dữ liệu — Ngày 1–3 (Châu)

*30/11/2026 · Chi tiết, bảng số đầy đủ: `phan_tich_can_insight_validate.md`, `result_insight.md` (Ngày 1–2), `ket_qua_day3.md` (Ngày 3)*

**Cơ sở dữ liệu:** `starter-kit` commit `1fb7560` (giống hệt input Kaggle, 274/274 file). Bộ chấm khớp `run_policy()` của BTC (sai lệch = 0) và khớp Kaggle tới từng chữ số.
- 4 baseline (`bang_bang`, `fixed_setpoint`, `pid`, `pid_water`) × 20 kịch bản Dev (tòa 1, 2) + Val (tòa 7, 8) × **8640 bước (30 ngày)**.
- Log thiết bị HVAC + đổi seed: 3 policy × 10 kịch bản **Dev**.
- Ngày 3: chẩn đoán từng VAV (3 baseline × 2 kịch bản Dev tòa 2 × 8640 bước); E1a của Chiến: 5 biến thể × Val-Fast (2016 bước), 3 biến thể × Val-Full (8640 bước).
- Hold-out (tòa 4, 5) **chưa chạy** — khóa tới Ngày 10.

**Độ chắc:** 🟢 cao (cơ chế rõ, lặp lại nhiều kịch bản) · 🟡 trung bình (ít điểm / đo thô) · ⚪ quan sát

---

## A. Điểm mất ở đâu

| # | Insight | Số liệu | Độ chắc |
|---|---|---|---|
| A1 | **`pid_water` là baseline tốt nhất về trung bình**, nhưng không thắng mọi nơi | LB TB 20 kịch bản: `pid_water` **0,0675** < `pid` 0,0765 < `fixed_setpoint` 0,0822 < `bang_bang` 0,249. Val-Full `pid_water` = **0,0591** (mốc so sánh). Chọn đúng baseline cho từng kịch bản: 0,0556 (−17,7%) | 🟢 |
| A2 | **2/5 khí hậu chiếm 70% điểm phạt** | `pid_water`: Fairbanks **41%**, Phoenix **29%**, Singapore 11%, Denver 10%, Atlanta 9% | 🟢 |
| A3 | Phạt tiện nghi giờ làm là phần lớn nhất | TB 66–68% tổng phạt (31–98% tùy kịch bản); Fairbanks ~53% (năng lượng + carbon lớn) | 🟢 |
| A4 | **Phạt đến từ lệch vừa (1–5 K), trải rộng** — không phải vài sự cố | 64% phạt từ lệch 1–5 K; > 5 K chỉ 7%. 63% thời gian có người phòng nằm ngoài dải. Hàm phạt tuyến tính, không có vùng chết | 🟢 |
| A5 | Phạt **không tập trung** vào vài phòng/giờ | 10% phòng tệ nhất ≈ 24–28% phạt; 10% bước tệ nhất ≈ 27% | 🟢 |
| A6 | **Phạt dồn vào 08–15h** (giờ đông người), không phải đầu ca | 08–15h = 54% thời gian làm việc nhưng **76% phạt**; 06–08h chỉ 9% | 🟢 |
| A7 | Sáng thứ Hai không tệ hơn đáng kể | Phạt 06–09h thứ Hai / thứ Ba–Sáu ≈ 1,1 | 🟢 |
| A8 | Ngày lễ: lãng phí rõ nhưng nhỏ với điểm | `comfort_mode_now` = 1 vào ngày lễ dù 0 người; phạt/ngày lễ gấp 3–10 lần cuối tuần nhưng chỉ ~1,7% tổng phạt (xử lý tốt → LB −0,8%). Phát hiện được trong ngày qua cảm biến `num_occupants` | 🟢 |

## B. Vì sao mất điểm — 4 cơ chế

| # | Cơ chế | Bằng chứng (Dev) | Độ chắc |
|---|---|---|---|
| B1 | **Nhiệt độ nước nóng là "dao hai lưỡi"** | *Lạnh sâu (Fairbanks):* `pid_water` hạ nước (64 so với 77°C) → quạt bù gấp đôi (1.623 so với 838 Pa) → tỷ lệ gió ngoài cố định 30% nên hút gấp đôi gió −22°C → quạt ×2,3, gas ×1,6 mà vẫn lạnh hơn; `pid` tốt hơn ~2 lần ở `b1/fairbanks_1`. *Nóng (Singapore, Phoenix):* giữ nước nóng → bồn lên 77°C sau 1 tuần → đốt gas trong khi làm lạnh (sưởi ký sinh) → `fixed_setpoint` tệ dần ×3 dù thời tiết không đổi | 🟢 |
| B2 | **AHU bật/tắt gần như mỗi bước ở khí hậu nóng → dao động** | AHU đổi trạng thái ở 74–79% số bước có người (Phoenix, Singapore), ở **cả 3 baseline**; dao động tương quan 0,72–0,88 với thay đổi reheat/áp suất/AHU. Là chế độ vận hành thường trực, không phải sự cố → phải đổi **cấu trúc** điều khiển | 🟢 |
| B3 | **Quán tính vỏ ngoài quyết định chiến lược nào đúng** (hiệu ứng tương tác) | Chỉ số `ρ·cp/k`: tòa 1 (8,8) > 8 (3,6) > 2 (1,6) > 7 (0,7). Tòa nặng → giữ dải nhiệt (`fixed`) tốt hơn; tòa nhẹ → hạ dải đêm (`pid_water`) tốt hơn. Tương quan với tỷ lệ fixed/pid_water: −0,61 (20 kịch bản), **−1,00 trong từng khí hậu** Denver, Fairbanks, Phoenix. Không ảnh hưởng mức LB chung (≈ 0). Vật liệu **không có** trong metadata → policy phải tự ước lượng | 🟡 (4 tòa) |
| B4 | **Phòng tệ nhất phụ thuộc khí hậu** | Lạnh sâu/nóng khô: phòng **giáp tường ngoài** (tương quan +0,37 đến +0,85); ôn hòa: phòng **lớn** (+0,14 đến +0,80). Top phòng tệ trùng nhau giữa 3 baseline ở 18/20 kịch bản | 🟡 (đo "giáp ngoài" thô) |
| B5 | **Phòng lệch kinh niên phần lớn do LOGIC, không phải phần cứng** *(Ngày 3, chẩn đoán từng VAV)* | *Fairbanks (`b2`):* 43–46% độ lệch xảy ra khi **AHU tắt** dù phòng lạnh (AHU phục vụ phòng lạnh chỉ bật 2–28% giờ có người; bật lên thì phòng ấm thêm 3–7 K). Chỉ 2 phòng lớn nhất chạm **trần xả 35°C** vẫn thiếu nhiệt (≈ 10% độ lệch) — mọi VAV cùng lưu lượng tối đa 2,0 m³/s bất kể diện tích. *Phoenix:* 0% phần cứng; phòng tệ nhất **lật lạnh ↔ nóng** (~50/50), reheat còn mở khi phòng nóng (25–53% độ lệch) → vòng reheat/damper từng phòng **dao động (hunting)** | 🟡 (1 tòa, 2 khí hậu) |

## C. Quan hệ giữa các biến

| # | Insight | Số liệu | Độ chắc |
|---|---|---|---|
| C1 | **Tiện nghi và năng lượng không đánh đổi** giữa các policy | Tương quan +0,77; policy tốt nhất LB cũng tốt nhất về tiện nghi và năng lượng ở 16/20 kịch bản → điều khiển kém lãng phí cả hai. Đánh đổi chỉ có **tức thời** ở khí hậu ôn hòa | 🟢 |
| C2 | Độ lệch nhiệt độ TB khi có người ≈ phạt tiện nghi | Tương quan **0,99** → proxy rẻ, dễ hiểu | 🟢 |
| C3 | Số phòng không ảnh hưởng LB | −0,03 (trong khoảng 30–85 phòng) | 🟡 |
| C4 | Thời tiết chi phối phạt theo ngày **theo mùa, không theo tên thành phố** | Đoạn mùa sưởi (Fairbanks, Atlanta tháng 3, Denver tháng 11): lạnh hơn → phạt nhiều hơn (−0,54 đến −0,97); Phoenix/Singapore: nóng hơn → phạt nhiều hơn (+0,69 đến +0,86) | 🟢 |
| C5 | **Gas đi chủ yếu qua van reheat**, kể cả khí hậu nóng | Reheat ~ gas: +0,82 đến +0,92 ở Fairbanks, Phoenix, `b2/singapore_1` | 🟢 |
| C6 | `fixed_setpoint` "mua" tiện nghi bằng năng lượng ban đêm | Dùng 77% gas và 49% điện lúc vắng người (`pid_water`: 20% / 14%). Carbon ≈ 0,8–1,6 lần phạt năng lượng — không phải phần phụ | 🟢 |

## D. Insight về cách đánh giá

| # | Insight | Hệ quả |
|---|---|---|
| D1 | **`baseline_returns.json` của BTC đã cũ** (tạo trước bản sửa simulator 16/11): lệch −16% đến +155%, baseline tốt nhất đổi ở 7/20 kịch bản | Dùng bảng 8640 bước mới; không trích các số trong kế hoạch lấy từ file cũ ("4,55 lần", "`fixed` thắng 5/5 Singapore") |
| D2 | **Sàng lọc 7 ngày chọn sai policy tốt nhất** (TB 7 ngày chọn `fixed_setpoint`, 30 ngày là `pid_water`); chênh < 5% chỉ đúng 61% | Val-Fast chỉ để loại phương án tệ hơn > 20%; còn lại bắt buộc 8640 bước. 7 ngày = 7 ngày đầu của lượt 30 ngày (khớp tuyệt đối) nên chỉ cần chạy 30 ngày |
| D3 | Đổi seed: LB lệch 0,4–2,4%, **thứ hạng không đổi** (so cùng seed) | So theo cặp, cùng seed; thay đổi tuyệt đối < ~3% coi là nhiễu |
| D4 | Sai số phân rã ≈ 1,2e-7 = độ chính xác float32 | Đổi DoD thành sai số tương đối ≤ 2,4e-7 |
| D5 | Quan sát dạng hỗn hợp: nhiệt độ phòng đã chuẩn hóa `(T−295)/5`; nhiệt độ ngoài trời, nước, gió cấp là giá trị thô (K) | Kiểm tra code đặc trưng của PPO |
| D6 | Mọi episode bắt đầu Chủ nhật 06:00; 24/30 kịch bản có ngày lễ trong 30 ngày | Tách ngày lễ khi phân tích theo ngày/giờ; không giả định ngày đầu có người |
| D7 | **Tốt nhất trên Dev ≠ tốt nhất trên Val** *(Ngày 3)*: `no_setback + worst_zone` −29% trên Dev (1 kịch bản) → **+59%** Val-Full, quạt +270% | Kết luận từ 1–3 kịch bản Dev chỉ là giả thuyết; luôn chấm độc lập trên Val |
| D8 | **7 ngày đánh giá quá cao — lần 2** *(Ngày 3)*: `no_setback` −32% (Val-Fast) → −12% (Val-Full) | Củng cố D2 |

---

## E0. Kết quả thử nghiệm E1a (Ngày 3, chấm độc lập Val-Full 8640, mốc `pid_water` 0,0591)

| Luật | Val-Full | Kết luận |
|---|---|---|
| `USE_SENSOR_BAND` | −1,8% (chỉ 1 kịch bản thắng rõ) | Trung tính — dưới ngưỡng nhiễu 3% |
| `Worst-Zone` (mọi tổ hợp) | +8% đến +59%, quạt +76% đến +270% | **Bỏ** — khớp B5: lỗi nằm ở cấp phòng, luật cấp AHU làm phòng lạnh lạnh thêm, gây dao động 15 ↔ 30°C |
| `No-setback` (giữ dải ban ngày suốt đêm) | **−11,6%** nhưng thắng khí hậu nóng (Singapore −25/−61%, Phoenix tòa 8 −56%), thua mùa sưởi (Fairbanks +28/+30%, Atlanta +12/+24%) | **Có điều kiện** — giống `fixed_setpoint` (C6). Trên Dev: lợi chỉ khi đêm > 25°C, hại khi đêm < 0°C, ở giữa ≈ 0 → luật "bỏ setback khi OAT > ~15°C" ước lượng **−11% LB** trên Dev (kiểm tra chéo −11,1%); chờ code + chấm Val |

## E. Hàm ý — thứ tự ưu tiên

**Điều khiển:**
1. **Giảm độ lệch trung bình ở mọi phòng trong 08–15h** (A4–A6) — đòn bẩy rộng nhất; giữ nhiệt độ giữa dải.
2. **Chống bật/tắt AHU bằng thay đổi cấu trúc** ở khí hậu nóng (B2) — 29% phạt (Phoenix).
3. **Nhiệt độ nước theo nhiệt độ ngoài trời**, giới hạn quạt khi lạnh sâu (B1) — 41% phạt (Fairbanks), dư địa ước ~13% LB. **Kèm: không tắt AHU khi có phòng lạnh > 1 K trong giờ có người** (B5) — nhưng phải chấm LB vì quạt/gas tăng.
3b. **Chống hunting reheat/damper từng phòng** ở khí hậu nóng (B5) — đây là việc cấp VAV.
4. **Chiến lược đêm theo thời tiết + quán tính tòa** (B3, C6, E0): giữ dải đêm khi trời nóng, hạ dải khi trời lạnh — ngưỡng chọn trên Dev.
5. Không ưu tiên: sáng thứ Hai (A7), ngày lễ (A8), luật chỉ cho phòng tệ nhất (A5, E0 — Worst-Zone đã bị loại).

**Hướng tổng thể:** Residual PPO chỉ chỉnh van VAV **không chạm được** B1, B2 (cấp AHU/nước), nhưng **chạm được** phần hunting từng phòng ở Phoenix (B5). Controller v7c của Hoàng xử lý cả B1–B4 và ngày lễ → hợp lý dùng v7c làm nền, PPO tinh chỉnh độ lệch nhỏ theo phòng (A4) — sau khi chấm v7c độc lập trên Val-Full và ablation từng thành phần.

## F. Hạn chế
- Cơ chế (B1, B2, B4) kết luận trên **Dev (2 tòa)**; Val chỉ xác nhận xu hướng. B5 mới có 1 tòa (tòa 2), 2 khí hậu.
- B3 chỉ có 4 tòa — tương quan, chưa phải nhân quả (cần thử nghiệm đối chứng đổi vật liệu, hoặc Hold-out ở Ngày 10 để kiểm chứng dự đoán: tòa 5 giống tòa 8, tòa 4 ở giữa).
- Simulator cố định tỷ lệ gió ngoài 30%, lịch 6h–19h; tòa ẩn trên Kaggle có thể khác.
- Toàn bộ phân tích do AI thực hiện theo yêu cầu của Châu — cần tự kiểm lại và ghi nhật ký trước khi đưa vào báo cáo.
