# v10.1 — Bộ quan sát nhiệt 2 nút & Cảm biến hiện diện nhiệt Bayesian (`PhysicsOptimalPolicyV10`)

- **Mã nguồn sạch (đã tách theo module để học):** [final_solution/physics/](../../physics/controller.py) | [controller_v10.py](controller_v10.py) | [locked_v10_config.json](locked_v10_config.json)
- **Mã gốc nguyên bản (bất biến):** `temp/physics_controller_v10.py` (`SHA-256: 6fd20f2f74cc...`)

### Bước nhảy vọt từ `0.00974` → `0.00922` Public LB (`59368067`):
1. **Bộ quan sát 2-nút (Không khí + Khối nhiệt chậm `T_mass`) + Tái dựng `Q_hvac` chính xác (`use_two_node_observer`):**
   - Tách riêng nhiệt dung không khí ($12.06\ \text{W/(K}\cdot\text{m}^2)$) khỏi nhiệt dung tường/sàn chậm, tái dựng chính xác cân bằng năng lượng cuộn AHU + VAV reheat (gồm cả trần xả `308.15 K`) để thu về độ biến thiên nhiệt nội sinh `delta_Q` (Watt) với tỷ số tín hiệu/nhiễu (SNR) cao gấp `6×–20×` khi có 1 người ($70\ \text{W/người}$) vào/ra phòng!
2. **Cảm biến hiện diện nhiệt Bayesian (`use_thermal_occ_sensing`):**
   - Hoàn toàn hợp lệ (chỉ dùng `obs` hiện tại/quá khứ & `zone_map`), khớp bước thay đổi tổng người `dN = occ(t-1) - occ(t-2)` với xung nhiệt `±70 W` rơi vào `delta_Q` sau độ trễ 1 bước.
   - Theo dõi `arrived_upper` buổi sáng để phát hiện phòng không bao giờ có người đến (`~9.4%` ở tòa công suất 1 người/phòng) và buổi chiều giải phóng dần phòng đã về hết *trước khi* tính lệnh AHU/VAV/MPC/EOD → cắt bỏ làm mát/sưởi/thông gió cho phòng trống và **tắt hẳn AHU khi toàn bộ các phòng thuộc AHU đó đã trống**.
   - Bản `v10.1` (`v10_guarded_precool`) siết guard để `False Positive (FP)` trên `Val-Full` & `Holdout-10` về **`0` tuyệt đối**.
3. **Các guard tổng quát (`use_universal_kaggle_guards`) & ASHP phát hiện ở bước 2 (`use_exact_boiler_ashp_v10`):**
   - Đọc trực tiếp `comfort_mode_now`, `comfort_mode_soon` (phát hiện ngày lễ sớm 1h), setpoint riêng từng phòng, và hằng số carbon gas chính xác `0.181253 kg/kWh`.

### Kết quả đã xác minh:
- **`Val-Full (8,640 bước)`:** `0.006722` (`FP = 0`)
- **`Holdout-10 (8,640 bước)`:** `0.003459` (`FP = 0`)
- **Kaggle Public LB:** **`0.00922`** (`ref 59368067`) — **giảm 87.6% lỗi so với PID BTC (`0.07414`)**.
