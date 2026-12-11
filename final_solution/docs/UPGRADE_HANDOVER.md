# Bàn giao nâng cấp sau mốc `0.00916` (Submission `59570854`)

Tài liệu này tóm tắt hiện trạng mã nguồn, các thử nghiệm đã làm gần nhất (kèm lý do không tăng điểm LB) và các hướng nâng cấp còn dư địa thật để người tiếp nhận có thể bắt tay vào làm ngay, tránh lặp lại các hướng đã bão hòa.

---

## 1. Mốc hiện tại & Lệnh kiểm tra nhanh

- **Code chính thức của bản `0.00916` Public LB (`ref 59570854`)**: nằm gọn trong `final_solution/` (tách sạch 2 tầng Physics v10.1 và Hierarchical DeepSets RL + `mild_weather_margin`).
- **Kiểm tra bit-parity (`diff = 0.0`, mất ~15s)**:
  ```powershell
  ./.venv/Scripts/python.exe final_solution/evaluation/verify_parity.py
  ```
- **Chấm điểm benchmark** (ví dụ Val-Fast 10 ngày hoặc Blind Holdout 30 ngày):
  ```powershell
  ./.venv/Scripts/python.exe final_solution/evaluation/run_benchmark.py --mode final --split val --workers 4
  ./.venv/Scripts/python.exe final_solution/evaluation/run_benchmark.py --mode final --split holdout --workers 4
  ```
- Xem thêm cấu trúc và số liệu gốc tại `final_solution/README.md` và `final_solution/docs/BANG_SO_LIEU_CHINH_THUC.md`.

---

## 2. Những gì đã thử và kết luận (tránh làm lặp)

### (a) Audit phân rã loss của bản `59570854`
Nguồn: `temp/rl_v10_pro/final_weather_20261209/Critical_Loss_Autopsy.md`

| Tập đo | Tổng loss | Tiện nghi (`Comfort`) | `Occupied E+C` | `Unoccupied E+C` | Ghi chú |
|---|---:|---:|---:|---:|---|
| **Holdout-10 × 8.640** | `0.003422` | `0.52%` | **`94.40%`** | `5.07%` | `preopen` chiếm `4.36%`; `0 FP`, max lệch `0.583 K` |
| **Stress-7 × 2.880** | `0.020850` | `2.00%` | **`78.45%`** | **`19.55%`** | `preopen` chiếm `17.58%`; `19 FP` (đều ở `building_1206/minneapolis_1` `room_24`) |

> **Kết luận quan trọng:** Tiện nghi gần như đã kịch trần (`0.52%` Holdout). Gần như toàn bộ dư địa còn lại nằm ở **năng lượng + carbon trong giờ có người (`Occupied E+C`)** và một phần ở **làm ấm/lạnh trước giờ mở cửa (`Unoccupied Pre-open`)**.

### (b) Lượt cloud `Joint Weather ES` (`smart-buildings-v10-joint-weather-es-trial`, `center_003`)
Nguồn: `temp/rl_v10_pro/final_weather_20261209/README.md`
- Tối ưu chung `388` trọng số head RL + `3` tham số ngưỡng weather (`t_lo_c`, `t_hi_c`, `factor`), khóa encoder và physics.
- Kết quả Dev-10 (`center_003` vs `59570854`): **`+0,0127%`**, **`+6 FP`** (`building_train_1/singapore_8`, `maxDev 0.089 → 1.440 K`) → **fail gate** (pipeline tự giữ baseline).
- Khi nộp thử bản trial lên Kaggle, điểm Public LB giữ nguyên **`0.00916`** vì độ phân giải hiển thị là `0.00001` (~`0,11%` ở mức `0.00916`), mọi dịch chuyển < `0,10%` đều bị làm tròn mất.
- **Khuyến nghị:** Không cần chạy thêm ES trên 388 tham số head hay mở rộng lên 646 tham số (đã test âm ở `Run A/D`).

### (c) Tinh chỉnh tham số `PhysicsOptimalPolicyV10` (`physics_tune_20261210`)
Nguồn: `temp/rl_v10_pro/physics_tune_20261210/README.md`
- Thử 10 tham số (20 ứng viên thấp/cao) trên actor RL cố định:
  - **14/20 giá trị là no-op** (nằm ở nhánh cờ đang tắt như `eod_off_bias`, `opt_boiler_target_dp_bar`, `slab_max_precond_hr`, `v10_nv_base_lo`, `v10_nv_k_sigma`, ...).
  - Ứng viên tốt nhất: **`slab_preheat_eff=0.36`** (mặc định `0.44`):
    - TRAIN-6: `-0.0491%` (`extra_fp=0`, `worst=+0.0001%`).
    - Line search xuống `0.32` bị tăng lại (`+0.0011%`).
    - DEV-10: **`-0.0440%`** (`extra_fp=0`, `worst=+0.0001%`, `maxdev_excess=0`) — chủ yếu cải thiện mùa lạnh (`denver_7` `-0.494%`, `fairbanks_2` `-0.199%`, `atlanta_2` `-0.160%`), không đổi ở kịch bản nóng → chưa đạt gate `-0.10%` nên chưa nộp.

---

## 3. Ba hướng nâng cấp thực sự có dư địa

1. **Đánh thẳng vào khối `Occupied E+C` (~94% Holdout):**
   - Kiểm tra lượng **reheat chồng cooling** khi 1–2 phòng nóng kéo `SAT` xuống quá sâu (dùng dữ liệu rollout sẵn có trong `temp/rl_v10_pro/final_weather_20261209/audit/`).
   - Khảo sát tối ưu quạt / áp suất tĩnh / bơm (`use_pump_aware_eval` hiện đang `False`).
   - Chiến lược **thermal mass shifting** (pre-cool nhẹ khi OAT mát có COP cao để trôi biên buổi chiều).
2. **Giảm khối `Unoccupied Pre-open` (`4.36%` Holdout / `17.58%` Stress):**
   - Thay hằng số `slab_preheat_eff` cố định bằng ước lượng thích nghi theo từng tòa/thời tiết, hoặc tối ưu chuỗi pre-open (`slab_boiler_precharge_lead_hr`, `slab_drag_coeff`, `slab_preheat_arrival_blend`).
   - Đánh giá lại các module đã cài trong `PhysicsOptimalPolicyV10` nhưng đang tắt (`use_sparse_pulse_sleep`, `use_vent_floor_batch`, `use_v10_tight_margin`, `use_cool_tight_margin`) xem có cái nào sửa guard nhẹ để ăn thêm khi chạy kèm RL.
3. **Nâng cấp tầng RL bằng nút điều khiển mới (thay vì tinh chỉnh head cũ):**
   - Thêm đòn bẩy vật lý thật vào `RLHookedPhysicsV10` (ví dụ điều chỉnh độ lệch mục tiêu theo giờ/OAT hoặc thời điểm pre-open/pre-charge) rồi train lại Stage-1 PPO đầy đủ trên Kaggle Cloud.

---

## 4. Lưu ý kỹ thuật bắt buộc (tránh bẫy khi chạy benchmark/noop)

- **Không mở 2 simulator `load_hybrid_environment` song song trong cùng 1 process**:
  Khi mở 2 instance `env` đồng thời trong cùng 1 process Python, ngay cả khi chạy cùng baseline vẫn phát sinh sai lệch action (`12` bước ở `fairbanks_1`, `99` bước ở `phoenix_5`).
- **Cách chạy đúng:** Luôn `env.close()` xong cái trước rồi mới mở cái sau (tuần tự), hoặc chạy mỗi rollout trong một worker riêng qua `ProcessPoolExecutor` (cho sai lệch `0 0` và khớp tuyệt đối với cloud).
- **Nếu tạo nhánh nâng cấp mới:** nên tạo branch mới hoặc chỉnh trên bản thử nghiệm riêng, giữ nguyên `final_solution/` làm mốc đối chiếu `0.00916` cho tới khi bản mới vượt gate trên cả DEV và VAL-Full (`≥ 0.10–0.15%`, `extra_fp = 0`).
