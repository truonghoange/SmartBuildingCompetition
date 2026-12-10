# v12 (Final) — Stage-2 CRN ES + `mild_weather_margin` = `0.00916`

- **Mã nguồn sạch:** [train_stage2_crn_es.py](../../rl/train_stage2_crn_es.py) | [inference_actor.py](../../rl/inference_actor.py) | [ppo18_es_weather.json](../../weights/ppo18_es_weather.json)
- **Hồ sơ nộp bài:** [submission_records.json](submission_records.json)

### 3 mảnh ghép tạo nên kỷ lục `0.00916`:
1. **Stage-2 Paired-Seed CRN Antithetic OpenAI-ES (`Run C` → `59557525 = 0.00917`):**
   - Khởi tạo từ `ppo18`, chỉ tinh chỉnh đúng **388 tham số ở 2 đầu policy** (`zone_actor` + `ahu_actor`, giữ nguyên `zone_encoder` đã học) bằng ES đối ngẫu `(theta + sigma*eps, theta - sigma*eps)` trên cả **2 tòa Dev (`b1 + b2`)** với độ dài `1.728 bước` (đủ CN + ngày lễ + T2–T6) và hàm mục tiêu khớp trực tiếp trung bình LB + guard chống `FP`/`max_dev`/nóng.
   - **Phát hiện bug kỹ thuật cực đắt:** `env.reset()` không reset RNG nội bộ của `RandomizedArrivalDepartureOccupancy` & `StochasticConvectionSimulator` (Numba) → phải khởi tạo mới `load_hybrid_environment()` cho mỗi lần eval để giữ **Common Random Numbers (CRN) chuẩn tuyệt đối**, triệt tiêu phương sai ước lượng gradient của ES!
2. **Các thí nghiệm thất bại có chủ đích (Ablations `Run A/B/D` đều bị loại):**
   - `Run A` (mở rộng đầu AHU SAT 646 tham số + mục tiêu `relative` thổi phồng `atlanta_2` gấp 13.5×): `Val-10 -0.308%` nhưng `4/10` thắng, tụt khí hậu nóng (`phoenix_3 +1.68%`).
   - `Run B` (`adv_temper=0.0` từ đầu → ES trên encoder ngẫu nhiên): `Val-10 +0.364%` (thua v10).
   - `Run D` (646 tham số từ Stage-1 PPO): `DEV-10 +0.41%`, `Val-10 +0.97%` → chứng minh giữ kiến trúc gọn **388 tham số không chạm SAT** của `Run C` là tối ưu.
3. **Ghép cộng hưởng với `mild_weather_margin` (`59570854 = 0.00916`):**
   - ES tăng hiệu quả ở khí hậu lạnh/ôn hòa, còn luật co biên theo nhiệt độ ngoài trời (từ `0.22 K` ở `≤ 5°C` về `0.14 K` ở `≥ 9°C`) khóa chặt nhiễu vùng nóng (`phoenix_4`) → **tương quan đơn điệu Local `Val-Full` (`0.006722 → 0.006674 → 0.006665 → 0.006664, 10/10`) ↔ Public LB (`0.00922 → 0.00918 → 0.00917 → 0.00916`)**.
