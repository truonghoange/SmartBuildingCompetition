# Gói Học Thuộc Code & Bảo Vệ BTL — Chia 3 Mảng (Hoàng · Chiến · Châu)

> **Mục tiêu:** Mọi thành viên đều nắm chắc bản chất vật lý, kiến trúc RL phân cấp 2 tầng, cơ sở toán học, và trả lời được câu hỏi vặn của hội đồng mà **không cần đọc lại 130+ file nháp trong `temp/`**.

---

## 1. Sơ đồ Kiến trúc & Dòng dữ liệu mỗi bước 5 phút (`final = 0.00916`)

```mermaid
flowchart LR
    OBS["Quan sát t (T_zone, OAT, T_water, occ, schedule)"] --> OBS2["Pha 1-2: Bộ quan sát 2 nút & Hiện diện Bayesian (physics/thermal_observer.py)"]
    OBS2 -->|"T_air, T_mass, delta_Q, occ_released"| FEAT["Tạo 12-D Features (rl/hierarchical_wrapper.py)"]
    FEAT --> RL["Mạng DeepSets NumPy 388 params + cổng 5-9°C (rl/inference_actor.py)"]
    RL -->|"Zone: d_mlo, d_mhi (+-0.22K -> +-0.14K)"| SOLVER["Pha 3-5: Giải tích lưới SAT/Recirc, VAV 35°C, MPC 3 bước (physics/ahu_vav_optimizer.py)"]
    RL -->|"AHU: wait_bias, precond_lead, hyst, EOD"| SOLVER
    SOLVER -->|"continuous[-1,1], discrete{0,1}"| SYNC["Pha 6: Đồng bộ lệnh vào Bộ quan sát 2 nút (_record_action_for_2node)"]
    SYNC --> ENV["Simulator (env.step -> t + 5 phút -> chấm reward)"]
```

### Quy tắc vàng 1 câu cho mỗi chặng nhảy điểm:
- `pid_water BTC (0.07414)` → `v02..v09 (0.03819 → 0.00974)`: Xây bộ giải vật lý ngược Backward Euler, bù trễ Smith Predictor + Luenberger + Differential-RLS, tôn trọng trần sưởi VAV `35°C`, tính diện tích từ `zone_map`, và giải tích lưới + MPC 3 bước.
- `v09 (0.00974)` → `v10.1 (0.00922)`: Bổ sung **Bộ quan sát 2 nút (Không khí + Sàn/Tường)** thu hồi `delta_Q (Watt)` để kích hoạt **Cảm biến hiện diện nhiệt Bayesian (`±70 W/người`)**, tắt HVAC phòng trống với **`FP = 0`**.
- `v10.1 (0.00922)` → `v11 PPO18 (0.00918)`: Gắn **RL Phân cấp (Variant A)** điều phối chiến lược biên vùng & nhịp bật/tắt AHU trước bộ giải vật lý (ngược lại **Variant B** chỉnh van trực tiếp thua `0/20`).
- `v11 (0.00918)` → `v12 Final (0.00916)`: Chạy **Stage-2 Direct-LB CRN ES** (`0.00917`) kết hợp **cổng `mild_weather_margin` 5–9°C** (`0.00916`), khớp tương quan đơn điệu 100% giữa `Val-Full` và Kaggle Public LB.

---

## 2. GÓI 1 — CHIẾN (Tầng Vật lý `physics/` & Tiến hóa `evolution/v01..v10`)

### 2.1. Danh sách file cần đọc kỹ
1. [constants.py](../physics/constants.py) (120 dòng — thuộc ý nghĩa các hằng số & cờ `LOCKED_V10_PARAMS`)
2. [thermal_observer.py](../physics/thermal_observer.py) (tập trung `_replay_exact_hvac_air_reheat`, `_observe_and_predict_2node`, `_update_thermal_occupancy`)
3. [ahu_vav_optimizer.py](../physics/ahu_vav_optimizer.py) (tập trung `_eval_ahu_candidate`, `_choose_sat_and_recirc_exact`, `_simulate_ahu_horizon_cost`, `_eod_should_shut_ahu`)
4. [controller.py](../physics/controller.py) (đọc 6 pha trong `get_action`)

### 2.2. 5 công thức & cơ chế cốt lõi phải thuộc
1. **Hàm chi phí & phân rã:** $c_t = \frac{w_p L_{\text{comfort}}(T_t, N_{\text{occ},t}) + w_e \tilde{E}_t + w_c \tilde{C}_t}{w_p + w_e + w_c}$; tiện nghi phạt **bậc hai** theo độ lệch $\Delta T$ khi `average_occupancy > 0` (`_reward_weights_per_watt`).
2. **Độ trễ 1 bước & Trần VAV `308.15 K` ($35^\circ\text{C}$):** `env.step()` cộng `+5 phút` trước khi chấm điểm; `VAV_MAX_DISCHARGE_K = 308.15` giới hạn công suất sưởi $Q_{\text{heat,max}} = \rho_a c_{p,a} Q_z (308.15 - T_z)$ → mùa đông tăng quạt quá điểm gối (`Coil Knee`) vừa tốn điện quạt, vừa hút gió ngoài `-30°C`.
3. **Khởi tạo `G_cap` từ hình học `zone_map`:** đếm pixel liên thông 4 hướng từ `zone_map` ra diện tích sàn $A_i\ (\text{m}^2)$ (tương quan $r = 0.975$ với `G_cap` hội tụ), tránh dao động Nyquist ngày đầu tuần.
4. **Bộ quan sát 2 nút (`T_air`, `T_mass`) & xung `70 W/người`:** tái dựng nhiệt lượng HVAC thực tế `_replay_exact_hvac_air_reheat`, lấy hiệu biến thiên ra `delta_Q` (Watt) — tăng SNR gấp `6×–20×` so với nhìn `dT` thô.
5. **Giải phóng phòng trống (`_occ_released`) an toàn:** đối chiếu biến thiên tổng người toàn tòa `dN = occ(t-1) - occ(t-2)` với `delta_Q`, cộng thêm bảo vệ sàn nhiệt độ theo mùa (`occ_release_cold_k = 6.0`, `occ_release_warm_k = 15.0`) giúp `FP = 0` trên `Val-Full` & `Holdout-10`.

### 2.3. 6 câu hỏi vặn hội đồng dành cho Chiến
1. **Hỏi:** *Bài toán cho `occupancy` tổng tòa nhà, vậy cảm biến hiện diện nhiệt từng phòng có phải "gian lận" đọc trộm trạng thái ẩn không?*  
   **Đáp:** Không. `_update_thermal_occupancy` chỉ dùng `obs` hiện tại/quá khứ và `zone_map` do BTC cấp (zero RNG/simulator peeking). Nó kết hợp tổng người ra vào toàn tòa nhà với xung nhiệt hợp lý `±70 W/người` đo từ cân bằng năng lượng `delta_Q` của từng phòng.
2. **Hỏi:** *Vì sao v01 có mô hình vật lý lại thua `pid_water` (`0.170` vs `0.116`)?*  
   **Đáp:** Vì v01 chưa bù độ trễ 1 bước của cảm biến và chưa ước lượng `G_eff` từng phòng, khiến ban ngày cấp sai công suất làm vọt `OccComfort` và `OccE+C`. Ngay khi thêm Backward Euler + online ID ở v02, lỗi giảm 4.46× xuống `0.0382`.
3. **Hỏi:** *Tại sao mùa đông Fairbanks không bật quạt hết công suất để đẩy nhiều nhiệt vào phòng góc lớn?*  
   **Đáp:** Do giới hạn vật lý `T_discharge <= 308.15 K` trong `vav.py` và tỷ lệ gió tươi tối thiểu `1 - r >= 30%`. Khi cuộn reheat đã bão hòa ở `35°C`, tăng quạt chỉ kéo thêm gió lạnh `-30°C` vào AHU, làm tăng cả điện quạt lẫn tải sưởi.
4. **Hỏi:** *Tại sao phải tách 2 nút (`T_air` và `T_mass`) ở v10 khi v09 đã có `gain_step_model`?*  
   **Đáp:** Bê tông sàn/tường có hằng số thời gian ~4 giờ; mô hình 1 nút bị tải truyền nhiệt từ sàn che lấp tín hiệu `70 W` của 1 người. Tách nút `T_mass` làm phần nhiễu nền trơn đi, đẩy SNR của `delta_Q` lên `6×–20×`.
5. **Hỏi:** *Economizer làm thế nào tránh "bẫy" mở gió ngoài 100% lúc trời mát?*  
   **Đáp:** `_choose_sat_and_recirc_exact` tính tổng tiền điện + carbon của **cả quạt cấp/thải + chiller** theo công thức chính xác (`P_fan + P_chiller`) trên lưới `(SAT, recirc)` và chọn phương án rẻ nhất.
6. **Hỏi:** *Nếu tòa nhà mới có 200 phòng hoặc cấu trúc tường kính khác hẳn, bộ vật lý có cần train lại không?*  
   **Đáp:** Không cần tham số cứng theo tên tòa nhà: diện tích trích tự động từ `zone_map`, số AHU/VAV đọc từ `building_meta_data`, và `G_cap`, `drift`, `W_per_person` đều tự thích nghi trực tuyến theo thời gian thực.

---

## 3. GÓI 2 — HOÀNG (Tầng RL `rl/` & Tiến hóa `evolution/v11..v12`)

### 3.1. Danh sách file cần đọc kỹ
1. [hierarchical_wrapper.py](../rl/hierarchical_wrapper.py) (xem `_build_features`, `prepare_step`, `apply_residual`)
2. [deepsets_policy.py](../rl/deepsets_policy.py) (176 dòng — `ContextAHUActorCritic`, `squashed_log_prob_channels`, `reduce_policy_terms`)
3. [inference_actor.py](../rl/inference_actor.py) (102 dòng — `NumpyContextAHUActorWeather` & `mild_weather_margin`)
4. [train_stage2_crn_es.py](../rl/train_stage2_crn_es.py) (xem cấu trúc Paired-Seed CRN Antithetic ES)

### 3.2. 5 ý tưởng RL cốt lõi phải thuộc
1. **Kiến trúc DeepSets 12-D bất biến hoán vị:** Tòa Dev có `39` & `85` phòng, Val có `30` & `36` phòng, Holdout có `54` & `79` phòng. Dùng MLP chia sẻ trọng số trên từng phòng + gộp `[mean, max]` theo nhóm AHU giúp mạng áp dụng nguyên si cho bất kỳ số phòng/AHU nào.
2. **Tại sao `Variant A` (Hierarchical) thắng `0.00922 → 0.00916`, còn `Variant B` (Actuator) thua `0/20` (`+4.29%`)?**  
   - Can thiệp trực tiếp lệnh van/quạt sau khi `v10` giải xong phá vỡ sự cân bằng của giải tích lưới SAT/recirc & làm lệch đồng bộ nhiệt.
   - Chỉnh tầng chiến lược (dịch biên tiện nghi `±0.22 K` + thiên kiến MPC/Precond) để **vòng vật lý vẫn lo cân bằng năng lượng và ràng buộc an toàn**, còn RL học chiến lược dài hạn.
3. **Chuẩn hóa `balanced` log-ratio & Tách `critic_encoder`:** Tòa có ~40–85 phòng nhưng chỉ ~4–9 AHU. Nếu lấy `sum` bình thường, 85 kênh Zone đè bẹp 9 kênh AHU. `reduce_policy_terms(..., "balanced")` lấy `0.5 * (mean_zone + mean_ahu)`.
4. **Tại sao Stage 2 dùng CRN Antithetic ES trên 388 tham số head mà không train tiếp PPO?**  
   - PPO tối ưu reward chiết khấu theo bước (`gamma = 0.99`) qua hàm xấp xỉ Value có sai số; ở vùng `0.00918` biên rất mỏng nên gradient PPO nhiễu.
   - ES đối ngẫu `(theta + sigma*eps, theta - sigma*eps)` tối ưu **trực tiếp điểm Leaderboard dài hạn (`1.728` bước)**, nhưng đòi hỏi **tạo mới `load_hybrid_environment()`** ở mỗi eval vì `env.reset()` không reset RNG nội bộ của occupancy/Numba!
5. **Vì sao ES + `mild_weather_margin` giảm xuống `0.00916`:**  
   - `ES` giảm mạnh mất mát vùng lạnh/ôn hòa (`Fairbanks`, preheat lead, wait bias), còn `mild_weather_margin` co biên dịch zone theo nhiệt độ ngoài trời từ `0.22 K (≤5°C)` xuống `0.14 K (≥9°C)` (`factor = 0.14/0.22`), khóa chặt vùng nóng (`Phoenix/Singapore`).

### 3.3. 6 câu hỏi vặn hội đồng dành cho Hoàng
1. **Hỏi:** *Điểm vật lý v10 đã đạt `0.00922`, RL chỉ giảm thêm xuống `0.00916` (~0.85% trên Val-Full). RL có thực sự cần thiết không?*  
   **Đáp:** Ở nhóm đầu BXH (`Top 100`), mức chênh `0.00006` tương đương hàng chục bậc xếp hạng và `0.85–1.09%` cải thiện **đồng loạt trên `10/10` kịch bản chưa thấy** (`Val-Full` lẫn `Blind Holdout-10`) mà không làm hỏng `FP=0`. Hơn nữa thực nghiệm đối chứng `Variant A vs B` và `Stage 1 PPO → Stage 2 CRN ES` chứng minh cách tích hợp RL đúng tầng tạo khác biệt mang tính hệ thống.
2. **Hỏi:** *Tại sao khởi tạo lớp cuối (`zone_actor`, `ahu_actor`) bằng 0 tuyệt đối?*  
   **Đáp:** Vì `v10` đã rất mạnh; khởi tạo ngẫu nhiên sẽ phá hỏng chính sách ngay bước 0 và làm nổ phạt tiện nghi bậc hai. `Zero-init` bảo đảm ở `update 0` RL **khớp từng bit (`diff = 0.0`) với `v10`** rồi mới nhích ra xung quanh một cách an toàn.
3. **Hỏi:** *Trong `train_stage2_crn_es.py`, tại sao lại chỉ train 388 tham số mà giữ nguyên `zone_encoder`?*  
   **Đáp:** Vì `ES` là phương pháp không gradient (zeroth-order), phương sai tỷ lệ thuận với số chiều tham số. Khi giữ encoder đã học từ PPO và chỉ tinh chỉnh 388 tham số lớp cuối trên bộ 646 vs 388, kết quả thực nghiệm cho thấy `646 params` (`Run D`) bị overfit/nhiễu (`+0.97%` Val-10), còn `388 params` (`Run C`) thắng sạch `10/10` trên Holdout.
4. **Hỏi:** *Lỗi RNG của `env.reset()` ảnh hưởng thế nào đến thuật toán ES?*  
   **Đáp:** Simulator giữ RNG riêng trong `RandomizedArrivalDepartureOccupancy` và `Numba` convection không reset qua `env.reset()`. Nếu đánh giá `theta + eps` và `theta - eps` trên cùng `env` dùng lại, hai mẫu bị khác lịch người đến → nhiễu lớn hơn tín hiệu cải thiện `0.1%`. Tái tạo `load_hybrid_environment()` cho mỗi eval cho **CRN chuẩn từng bit (`occ_checksum` khớp tuyệt đối)**.
5. **Hỏi:** *Tại sao ES train `1.728` bước thay vì `2.016` hoặc `8.640`?*  
   **Đáp:** Mô phỏng bắt đầu từ tối T7 (`2023-01-01 06:00 UTC`), T2 `2023-01-02` là ngày nghỉ lễ New Year's Observed. `1.728` bước (6 ngày = CN + T2 lễ + T3–T6 làm việc) chứa đầy đủ 4 ngày làm việc có người hệt như `2.016` bước (vì ngày thứ 7 thêm vào là T7 trống người), giúp tiết kiệm 15% CPU cloud.
6. **Hỏi:** *Khi chạy trên Kaggle (`Internet OFF`), PyTorch có dùng lúc suy luận không?*  
   **Đáp:** Không. Toàn bộ mạng được xuất thành JSON và chạy suy luận xác định bằng `NumPy` thuần (`NumpyContextAHUActorWeather`) với độ trễ trung bình chỉ ~`4–15 ms/bước`.

---

## 4. GÓI 3 — CHÂU (Đánh giá `evaluation/` & Ablation `docs/`)

### 4.1. Danh sách file cần đọc kỹ
1. [splits.py](../evaluation/splits.py) (danh sách 4 tập kịch bản độc lập)
2. [verify_parity.py](../evaluation/verify_parity.py) (cách chứng minh độ tin cậy & chống sai lệch số)
3. [BANG_SO_LIEU_CHINH_THUC.md](BANG_SO_LIEU_CHINH_THUC.md) (bảng số liệu đầy đủ & toàn bộ ablation âm)

### 4.2. 5 luận điểm đánh giá & chứng minh khoa học phải thuộc
1. **Quy hoạch chia 30 kịch bản (6 tòa × 5 khí hậu) + 7 kịch bản Stress:**  
   - `Dev (10)`: Tòa 1 `[39 zones]` & Tòa 2 `[85 zones]` — *dùng để tune/train*.  
   - `Val (10)`: Tòa 7 `[36 zones]` & Tòa 8 `[30 zones]` — *tòa mới hoàn toàn, dùng chọn checkpoint*.  
   - `Blind Holdout (10)`: Tòa 4 `[54 zones]` & Tòa 5 `[79 zones]` — *tòa mới cỡ vừa & lớn, giữ mù để xác nhận tổng quát hóa*.  
   - `Stress (7)`: Thêm khí hậu `Minneapolis` cực lạnh chưa từng thấy & tòa chưa co hình học `1202/1204/1206`.
2. **Định nghĩa điểm chính thức (`score_leaderboard.py`):** $\text{Score} = |\text{mean\_reward}| = \frac{1}{T}\sum_{t=1}^T |r_t|$ (vì reward luôn $\le 0$, **càng nhỏ càng tốt**). Tách bạch 3 thành phần: `OccComfort`, `OccE+C`, `UnoccE+C`.
3. **Tính tương quan đơn điệu Local `Val-Full (8,640)` ↔ Kaggle Public LB:**  
   `0.006722 (0.00922)` → `0.006674 (0.00918)` → `0.006665 (0.00917)` → `0.006664, 10/10 thắng (0.00916)`. Chứng minh pipeline chấm local phản ánh trung thực phân bố test ẩn của BTC.
4. **Trung thực với kết quả âm (Ablations không che giấu):**  
   - `v01` thua `pid_water` (`0.170` vs `0.116`).  
   - `Variant B` (Actuator PPO) thua `0/20` (`+4.29%` DEV, `+5.23%` Val).  
   - `Run A` (mục tiêu `relative` thổi phồng `atlanta_2` 13.5×), `Run B` (encoder ngẫu nhiên), `Run D` (646 tham số thêm SAT) đều thua `Run C` và bị loại thẳng tay trên `Val-10`.
5. **Chiến lược chọn 2 bài Private LB của cuộc thi:**  
   - **Bài 1 (`59570854`, LB `0.00916`):** Combo `ES + mild_weather_margin` (điểm cao nhất, `10/10` trên `Val-Full`).  
   - **Bài 2 (`59557525`, LB `0.00917`):** Thuần 2-Stage Cloud RL (không luật co biên thủ công, đã chứng minh `10/10` trên `Holdout-10` `-1.088%` và `Stress-7` `-1.013%`).

### 4.3. 6 câu hỏi vặn hội đồng dành cho Châu
1. **Hỏi:** *Làm sao nhóm chắc chắn mô hình không overfit vào Tòa 1 & 2 (tập train)?*  
   **Đáp:** Toàn bộ quá trình train `PPO18` và `CRN ES` chỉ chạy trên Tòa 1 & 2 (`Dev`). Khi đem sang 4 tòa hoàn toàn khác cấu trúc (Tòa 7, 8 ở `Val-Full` và Tòa 4, 5 ở `Holdout-10`) lẫn khí hậu lạ (`Minneapolis` ở `Stress-7`), điểm vẫn giảm ổn định từ `-0.84%` đến `-1.09%` với **tỷ lệ thắng `9/10` – `10/10` và `FP = 0`**.
2. **Hỏi:** *Tại sao trên Dev dùng 2.880 bước (10 ngày) nhưng khi chốt mô hình lại phải chạy `Val-Full` 8.640 bước (30 ngày)?*  
   **Đáp:** 2.880 bước đủ sàng lọc nhanh, nhưng simulator có quán tính nhiệt chậm của sàn bê tông qua nhiều chu kỳ cuối tuần và phân bố ngày nghỉ lễ khác nhau trong tháng. Mốc `8.640 bước` khớp đúng cấu hình chuẩn `score_leaderboard.py` của BTC và cho tương quan đơn điệu với Public LB.
3. **Hỏi:** *Tại sao `Run A` giảm được điểm ở `Fairbanks` (-0.83%) và `Atlanta` (-2.96%) mà vẫn bị loại?*  
   **Đáp:** Vì `Run A` dùng mục tiêu chuẩn hóa `relative`, vô tình gán trọng số `atlanta_2` (vốn chỉ chiếm `1.1%` tổng loss thật trên LB) cao gấp `13.5×`, khiến mạng đánh đổi để thua nặng ở khí hậu nóng (`phoenix_3 +1.68%`), chỉ thắng `4/10` trên `Val-10`. Sau đó `Run C` đổi sang hàm mục tiêu `Direct-LB` (tối ưu trực tiếp tổng loss thật) + guard vùng nóng mới khắc phục được hoàn toàn.
4. **Hỏi:** *Trong báo cáo có 2 nhóm con số (`~0.07085` của `team_hvac/` và `~0.00916` ở `final_solution/`), quan hệ giữa chúng là gì?*  
   **Đáp:** Hai nhánh độc lập phục vụ hai câu hỏi khoa học khác nhau: nhánh `team_hvac/` giữ bộ nền PID đơn giản để cô lập đóng góp thuần túy của Residual PPO (`0.07414 → 0.07231 → 0.07085`); nhánh vật lý (`temp/` → `final_solution/`) đi sâu vào nhiệt động lực học + RL phân cấp để tối đa hóa thứ hạng Kaggle (`0.00922 → 0.00916`). Chúng tôi tách bảng riêng biệt, không bao giờ trộn số.
5. **Hỏi:** *Chỉ số `FP = 0` trong đánh giá có ý nghĩa gì?*  
   **Đáp:** `FP (False Positive)` đếm số bước-phòng mà bộ cảm biến hiện diện nhiệt kết luận "phòng đã trống" (`_occ_released == True`) nhưng thực tế vẫn có người (`average_occupancy > 0`). Trên cả `Val-Full (8,640)` và `Holdout-10 (8,640)` với hàng trăm nghìn bước-phòng, `FP = 0` chứng minh bộ lọc an toàn không bao giờ cắt điều hòa nhầm lúc có người.
6. **Hỏi:** *Làm sao đảm bảo bản code sạch `final_solution/` chạy đúng y hệt notebook `0.00916` đã nộp lên Kaggle?*  
   **Đáp:** Script [verify_parity.py](../evaluation/verify_parity.py) đối chiếu SHA-256 của file trọng số, kiểm tra bất biến DeepSets, và chạy song song `final_solution` vs mã nguồn gốc của bài nộp `59570854` trên cả thời tiết Lạnh & Nóng — khẳng định sai lệch hành động và reward bằng **`0.0` tuyệt đối**.
