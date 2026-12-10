# Lộ trình tiến hóa: `pid_water` → `v1..v10.1` → `RL (v11..v12)` = `0.00916`

> [!NOTE]
> Thư mục này lưu trọn bộ lịch sử tiến hóa qua **12 chặng**, được tách thành từng folder độc lập để **Chiến**, **Hoàng**, **Châu** tự đọc mạch tư duy: *Bản cũ mất điểm ở đâu → Đặt giả thuyết vật lý/ML → Đổi đúng 1 cơ chế → Kiểm chứng → Giữ hay bỏ*.

## Bảng tổng hợp các mốc chính (chỉ ghi các số đã đối chiếu từ hồ sơ chính thức)

| Mốc | Thư mục / Tên bản | Tập đo chính thức | Số bước | Điểm | Public LB (Kaggle) | Đột phá cốt lõi |
|---|---|---|---:|---:|---:|---|
| **Baseline BTC** | `starter-kit` (`pid_water`) | Dev-5 | 2.016 | `0.116490` | `0.07414` (`59109838`) | PID nước đơn biến; bỏ qua quán tính nhiệt, độ trễ 1 bước & góc mù phòng nóng (`avg_temp`) |
| **v01** | `v01_baseline_physics` | Dev-5 | 2.016 | `0.170406` | — | Tự xây mô hình ngược vật lý thô (ban đêm tiết kiệm nhưng ban ngày sai độ trễ & thông số nhiệt -> thua PID) |
| **v02** | `v02_backward_euler` | Dev-5 | 2.016 | `0.038186` | — | Đảo mô hình Backward Euler + nhận dạng trực tuyến độ cứng nhiệt từng phòng `G_eff` (**giảm 4.46×** so với v1) |
| **v03** | `v03_lag_and_vav_cap` | Dev-5 / Val-5 | 2.016 | `0.016795` / `0.009334` | — | Bù trễ 1 bước (Smith Predictor) + chặn lưu lượng sưởi tại trần VAV `308.15 K` ($35^\circ\text{C}$) |
| **v04–v05** | `v04_v05_ablation_branches` | Dev-5+Val-5 | 2.016 | `0.016080` / `0.015277` | — | Hai nhánh thử nghiệm sửa phòng góc lớn (observer nhiễu tải `Q_dist` vs tích phân vi phạm có giới hạn `I_viol`) |
| **v06 / v6b** | `v06_economizer_luenberger` | Dev-5+Val-5 / All-30 | 2.016 / 8.640 | `0.013502` / `0.008474` | `0.01158` (`59035079`) | Economizer tối ưu tổng Watt (quạt + chiller) + hiệu chỉnh sai số dự báo Luenberger `e_pred = obs(t) - T_hat(t-1)` |
| **v07 / v7c** | `v07_differential_rls_precond` | All-30 | 8.640 | `0.007052` | `0.01001` (`59060884`) | Vi phân RLS loại bỏ dao động Nyquist mùa đông + đồng hồ chuẩn `t + 5 phút` + tích lạnh sàn buổi sáng |
| **v08** | `v08_exact_sat_newsvendor_mpc` | All-30 | 8.640 | `0.006853` (`30/30` thắng v7) | `0.00977` (`59092638`) | Khởi tạo `G_cap` từ diện tích `zone_map` + giải tích lưới `(SAT, recirc)` + biên Newsvendor + MPC 3 bước |
| **v09** | `v09_gain_step_slab_eod` | All-30 | 8.640 | `0.006800` (`29/30` thắng v8) | `0.00974` (`59243244`) | Mô hình bậc thang 5× tải nội sinh 06:00 + Pre-heat xét khối nhiệt chậm (slab) + Pontryagin cuối ngày |
| **v10.1** | `v10_two_node_thermal_occ` | Val-Full / Holdout-10 | 8.640 | `0.006722` / `0.003459` | `0.00922` (`59368067`) | Bộ quan sát **2-nút (Không khí + Sàn/Tường)** + **Cảm biến hiện diện nhiệt Bayesian** giải phóng phòng trống |
| **v11** | `v11_rl_stage1_ppo` | Val-Full / Holdout-10 | 8.640 | `0.006674` / `0.003424` | `0.00918` (`59424572`) | **Stage-1 Cloud RL (`PPO18`)**: DeepSets `12-D` bất biến số phòng chỉnh phân cấp 2 lớp (loại nhánh van `Variant B`) |
| **v12 (Final)** | `v12_final_es_weather` | Val-Full (`10/10`) | 8.640 | **`0.006664`** (`-0.854%`) | **`0.00916` (`59570854`)** | **Stage-2 Direct-LB CRN ES** (`59557525 = 0.00917`) + cổng co biên vùng theo nhiệt độ ngoài trời `5–9°C` |

> [!TIP]
> **Ghi chú minh bạch học thuật:** Trong repo có **2 nhánh nghiên cứu tách biệt**:
> 1. **Nhánh PID + Residual PPO (`team_hvac/`)**: chứng minh trên nền PID đơn giản (`pid_water = 0.07414` LB), cải tiến lịch `Precondition60` (`0.07231`) + Residual PPO E2a (`0.07085`).
> 2. **Nhánh Vật lý chuyên sâu + Hierarchical Cloud RL (`temp/` → đóng gói sạch tại `final_solution/`)**: đẩy hiệu năng thực tế lên Top LB (`0.00922 → 0.00916`).
> Khi bảo vệ tuyệt đối không trộn số liệu của 2 nhánh.
