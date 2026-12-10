# Bảng Số Liệu Chính Thức & Kiểm Toán Nguồn Gốc (`Data Provenance Audit`)

> Mọi con số dưới đây đều được trích trực tiếp từ các tệp kết quả JSON, bản ghi Kaggle đã hoàn tất (`COMPLETE`), và kết quả chính thức của BTC (`starter-kit/baseline_returns.json`).

---

## 1. Bảng tiến hóa chính: Từ Baseline BTC → Vật lý `v1..v10.1` → Cloud RL `v11..v12` (`0.00916`)

### 1.1. Giai đoạn khởi đầu trên `Dev-5` (`2.016 bước / kịch bản`)
| Mô hình | Nguồn file kiểm chứng | Mean Score | `OccComfort` | `OccE+C` | `UnoccE+C` | Nhận xét |
|---|---|---:|---:|---:|---:|---|
| **`pid_water` (BTC)** | `temp/res_pid_water_dev5.json` | `0.116490` | `0.050374` | `0.041295` | `0.024821` | Baseline của BTC (`0.07414` Public LB) |
| **`v01` Physics thô** | `temp/res_phys_v1_dev5.json` | `0.170406` | `0.066746` | `0.092752` | `0.010908` | **Negative result:** sai trễ pha & `G_eff` -> thua PID |
| **`v02` Backward Euler** | `temp/res_phys_v2_dev5.json` | `0.038186` | `0.013263` | `0.017683` | `0.007240` | Giảm **4.46×** so với v01 |
| **`v03` Smith + VAV Cap** | `temp/res_phys_v3_dev5.json` | `0.016795` | `0.003738` | `0.010022` | `0.003034` | Đột phá giới hạn VAV `35°C`; `Val-5 = 0.009334` |

### 1.2. Giai đoạn trung gian trên `Dev-5 + Val-5` (`2.016 bước / kịch bản`)
| Mô hình | Nguồn file kiểm chứng | Mean Score | `OccComfort` | `OccE+C` | `UnoccE+C` |
|---|---|---:|---:|---:|---:|
| **`v04` (`Q_dist` observer)** | `temp/res_phys_v4_dev5_val5.json` | `0.016080` | `0.003179` | `0.008802` | `0.004099` |
| **`v05` (`I_viol` integrator)** | `temp/res_phys_v5_dev5_val5.json` | `0.015277` | `0.003453` | `0.009481` | `0.002343` |
| **`v06` Economizer Watt** | `temp/res_phys_v6_dev5_val5.json` | `0.014128` | `0.003273` | `0.007789` | `0.003067` |
| **`v06b` Luenberger Smith** | `temp/res_phys_v6b_dev5_val5.json` | `0.013502` | `0.002113` | `0.008172` | `0.003216` |

### 1.3. Giai đoạn chuẩn `All-30` (`8.640 bước = 30 ngày`, khớp `score_leaderboard.py`)
| Mô hình | Nguồn file | Dev-10 | Val-Full (10) | Holdout-10 | All-30 | Kaggle Public LB (Ref) |
|---|---|---:|---:|---:|---:|---:|
| **`v06b`** | `temp/full30_official_summary.json` | `0.011897` | `0.009033` | `0.004493` | `0.008474` | `0.01158` (`59035079`) |
| **`v07c`** | `temp/full30_v7_official_summary.json` | `0.009901` | `0.007347` | `0.003908` | `0.007052` | `0.01001` (`59060884`) |
| **`v08`** | `temp/full30_v8_official_summary.json` | `0.009715` | `0.007171` | `0.003672` | `0.006853` (`30/30` thắng v7) | `0.00977` (`59092638`) |
| **`v09`** | `temp/full30_v9_official_summary.json` | `0.009626` | `0.007135` | `0.003641` | `0.006800` (`29/30` thắng v8) | `0.00974` (`59243244`) |

---

## 2. Giai đoạn nâng cấp cuối: `v10.1` + Two-Stage Cloud RL (`v11..v12`)

| Mô hình | `Val-10` (2.880b) | `Val-Full` (8.640b) | `Holdout-10` (8.640b) | `Stress-7` (2.880b) | Kaggle Public LB (Ref) | Ghi chú |
|---|---:|---:|---:|---:|---:|---|
| **`v10.1` Physics Baseline** (`6fd20f2f...`) | `0.006222` | `0.006722` (`FP=0`) | `0.003459` (`FP=0`) | `0.021068` (`FP=19`) | **`0.00922`** (`59368067`) | 2-Node Observer + Thermal Occ |
| **`v10 + v2_u20`** (Local PPO) | `0.006211` (`8/10`) | `0.006704` (`10/10`, `-0.258%`) | `0.003441` (`10/10`, `-0.505%`) | `0.021057` (`5/7`, `-0.051%`) | — | Kiểm chứng local trước khi lên cloud |
| **`v11`: Cloud Stage-1 `PPO18`** | `0.006189` | `0.006674` (`10/10`, `-0.701%`) | `0.003424` (`10/10`, `-0.998%`) | `0.020919` (`6/7`, `-0.706%`) | **`0.00918`** (`59424572`) | DeepSets 12-D trên Kaggle Cloud |
| **`PPO18 + mild_weather_margin`** | `0.006186` (`6/10` vs ppo18) | — | — | — | **`0.00917`** (`59536483`) | Co biên 5–9°C (`0.22 K → 0.14 K`) |
| **`Run C`: Pure 2-Stage RL (`PPO18 → CRN ES`)** | `0.006180` (`7/10`, `-0.675%`) | `0.006665` (`9/10`, `-0.844%`, `FP=0`) | **`0.003421`** (`10/10`, `-1.088%`, `FP=0`) | **`0.020854`** (`6/7`, `-1.013%`) | **`0.00917`** (`59557525`) | Thuần RL; ứng viên dự phòng Private LB #2 |
| **`v12 FINAL`: `Run C` + `mild_weather_margin`** | **`0.006178`** (`7/10`, `-0.710%`, `FP=0`) | **`0.006664`** (**`10/10`**, **`-0.854%`**, `FP=0`) | *(cần chạy thêm nếu muốn bổ sung)* | *(cần chạy thêm nếu muốn bổ sung)* | **`0.00916`** (**`59570854`**) | **Kỷ lục mới nhất — ứng viên Private LB #1** |

---

## 3. Bảng các Ablation Âm (Negative Results — giữ nguyên để chứng minh lựa chọn thiết kế)

| Thí nghiệm bị loại | Thiết kế thử nghiệm | Kết quả đo được | Vì sao bị loại |
|---|---|---|---|
| **Actuator PPO (`Variant B`)** | RL cộng residual trực tiếp lên van VAV & SAT/quạt | `DEV-10: +4.288%` (`0/10`), `Val-10: +5.232%` (`0/10`) | Phá cân bằng bộ giải giải tích & MPC trong `v10.1` |
| **Cloud `Run A`** | 646 tham số (mở thêm đầu SAT) + ES mục tiêu `relative` | `Val-10: -0.308%` (`4/10`), `phoenix_3: +1.68%` | Mục tiêu `relative` thổi phồng `atlanta_2` gấp `13.5×`, làm tụt vùng nóng |
| **Cloud `Run B`** | `adv_temper=0.0` từ đầu → ES trên encoder ngẫu nhiên | `Val-10: +0.364%` (`5/10`) | Stage 1 bị overshoot, encoder ngẫu nhiên mất lợi thế ở khí hậu lạnh |
| **Cloud `Run D`** | 646 tham số từ Stage-1 PPO + Direct-LB ES + Hot Guard | `DEV-10: +0.41%`, `Val-10: +0.97%` | Tăng số chiều lên 646 làm ES nhiễu; giữ 388 tham số (`Run C`) vượt trội |

---

## 4. Nhánh nghiên cứu song song `team_hvac/` (Tách biệt hoàn toàn để đối chiếu học thuật)

*(Trích nguyên văn từ [team_hvac/README.md](../../team_hvac/README.md) — không trộn số với nhánh vật lý `final_solution/`.)*

| Tập đo | `PID gốc (pid_water)` | `Precondition60PID` | `Precondition60 + Residual PPO (E2a)` |
|---|---:|---:|---:|
| **`Val-Full` (10 × 8.640 bước)** | `0.059071` | `0.050382` | `0.048648` (`-3.44%` vs rule) |
| **`Hold-out` (10 × 8.640 bước)** | `0.038582` | `0.035006` | `0.034299` (`-2.02%` vs rule) |
| **Kaggle Public LB** | `0.07414` (`59109838`) | `0.07231` (`59304501`) | `0.07085` (`59343573`) |
