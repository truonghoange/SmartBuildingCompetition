# Tinh chỉnh tham số Physics trên Actor RL cố định (59570854)

Thử nghiệm tối ưu trực tiếp các tham số trong `PhysicsOptimalPolicyV10` thông qua `controller_cfg`, giữ nguyên hoàn toàn trọng số actor RL và `mild_weather_margin` của submission **59570854** (Public LB `0.00916`).

Mục tiêu đặt ra: vượt qua gate **≥ 0,10%** cải thiện (`change_pct ≤ -0,10%`, `extra_fp = 0`, `worst_regression_pct ≤ 0,5%`, `maxdev_excess = 0`) để có thể tạo thay đổi rõ rệt vượt độ phân giải 1 nấc làm tròn `0.00001` trên Public LB.

---

## 1. Sanity & Lưu ý kỹ thuật về env song song

- **Sanity (`building_train_1/denver_7`, 2.880 bước)**:
  - `local_score = 0.0017742163948873389` vs `cloud_ref_score = 0.0017742163948873389` (`rel_diff = 0.0`, `occ_checksum_match = true`, `fp_match = true`).
- **Ghi chú bug env song song trong cùng một process**:
  - Khi mở hai instance `load_hybrid_environment` đồng thời trong cùng một process (`e1`, `e2` cùng tồn tại), ngay cả baseline vs baseline cũng bị lệch nhẹ action (`12` bước trên `fairbanks_1`, max `5.67e-5`; `99` bước trên `phoenix_5`, max `1.04e-4`).
  - Khi chạy **tuần tự** (đóng env thứ nhất trước khi mở env thứ hai) hoặc chạy ở các worker process riêng biệt (`ProcessPoolExecutor`), sai lệch baseline vs baseline là `0` bước (`0 0`). Do đó `noop` đã được sửa để rollout tuần tự và so sánh với bản ghi baseline.

---

## 2. Kết quả No-op Check (384 bước trên `fairbanks_1` & `phoenix_5`)

Trong 20 ứng viên (10 tham số × 2 hướng thấp/cao), tất cả 10 tên đều có trong `PhysicsOptimalPolicyV10.__init__`:

| Trạng thái | Số lượng | Chi tiết |
|---|---:|---|
| **Active** | **6** | `v10_nv_min_k` (`0.01`, `0.03`), `slab_preheat_eff` (`0.36`, `0.52`), `bang_precool_lead_pad_hr` (`0.0`, `0.12`) |
| **No-op** | **14** | `v10_nv_base_lo` (`0.005`, `0.02`), `v10_nv_k_sigma` (`0.8`, `1.4`), `slab_max_precond_hr` (`6.0`, `10.0`), `slab_preheat_lead_pad_hr` (`0.08`, `0.3`), `bang_preheat_lead_pad_hr` (`0.02`, `0.16`), `eod_off_bias` (`0.98`, `1.06`), `opt_boiler_target_dp_bar` (`1.8`, `2.6`) |

---

## 3. Screen & Line Search trên TRAIN (6 kịch bản × 2.880 bước)

Baseline TRAIN `mean_score = 0.013407926941707067`.

| Nguồn | Ứng viên | `mean_score` | `change_pct` | `extra_fp` | `worst_regression_pct` | `maxdev_excess` |
|---|---|---:|---:|---:|---:|---:|
| Screen | `slab_preheat_eff=0.36` | `0.01340134` | **-0.0491%** | `0` | `+0.0001%` | `0.0000` |
| Screen | `bang_precool_lead_pad_hr=0.12` | `0.01340655` | `-0.0103%` | `0` | `0.0000%` | `0.0000` |
| Screen | `v10_nv_min_k=0.01` | `0.01340796` | `+0.0002%` | `0` | `+0.0046%` | `0.0000` |
| Screen | `v10_nv_min_k=0.03` | `0.01340797` | `+0.0003%` | `0` | `+0.0052%` | `0.0000` |
| Line | `slab_preheat_eff=0.32` | `0.01340808` | `+0.0011%` | `0` | `+0.0860%` | `0.0000` |
| Screen | `bang_precool_lead_pad_hr=0.0` | `0.01340849` | `+0.0042%` | `0` | `+0.0239%` | `0.0000` |
| Screen | `slab_preheat_eff=0.52` | `0.01342906` | `+0.1576%` | `0` | `+0.2536%` | `0.3403` |

- Line search `slab_preheat_eff` dừng tại `0.32` vì loss tăng trở lại (`+0.0011%` so với `-0.0491%` tại `0.36`).

---

## 4. Greedy Combine trên TRAIN

- Ngưỡng tuyển chọn: `change_pct ≤ -0,03%`, `extra_fp = 0`, `maxdev_excess = 0`.
- Chỉ có **`slab_preheat_eff=0.36`** đạt ngưỡng (`bang_precool_lead_pad_hr=0.12` chỉ đạt `-0.0103%`), nên `combine.json` chọn `{"slab_preheat_eff": 0.36}` (`change_pct = -0.0491%`).

---

## 5. Đánh giá DEV-10 (10 kịch bản × 2.880 bước) & VAL-Full

Baseline DEV-10 `mean_score = 0.010117057754199747`; Candidate `{"slab_preheat_eff": 0.36}` đạt `0.010112608509692127`:
- **`change_pct`**: **`-0.0440%`** (chưa đạt gate `≤ -0.10%`)
- **`extra_fp`**: `0`
- **`worst_regression_pct`**: `+0.0001%`
- **`maxdev_excess`**: `0`
- **Kết quả gate DEV**: **FAIL** (`passed_gate = false`).

Chi tiết từng kịch bản DEV-10:

| Kịch bản | Baseline | `slab_preheat_eff=0.36` | Diff % | FP | MaxDev (K) |
|---|---:|---:|---:|---:|---:|
| `building_train_1/atlanta_2` | `0.002435` | `0.002431` | `-0.1599%` | `0→0` | `0.418→0.418` |
| `building_train_1/denver_7` | `0.001774` | `0.001765` | `-0.4944%` | `0→0` | `0.265→0.265` |
| `building_train_1/fairbanks_1` | `0.047158` | `0.047152` | `-0.0125%` | `0→0` | `2.660→2.008` |
| `building_train_1/phoenix_5` | `0.012580` | `0.012580` | `+0.0000%` | `2→2` | `1.356→1.356` |
| `building_train_1/singapore_8` | `0.006839` | `0.006839` | `+0.0000%` | `0→0` | `0.089→0.089` |
| `building_train_2/atlanta_3` | `0.002006` | `0.002006` | `+0.0001%` | `0→0` | `0.306→0.306` |
| `building_train_2/denver_8` | `0.003770` | `0.003769` | `-0.0293%` | `0→0` | `2.367→2.246` |
| `building_train_2/fairbanks_2` | `0.012493` | `0.012468` | `-0.1986%` | `7→7` | `4.846→4.277` |
| `building_train_2/phoenix_6` | `0.007679` | `0.007679` | `+0.0000%` | `0→0` | `0.466→0.466` |
| `building_train_2/singapore_1` | `0.004436` | `0.004436` | `+0.0000%` | `0→0` | `0.066→0.066` |

- **VAL-Full (10 × 8.640)**: **Không chạy** vì DEV gate không đạt.

---

## 6. Quyết định cuối

- Không đóng gói và không nộp Kaggle. **Giữ nguyên submission `59570854` (`0.00916`)**.
- Nhận xét: giảm `slab_preheat_eff` từ `0.44` xuống `0.36` cải thiện tốt kịch bản lạnh/ôn hòa (`denver_7` `-0.494%`, `fairbanks_2` `-0.199%`, `atlanta_2` `-0.160%`, giảm `max_dev_k` trên `fairbanks_1/2` và `denver_8`) nhưng mức cải thiện trung bình trên DEV-10 chỉ đạt `-0.0440%` (tương đương ~`0.000004` ở mức `0.00916`, chưa đủ 1 nấc LB `0.00001`).
