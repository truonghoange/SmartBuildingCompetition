# `final_solution/` — Bộ Mã Nguồn Sạch & Tài Liệu Bảo Vệ (`0.00916` Kaggle Public LB)

> **Tách module gọn gàng, giữ 100% độ chính xác từng bit (`diff = 0.0`) so với bài nộp Kaggle chính thức `ref 59570854` (`0.00916` Public LB).**  
> Không chỉnh sửa các thư mục gốc (`starter-kit/`, `team_hvac/`, `temp/`) để bảo toàn toàn bộ dấu vết SHA-256 và bằng chứng thực nghiệm.

---

## 1. Cấu trúc thư mục theo 3 mảng bảo vệ BTL (Hoàng · Chiến · Châu)

```text
final_solution/
├── physics/                        # 👈 PHẦN 1 (CHIẾN): Tầng Vật lý v10.1
│   ├── constants.py                # Hằng số HVAC, biểu giá điện/carbon & khóa v10.1
│   ├── building_setup.py           # Khởi tạo tòa nhà, diện tích zone_map, giải mã obs
│   ├── thermal_observer.py         # Bộ quan sát nhiệt 2 nút + Cảm biến hiện diện Bayesian
│   ├── ahu_vav_optimizer.py        # Giải tích lưới (SAT, recirc), MPC 3 bước & Pontryagin EOD
│   └── controller.py               # PhysicsOptimalPolicyV10 (vòng lặp get_action 6 pha)
│
├── rl/                             # 👈 PHẦN 2 (HOÀNG): Tầng RL Phân cấp & Suy luận NumPy
│   ├── hierarchical_wrapper.py     # Giao tiếp RL -> Physics (chỉnh margin & AHU, zero=v10)
│   ├── deepsets_policy.py          # Mạng DeepSets 12-D bất biến thứ tự phòng (388 tham số head)
│   ├── inference_actor.py          # Suy luận thuần NumPy + cổng mild_weather_margin (5–9°C)
│   ├── env_wrapper.py              # Gymnasium wrapper xuất đặc trưng 12-D & action mask
│   ├── train_stage1_ppo.py         # Giai đoạn 1 (Kaggle Cloud): Multi-bldg PPO (-> 0.00918)
│   └── train_stage2_crn_es.py      # Giai đoạn 2 (Kaggle Cloud): 2-Bldg CRN ES (-> 0.00917)
│
├── evaluation/                     # 👈 PHẦN 3 (CHÂU): Kiểm chứng, Chia tập & Số liệu
│   ├── splits.py                   # 4 tập Dev / Val / Blind Holdout / Stress chống rò rỉ
│   ├── verify_parity.py            # Kiểm chứng diff = 0.0, SHA-256, equivariance & safety
│   └── run_benchmark.py            # CLI chạy chấm điểm từng tập (v10 vs final)
│
├── evolution/                      # 📚 Lộ trình tiến hóa v01 -> v12 (mỗi phiên bản 1 thư mục)
│   ├── README.md                   # Bảng tổng kết 12 chặng tiến hóa
│   ├── v01_baseline_physics/       # v01 (0.1704) -> v10.1 (0.00922) -> v11 (0.00918) -> v12 (0.00916)
│   └── ...
│
├── weights/
│   └── ppo18_es_weather.json       # Trọng số chính thức của bài nộp 0.00916 (SHA-256 cố định)
│
└── docs/
    ├── PHAN_CONG_VA_HOC_BAO_VE.md  # Sơ đồ kiến trúc + gói học thuộc & Q&A cho từng người
    └── BANG_SO_LIEU_CHINH_THUC.md  # Bảng số liệu đã kiểm toán nguồn gốc & các ablation âm
```

---

## 2. Hai lệnh cần nhớ (chạy từ thư mục gốc repo)

### Kiểm chứng tương đương từng bit (`diff = 0.0`, mất ~15 giây):
```powershell
./.venv/Scripts/python.exe final_solution/evaluation/verify_parity.py
```

### Chạy chấm điểm lại một tập bất kỳ:
```powershell
# Chạy Val-Fast 10 ngày (2,880 bước) cho bản 0.00916
./.venv/Scripts/python.exe final_solution/evaluation/run_benchmark.py --mode final --split val --workers 4

# Chạy Blind Holdout-10 (8,640 bước = 30 ngày)
./.venv/Scripts/python.exe final_solution/evaluation/run_benchmark.py --mode final --split holdout --workers 4
```

---

## 3. Lộ trình đọc hiểu nhanh trong 1 buổi tối

1. **Đọc chung (15 phút):** Mở [PHAN_CONG_VA_HOC_BAO_VE.md](docs/PHAN_CONG_VA_HOC_BAO_VE.md) để nắm sơ đồ 1 bước điều khiển 5 phút và phân công Q&A.
2. **Đọc lịch sử theo mốc (20 phút):** Lướt [evolution/README.md](evolution/README.md) và `README.md` trong từng folder `v01..v12`.
3. **Đọc sâu đúng mảng của mình (45–60 phút):**
   - **Chiến:** `physics/constants.py` → `thermal_observer.py` → `ahu_vav_optimizer.py` → `controller.py`.
   - **Hoàng:** `rl/hierarchical_wrapper.py` → `deepsets_policy.py` → `inference_actor.py` → `train_stage2_crn_es.py`.
   - **Châu:** `evaluation/splits.py` → `verify_parity.py` → `docs/BANG_SO_LIEU_CHINH_THUC.md`.
