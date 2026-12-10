# v11 — Stage 1 Cloud RL: Hierarchical DeepSets PPO (`ppo18 = 0.00918`)

- **Mã nguồn sạch:** [hierarchical_wrapper.py](../../rl/hierarchical_wrapper.py) | [deepsets_policy.py](../../rl/deepsets_policy.py) | [train_stage1_ppo.py](../../rl/train_stage1_ppo.py)
- **Tóm tắt cấu hình:** [ppo18_summary.json](ppo18_summary.json)

### Quyết định thiết kế sống còn (thí nghiệm đối chứng `Variant A` vs `Variant B`):
- **Nhánh bị loại — `Variant B` (Actuator Residual PPO):** Cho RL cộng residual trực tiếp vào lệnh van VAV/SAT/quạt *sau khi* `v10` giải xong. Kết quả: **thua `0/10` kịch bản trên DEV-10 (`+4.288%`) và `0/10` trên Val-10 (`+5.232%`)**. Nguyên nhân: làm nhiễu sự cân bằng giữa giải tích lưới SAT/recirc và MPC trong `v10`.
- **Nhánh thắng — `Variant A` (Hierarchical Context-AHU RL):** RL đứng ở tầng chiến lược *trước* bộ giải giải tích `v10`, chỉ điều chỉnh:
  - **Đầu ra Zone (`2` chiều/phòng):** dịch chuyển biên tiện nghi `d_mlo, d_mhi` (`±0.22 K`).
  - **Đầu ra AHU (`2` chiều/AHU, gộp mean+max DeepSets từ các phòng thuộc AHU đó):** chỉnh thiên kiến chờ MPC `wait_bias / wait_dev`, thời gian bật sớm `precond lead`, độ trễ hysteresis và xu hướng thả trôi cuối ngày `EOD`.
  - **Zero-init ở đầu policy:** tại bước 0 mô hình trùng khớp **100% (`diff = 0`)** với `v10.1` rồi học an toàn bằng PPO trên 10 kịch bản `DEV-10`.

### Kết quả `ppo18`:
- **`Val-Full (8,640)`:** `0.006674` (`-0.701%`, **`10/10` thắng v10**, `FP = 0`)
- **`Holdout-10 (8,640)`:** `0.003424` (`-0.998%`, **`10/10` thắng v10**, `FP = 0`)
- **Kaggle Public LB:** **`0.00918`** (`ref 59424572`).
