# Ngày 3 — Châu (Eval, Analysis & Charts)

```
day3/
├── input/                      # dữ liệu đầu vào (không tự sinh)
│   ├── splits.json             # chia Dev / Val-Fast / Val-Full / Hold-out (hold-out KHÓA tới Ngày 10)
│   ├── selftest_params.json    # tham số cho self-test harness (phải ra y hệt pid_water)
│   └── chien/                  # bàn giao của Chiến
│       ├── Train_Log_E1A.zip   + train_log_e1a/   # log Dev E1a (đã giải nén)
│       └── Parameters.zip      + parameters/      # rule_pid.py, run_e1a.py, e1a_pid_configs.json, pilot Optuna
├── code/
│   ├── run_validate_dev.py           # bộ chấm (mô phỏng run_policy của BTC) — phụ thuộc của các script dưới
│   ├── selftest_ext_policy.py        # policy bọc pid_water để kiểm tra harness
│   ├── day3_ablation.py              # chấm E1a trên dev / val_fast / val_full, bảng ablation + verdict
│   ├── day3_critical_points.py       # Critical Points bộ 1 (85 phòng, AHU on/off)
│   ├── day3_e1a_dev_analysis.py      # phân tích log Dev của Chiến (dịch 1 bước cho khớp)
│   ├── day3_vav_diag.py              # log từng VAV từng bước
│   ├── day3_vav_analysis.py          # phân loại nguyên nhân phòng lệch (logic vs phần cứng)
│   └── day3_nosetback_dev_analysis.py# ngưỡng setback theo OAT đêm — CHỈ Dev
└── output/
    ├── reports/          # ket_qua_day3.md (báo cáo chính), tong_hop_insight.md, yeu_cau_ban_giao_chien.md
    ├── critical_points/  # hình + metric CP bộ 1 (b2 phoenix_6, singapore_1, fairbanks_2)
    ├── ablation/         # ablation_table.csv + từng policy/<split>_<steps>/ (per_scenario, summary, manifest)
    ├── e1a_dev/          # bảng Dev E1a, đối chiếu với log Chiến, hình
    ├── vav/              # chẩn đoán VAV (nguyên nhân, phòng kinh niên, tương quan diện tích/mặt ngoài)
    └── nosetback_dev/    # khối ngày, quét ngưỡng, LOSO, hình
```

Kết luận chính: xem `output/reports/ket_qua_day3.md` mục 5 (ablation dòng 1–2) và mục 6 (ngưỡng setback).

Chạy lại (từ thư mục có starter-kit `.venv`, cần `run_validate_dev.py` cùng thư mục):
```bash
python day3_ablation.py --name E1a_no_setback --policy-file chien_rule_pid.py --class NoSetbackPID --split val_full --steps 8640
python day3_ablation.py --table
```
