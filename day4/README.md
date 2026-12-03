# Ngày 4 — Châu (chấm E1b/E1c, Critical Points bộ 2, mục 3.1)

```
day4/
├── input/
│   ├── splits.json                       # chia tập (khóa), hold-out khóa tới Ngày 10
│   ├── yeu_cau_ban_giao_chien_day3.md    # giao diện policy Chiến cần tuân theo
│   └── chien/                            # ⏳ CHỜ: code + JSON E1b, E1c, PID_rule_v1, kết quả M3
├── code/
│   ├── run_validate_dev.py, day3_ablation.py   # bộ chấm + harness ablation (dùng lại Ngày 3)
│   ├── day4_morning_metrics.py           # chỉ số sáng 06–08h / thứ Hai / đêm / cuối tuần / phút hồi phục
│   └── day4_critical_points_morning.py   # CP bộ 2: zoom giao ca 03–10h, sáng thứ Hai và giữa tuần
└── output/
    ├── reports/   ket_qua_day4_chuan_bi.md (kết quả + cách chấm), bao_cao_3_1_setup_metric.md (nháp báo cáo)
    ├── morning/   morning_<split>_<steps>.csv (Dev 8640, Val-Fast 2016, Val-Full 4032 + 8640)
    └── critical_points/  fig_day4_cp2_fairbanks_8.png, fig_day4_cp2_phoenix_4.png, day4_cp2_metrics.csv
```
