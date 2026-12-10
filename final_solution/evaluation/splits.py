"""Định nghĩa 4 tập kịch bản chống rò rỉ dữ liệu (`Dev / Val / Blind Holdout / Stress`) (PHẦN 3 — CHÂU)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SK = ROOT / "starter-kit"
ORIG_SCEN = SK / "smart_buildings" / "training_scenarios"
STRESS_SCEN = ROOT / "temp" / "stress" / "scenarios_unshrunk"

ScenarioEntry = tuple[Path, str, str]

# 1. Tập Huấn luyện & Điều chỉnh (Tòa 1 [39 phòng] & Tòa 2 [85 phòng], đủ 5 khí hậu)
DEV_SCENS: list[ScenarioEntry] = [
    (ORIG_SCEN, "building_train_1", "fairbanks_1"),
    (ORIG_SCEN, "building_train_1", "phoenix_5"),
    (ORIG_SCEN, "building_train_1", "singapore_8"),
    (ORIG_SCEN, "building_train_1", "denver_7"),
    (ORIG_SCEN, "building_train_1", "atlanta_2"),
    (ORIG_SCEN, "building_train_2", "fairbanks_2"),
    (ORIG_SCEN, "building_train_2", "phoenix_6"),
    (ORIG_SCEN, "building_train_2", "singapore_1"),
    (ORIG_SCEN, "building_train_2", "denver_8"),
    (ORIG_SCEN, "building_train_2", "atlanta_3"),
]

# 2. Tập Thẩm định (Tòa 7 [36 phòng] & Tòa 8 [30 phòng], đủ 5 khí hậu — không train lên)
VAL_SCENS: list[ScenarioEntry] = [
    (ORIG_SCEN, "building_train_7", "atlanta_8"),
    (ORIG_SCEN, "building_train_7", "denver_5"),
    (ORIG_SCEN, "building_train_7", "fairbanks_7"),
    (ORIG_SCEN, "building_train_7", "phoenix_3"),
    (ORIG_SCEN, "building_train_7", "singapore_6"),
    (ORIG_SCEN, "building_train_8", "atlanta_1"),
    (ORIG_SCEN, "building_train_8", "denver_6"),
    (ORIG_SCEN, "building_train_8", "fairbanks_8"),
    (ORIG_SCEN, "building_train_8", "phoenix_4"),
    (ORIG_SCEN, "building_train_8", "singapore_7"),
]

# 3. Tập Hold-out mù (Tòa 4 [54 phòng] & Tòa 5 [79 phòng], đủ 5 khí hậu — chỉ đo xác nhận cuối)
HOLDOUT_SCENS: list[ScenarioEntry] = [
    (ORIG_SCEN, "building_train_4", "atlanta_5"),
    (ORIG_SCEN, "building_train_4", "denver_2"),
    (ORIG_SCEN, "building_train_4", "fairbanks_4"),
    (ORIG_SCEN, "building_train_4", "phoenix_8"),
    (ORIG_SCEN, "building_train_4", "singapore_3"),
    (ORIG_SCEN, "building_train_5", "atlanta_6"),
    (ORIG_SCEN, "building_train_5", "denver_3"),
    (ORIG_SCEN, "building_train_5", "fairbanks_5"),
    (ORIG_SCEN, "building_train_5", "phoenix_1"),
    (ORIG_SCEN, "building_train_5", "singapore_4"),
]

# 4. Tập Stress kiểm tra giới hạn khắc nghiệt (Minneapolis cực lạnh + tòa 1202/1204/1206 chưa co)
STRESS_SCENS: list[ScenarioEntry] = [
    (STRESS_SCEN, "building_1202", "fairbanks_3"),
    (STRESS_SCEN, "building_1204", "denver_1"),
    (STRESS_SCEN, "building_1206", "minneapolis_1"),
    (STRESS_SCEN, "building_1206", "phoenix_5"),
    (STRESS_SCEN, "building_train_7", "minneapolis_2"),
    (STRESS_SCEN, "building_train_8", "fairbanks_3"),
    (STRESS_SCEN, "building_train_8", "minneapolis_1"),
]


def get_split(name: str, steps_override: int | None = None) -> tuple[list[ScenarioEntry], int]:
    """Trả về `(danh_sách_kịch_bản, số_bước_mặc_định)` cho tên split chuẩn."""
    key = name.strip().lower()
    mapping = {
        "dev": (DEV_SCENS, 2880),
        "dev10": (DEV_SCENS, 2880),
        "val": (VAL_SCENS, 2880),
        "val10_fast": (VAL_SCENS, 2880),
        "val_full": (VAL_SCENS, 8640),
        "holdout": (HOLDOUT_SCENS, 8640),
        "holdout_full": (HOLDOUT_SCENS, 8640),
        "stress": (STRESS_SCENS, 2880),
        "stress7": (STRESS_SCENS, 2880),
    }
    if key not in mapping:
        raise ValueError(f"Split không hợp lệ: {name}. Hợp lệ: {sorted(mapping)}")
    scens, default_steps = mapping[key]
    return list(scens), int(steps_override) if steps_override is not None else default_steps
