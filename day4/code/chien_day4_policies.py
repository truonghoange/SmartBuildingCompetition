"""Ngày 4 (Châu) — bọc các policy PID của Chiến (nhánh chien) theo giao diện (meta, action_spec) của bộ chấm chung.

Code gốc: ../chien/team_hvac/controllers/{rule_pid.py, day4_pid.py} (trên server: ~/kaggle/chien_day4/controllers).
- Chiến cần occupancy_constant = env.occupancy_normalization_constant. Trong bộ chấm chung (load_hybrid_environment)
  hằng số này = 0.0 → obs num_occupants là số người thật; truyền 0.0 khớp đúng cách Chiến chạy (evaluate_case).
- Tham số Optuna gán bằng setattr sau khi khởi tạo, giống evaluate_case của Chiến.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "chien_day4"))
from controllers.rule_pid import InnerMarginPID, Precondition60PID  # noqa: E402,F401
from controllers.day4_pid import ShutdownWhenEmptyPID, ShutdownWithHeatingCapPID  # noqa: E402

OCC_C = 0.0
OPTUNA_BEST = {   # results/e1d_dev/pid_optuna_candidate.json, trial 13 (Dev 2016 bước)
    "HEATING_PRESSURE_CAP": -0.18866869324253896,
    "REHEAT_FULL_K": 2.518170770074425,
    "RESET_FULL_K": 5.137859937978238,
    "RESET_EFFORT_WEIGHT": 1.141404218946597,
    "RESET_EFFORT_QUANTILE": 0.1701720567994071,
    "zone_damper_full_k": 2.8213691646169115,
}


class ChienShutdown(ShutdownWhenEmptyPID):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec, occupancy_constant=OCC_C)


class ChienHeatCap(ShutdownWithHeatingCapPID):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec, occupancy_constant=OCC_C)


class ChienHeatCapOpt(ChienHeatCap):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        for k, v in OPTUNA_BEST.items():
            setattr(self, k, v)
