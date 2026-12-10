"""Hằng số vật lý HVAC, biểu giá điện/carbon và bộ tham số khóa v10.1 (PHẦN 1 — CHIẾN).

Mọi giá trị trong file này đều bám sát các phương trình của simulator (`starter-kit/`)
để bảo toàn tính tương thích vật lý trên mọi tòa nhà và khí hậu chưa thấy.
"""

from __future__ import annotations

import math

try:
    from scipy import ndimage as _ndimage
except Exception:
    _ndimage = None

AIR_RHO_CP = 1.2 * 1006.0           # 1207.2 W / (m^3/s * K)
WATER_RHO_CP = 1000.0 * 4180.0      # 4.18e6 W / (m^3/s * K)
BOILER_TANK_CAP_J_PER_K = 6.27e6    # 1.5 m^3 * 4.18e6 J/(m^3*K)
VAV_MAX_DISCHARGE_K = 308.15        # 35 C physical cap in vav.py
MIN_STATIC_PRESSURE_PA = 200.0
MAX_STATIC_PRESSURE_PA = 2000.0
MIN_DAMPER = 0.1
MAX_RECIRC = 0.7
FAN_EFF = 0.9
CHILLER_COP = 3.5
DEFAULT_VAV_KV = 0.108
WATER_CAP_PER_SQRT_BAR = WATER_RHO_CP * (DEFAULT_VAV_KV / 3600.0)   # 125.4 W/(K*sqrt(bar))
MAX_WATER_CAP_PER_VAV = WATER_CAP_PER_SQRT_BAR * math.sqrt(20.0)    # 560.8 W/K
PUMP_EFF = 0.98
STEP_HR = 5.0 / 60.0
STEP_SEC = 300.0
AIR_CAP_RATE_PER_M2 = (1.2 * 1005.0 * 3.0) / 300.0                  # 12.06 W/(K*m^2)
PERSON_SENSIBLE_W = 70.0

C_ELEC_PER_AHU = 80000.0
C_GAS_PER_AHU = 205000.0
WEEKDAY_ELEC_PRICE = (
    16.0, 16.0, 16.0, 16.0, 16.0, 16.0,
    18.0, 18.0, 18.0, 18.0, 18.0, 18.0,
    20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0,
    16.0, 16.0, 16.0, 16.0, 16.0,
)
CARBON_BY_HOUR = (
    88.20, 87.79, 87.88, 87.83, 88.00, 88.20,
    89.71, 93.98, 98.86, 100.79, 101.39, 101.78,
    102.59, 103.44, 104.14, 104.74, 102.07, 97.04,
    93.58, 92.46, 91.73, 90.69, 89.77, 89.00,
)
GAS_PRICE_USD_PER_KWH = 0.0256
GAS_CARBON_KG_PER_KWH = 0.1872          # v9 value (kept for bitwise parity when guards=False)
GAS_CARBON_EXACT_KG_PER_KWH = 53.12 / 293.07107  # 0.181253 kg/kWh exact from constants.py


# Base v9 locked params inside v10 (bitwise parity reference when all v10 flags are False).
LOCKED_V9_BASE_PARAMS: dict[str, object] = {
    "use_geom_gcap": True,
    "use_exact_mixed_sat": True,
    "use_newsvendor_margin": True,
    "use_on_vs_wait_mpc": True,
    "use_smart_precond": False,
    "use_min_tw_boiler": False,
    "use_adaptive_holiday": True,
    "use_gain_step_model": True,
    "use_slab_precond": True,
    "use_pontryagin_eod": True,
    "use_opt_boiler_dp_eod": True,
    "use_cool_tight_margin": False,
    "use_vent_floor_batch": False,
    "use_pump_aware_eval": False,
    "use_two_node_observer": False,
    "use_thermal_occ_sensing": False,
    "use_sparse_pulse_sleep": False,
    "use_adaptive_bang_precond": False,
    "use_exact_boiler_ashp_v10": False,
    "use_universal_kaggle_guards": False,
    "use_v10_tight_margin": False,
    "gain_init_w_m2": 6.5,
    "gain_adapt_alpha": 0.35,
    "gain_heat_start_frac": 0.0,
    "gain_heat_ramp_hr": 0.35,
    "gain_cool_morn_pad_scale": 0.35,
    "slab_max_precond_hr": 8.5,
    "slab_deficit_thresh_k": 17.5,
    "slab_drag_coeff": 3.80,
    "slab_drag_power": 1.40,
    "slab_min_rate_k_hr": 1.0,
    "slab_preheat_lead_pad_hr": 0.18,
    "slab_preheat_eff": 0.44,
    "slab_preheat_arrival_blend": 0.25,
    "slab_boiler_precharge_lead_hr": 0.30,
    "slab_deep_freeze_thresh_k": 17.5,
    "eod_window_hr": 0.50,
    "eod_off_bias": 1.02,
    "eod_unc_scale": 0.15,
    "eod_max_dev_k": 3.0,
    "eod_use_occ_surv": True,
    "eod_margin_relax_steps": 4,
    "opt_boiler_target_dp_bar": 2.2,
    "opt_boiler_discharge_ratio": 0.72,
    "opt_boiler_min_heavy_w": 35000.0,
    "opt_boiler_max_tau_hr": 1.2,
    "opt_boiler_eod_hr": 2.1,
    "opt_boiler_detect_ashp": True,
}

LOCKED_V10_OVERRIDES = {
    "use_two_node_observer": True,
    "use_thermal_occ_sensing": True,
    "occ_track_morning": True,
    "occ_use_urem_closure": True,
    "obs_trend_alpha": 0.45,
    "use_adaptive_bang_precool": True,
    "use_exact_boiler_ashp_v10": True,
    "use_universal_kaggle_guards": True,
    "occ_morn_local_bg_max": 0.12,
    "occ_release_cold_k": 6.0,
    "occ_release_cold_fri_k": 15.0,
    "occ_release_warm_k": 15.0,
}
LOCKED_V10_PARAMS = {**LOCKED_V9_BASE_PARAMS, **LOCKED_V10_OVERRIDES}
