"""Physics-optimal HVAC controller v9 (Refined from strict Dev-only thermodynamic autopsy & ablation).

Built directly on v8 (0.006853 local All-30, 30/30 wins vs v7) with cleanly toggleable,
first-principles physics upgrades (reproduces v8 bitwise when all v9 flags are False):

1. Exact 5x Internal-Gain Step Model (`use_gain_step_model`):
   - Extracts floor area A_i (m^2) from zone_map and decomposes free thermal drift into
     base drift + exact comfort-mode 5x internal-gain step (06:00 ON, 19:00 OFF), aligned
     to the simulator's 1-step sensor latency (cm_lag3, cm_lag2, cm_lag1, cm_now) and
     adapted online.
   - Asymmetric heating protection: preserves full morning heating pad and conservative
     heating-side gain anticipation during 06:00-06:15 while cutting cooling morning comfort
     losses by ~89% and eliminating post-spike pred_err_ema overcooling.

2. Joint Boiler-Tw / Pump-dP Optimization + Exact Tank-Energy EOD Discharge + ASHP Detection
   (`use_opt_boiler_dp_eod`):
   - During sustained occupied heating (when remaining daily heat demand >> stored tank heat),
     targets low pump dP (2.5-4.0 bar -> Tw rises toward 348-350 K), slashing pump electricity
     P_pump ~ dP^(3/2) by ~50-65% and expanding VAV coil-knee capacity at tiny tank loss.
   - Does NOT overcharge boiler during unoccupied morning preheat (zero UnEC penalty on mild
     days or holidays), and automatically transitions to exact tank discharge (Tw -> 310 K)
     once stored tank energy covers remaining daily load (~0 stranded MJ at 19:00).
   - Auto-detects tankless ASHP heat sources at runtime for unseen buildings.

3. Heating-Only Deep-Soak Slab-Aware Preconditioning (`use_slab_precond`):
   - Preserves v8's optimal cooling preconditioning while fixing deep cold-soak winter warm-ups
     (e.g., 59-hr weekend freeze in Fairbanks / Denver / Atlanta): models cold concrete slab
     absorption for deep deficits (>6-8 K), accounts for realistic boiler tank ramp, and unlocks
     extended preheat horizon (>3.5h) only when deep freeze physically requires it.

4. Refined Pontryagin Finite-Horizon EOD Coasting & Shutdown (`use_pontryagin_eod`):
   - Unbiased terminal comfort expectation vs unrecoverable terminal HVAC energy over the final
     steps before evening_start_hour, plus smooth EOD safety-margin relaxation.

5. Tighter Asymmetric Cooling Margins / Zero Wasteful Pre-Cooling (`use_cool_tight_margin`):
   - Unlocked by Module 1's ~89% reduction in cooling comfort loss: trims over-conservative
     cooling margin & removes net-negative uniform TOU/econ pre-cooling shifts on exterior zones.

6. Exact Pump-Aware SAT/Recirc & Guarded Ventilation-Floor (s, S) Batching (`use_vent_floor_batch`):
   - Self-gating 200 Pa pulse-and-sleep batching strictly before departure window (zero empty-evening
     UnEC waste) plus pump-electricity awareness in _eval_ahu_candidate.

Lives exclusively inside temp/.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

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
GAS_CARBON_KG_PER_KWH = 0.1872


class PhysicsOptimalPolicyV9:
    """First-principles Physics-Optimal HVAC Controller v9."""

    name = "physics_opt_v9"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        # --- v8 locked base feature toggles ---
        use_geom_gcap: bool = True,
        use_exact_mixed_sat: bool = True,
        use_newsvendor_margin: bool = True,
        use_on_vs_wait_mpc: bool = True,
        use_smart_precond: bool = False,
        use_min_tw_boiler: bool = False,
        use_adaptive_holiday: bool = True,
        # --- v9 refined modular feature toggles ---
        use_gain_step_model: bool = False,
        use_slab_precond: bool = False,
        use_pontryagin_eod: bool = False,
        use_opt_boiler_dp_eod: bool = False,
        use_cool_tight_margin: bool = False,
        use_vent_floor_batch: bool = False,
        use_pump_aware_eval: bool = False,
        # --- Module 1: Exact 5x Internal-Gain Step params ---
        gain_init_w_m2: float = 6.5,
        gain_adapt_alpha: float = 0.35,
        gain_heat_start_frac: float = 0.0,
        gain_heat_ramp_hr: float = 0.35,
        gain_cool_morn_pad_scale: float = 0.35,
        # --- Module 2: Heating-Only Deep-Soak Slab Precond params ---
        slab_max_precond_hr: float = 8.5,
        slab_deficit_thresh_k: float = 17.5,
        slab_drag_coeff: float = 3.80,
        slab_drag_power: float = 1.40,
        slab_min_rate_k_hr: float = 1.0,
        slab_preheat_lead_pad_hr: float = 0.18,
        slab_preheat_eff: float = 0.44,
        slab_preheat_arrival_blend: float = 0.25,
        slab_boiler_precharge_lead_hr: float = 0.30,
        slab_deep_freeze_thresh_k: float = 17.5,
        # --- Module 3: Refined Pontryagin Bellman EOD params ---
        eod_window_hr: float = 0.50,
        eod_off_bias: float = 1.02,
        eod_unc_scale: float = 0.15,
        eod_max_dev_k: float = 3.0,
        eod_use_occ_surv: bool = True,
        eod_margin_relax_steps: int = 4,
        # --- Module 4: Joint Boiler-Tw / Pump-dP + Tank Discharge ---
        opt_boiler_target_dp_bar: float = 2.2,
        opt_boiler_discharge_ratio: float = 0.72,
        opt_boiler_min_heavy_w: float = 35000.0,
        opt_boiler_max_tau_hr: float = 1.2,
        opt_boiler_eod_hr: float = 2.1,
        opt_boiler_detect_ashp: bool = True,
        # --- Module 5: Asymmetric Tight Cooling Margin & Zero Wasteful Precool ---
        cool_nv_base_hi: float = 0.010,
        cool_nv_k_sigma: float = 1.15,
        cool_nv_min_k: float = 0.022,
        cool_nv_max_k: float = 0.20,
        cool_tou_precool_k: float = 0.0,
        cool_econ_flush_k: float = 0.0,
        cool_precond_extra_k: float = 0.28,
        # --- Module 6: Guarded Ventilation-Floor (s, S) Batching ---
        batch_p_static_max_pa: float = 250.0,
        batch_max_horizon: int = 3,
        batch_max_charge_k: float = 0.45,
        batch_min_savings_bias: float = 1.06,
        batch_max_p_ratio: float = 1.25,
        # --- v8 locked parameters ---
        margin_lo: float = 0.14,
        margin_hi: float = 0.14,
        hyst_heat: float = 0.26,
        hyst_cool: float = 0.24,
        hyst_heavy_scale_heat: float = 0.08,
        hyst_heavy_scale_cool: float = 0.12,
        nv_base_lo: float = 0.020,
        nv_base_hi: float = 0.020,
        nv_k_sigma: float = 1.45,
        nv_min_k: float = 0.035,
        nv_max_k: float = 0.26,
        nv_morning_pad_k: float = 0.12,
        nv_morning_dur_hr: float = 0.55,
        nv_step_damping: float = 0.95,
        mpc_horizon: int = 3,
        mpc_unc_k_sigma: float = 1.40,
        mpc_unc_min_k: float = 0.030,
        mpc_wait_bias: float = 1.05,
        mpc_term_discount: float = 0.92,
        mpc_max_wait_dev_k: float = 0.0,
        step_damping: float = 0.90,
        init_g_cap: float = 2000.0,
        geom_g_intercept: float = 450.0,
        geom_g_slope_per_m2: float = 15.0,
        min_g_cap: float = 350.0,
        max_g_cap: float = 15000.0,
        g_alpha: float = 0.20,
        drift_alpha_off: float = 0.35,
        drift_alpha_on: float = 0.28,
        bias_alpha: float = 0.12,
        bias_max_k: float = 3.0,
        bias_to_free_weight: float = 0.72,
        morning_gain_ff_k: float = 0.75,
        preheat_eff: float = 0.44,
        preheat_min_rate_k_hr: float = 2.0,
        preheat_max_rate_k_hr: float = 24.0,
        preheat_lead_pad_hr: float = 0.15,
        precool_eff: float = 0.45,
        precool_min_rate_k_hr: float = 2.8,
        precool_max_rate_k_hr: float = 14.0,
        precool_lead_pad_hr: float = 0.18,
        max_precond_hr: float = 3.5,
        precond_heat_extra_k: float = 0.08,
        precond_cool_extra_k: float = 0.45,
        preheat_arrival_blend: float = 0.10,
        smart_preheat_eff: float = 0.62,
        smart_preheat_min_rate_k_hr: float = 3.2,
        smart_preheat_lead_pad_hr: float = 0.10,
        smart_preheat_arrival_blend: float = 0.60,
        smart_precool_eff: float = 0.62,
        smart_precool_lead_pad_hr: float = 0.12,
        smart_precond_cool_extra_k: float = 0.22,
        boiler_precharge_hr: float = 0.55,
        boiler_target_dp_bar: float = 14.0,
        boiler_temp_margin_k: float = 3.0,
        boiler_eod_discharge_hr: float = 1.8,
        boiler_min_active_k: float = 310.0,
        boiler_max_active_k: float = 350.0,
        eod_coast_hr: float = 1.8,
        holiday_detect_offset_hr: float = 0.34,
        early_evening_shutdown: bool = True,
        min_dp_bar: float = 0.05,
        coil_knee_frac: float = 0.99,
        use_economizer: bool = True,
        hot_no_reheat_oat_k: float = 296.0,
        diurnal_precool_k: float = 1.60,
        diurnal_oat_peak_thresh_k: float = 306.0,
        diurnal_swing_full_k: float = 8.0,
        tou_precool_k: float = 0.50,
        tou_precool_start_hr: float = 9.5,
        econ_flush_k: float = 1.80,
        predawn_econ_flush_k: float = 1.50,
    ) -> None:
        self.meta = building_meta_data
        self.action_spec = action_spec

        # v8 flags
        self.use_geom_gcap = bool(use_geom_gcap)
        self.use_exact_mixed_sat = bool(use_exact_mixed_sat)
        self.use_newsvendor_margin = bool(use_newsvendor_margin)
        self.use_on_vs_wait_mpc = bool(use_on_vs_wait_mpc)
        self.use_smart_precond = bool(use_smart_precond)
        self.use_min_tw_boiler = bool(use_min_tw_boiler)
        self.use_adaptive_holiday = bool(use_adaptive_holiday)

        # v9 flags
        self.use_gain_step_model = bool(use_gain_step_model)
        self.use_slab_precond = bool(use_slab_precond)
        self.use_pontryagin_eod = bool(use_pontryagin_eod)
        self.use_opt_boiler_dp_eod = bool(use_opt_boiler_dp_eod)
        self.use_cool_tight_margin = bool(use_cool_tight_margin)
        self.use_vent_floor_batch = bool(use_vent_floor_batch)
        self.use_pump_aware_eval = bool(use_pump_aware_eval)

        # v9 params
        self.gain_init_w_m2 = float(gain_init_w_m2)
        self.gain_adapt_alpha = float(gain_adapt_alpha)
        self.gain_heat_start_frac = float(gain_heat_start_frac)
        self.gain_heat_ramp_hr = float(gain_heat_ramp_hr)
        self.gain_cool_morn_pad_scale = float(gain_cool_morn_pad_scale)

        self.slab_max_precond_hr = float(slab_max_precond_hr)
        self.slab_deficit_thresh_k = float(slab_deficit_thresh_k)
        self.slab_drag_coeff = float(slab_drag_coeff)
        self.slab_drag_power = float(slab_drag_power)
        self.slab_min_rate_k_hr = float(slab_min_rate_k_hr)
        self.slab_preheat_lead_pad_hr = float(slab_preheat_lead_pad_hr)
        self.slab_preheat_eff = float(slab_preheat_eff)
        self.slab_preheat_arrival_blend = float(slab_preheat_arrival_blend)
        self.slab_boiler_precharge_lead_hr = float(slab_boiler_precharge_lead_hr)
        self.slab_deep_freeze_thresh_k = float(slab_deep_freeze_thresh_k)

        self.eod_window_hr = float(eod_window_hr)
        self.eod_off_bias = float(eod_off_bias)
        self.eod_unc_scale = float(eod_unc_scale)
        self.eod_max_dev_k = float(eod_max_dev_k)
        self.eod_use_occ_surv = bool(eod_use_occ_surv)
        self.eod_margin_relax_steps = int(max(1, eod_margin_relax_steps))

        self.opt_boiler_target_dp_bar = float(opt_boiler_target_dp_bar)
        self.opt_boiler_discharge_ratio = float(opt_boiler_discharge_ratio)
        self.opt_boiler_min_heavy_w = float(opt_boiler_min_heavy_w)
        self.opt_boiler_max_tau_hr = float(opt_boiler_max_tau_hr)
        self.opt_boiler_eod_hr = float(opt_boiler_eod_hr)
        self.opt_boiler_detect_ashp = bool(opt_boiler_detect_ashp)

        self.cool_nv_base_hi = float(cool_nv_base_hi)
        self.cool_nv_k_sigma = float(cool_nv_k_sigma)
        self.cool_nv_min_k = float(cool_nv_min_k)
        self.cool_nv_max_k = float(cool_nv_max_k)
        self.cool_tou_precool_k = float(cool_tou_precool_k)
        self.cool_econ_flush_k = float(cool_econ_flush_k)
        self.cool_precond_extra_k = float(cool_precond_extra_k)

        self.batch_p_static_max_pa = float(batch_p_static_max_pa)
        self.batch_max_horizon = int(max(2, min(5, batch_max_horizon)))
        self.batch_max_charge_k = float(batch_max_charge_k)
        self.batch_min_savings_bias = float(batch_min_savings_bias)
        self.batch_max_p_ratio = float(batch_max_p_ratio)

        # v8 params
        self.margin_lo = float(margin_lo)
        self.margin_hi = float(margin_hi)
        self.hyst_heat = 0.0 if self.use_newsvendor_margin else float(hyst_heat)
        self.hyst_cool = 0.0 if self.use_newsvendor_margin else float(hyst_cool)
        self.hyst_heavy_scale_heat = float(hyst_heavy_scale_heat)
        self.hyst_heavy_scale_cool = float(hyst_heavy_scale_cool)

        self.nv_base_lo = float(nv_base_lo)
        self.nv_base_hi = float(nv_base_hi)
        self.nv_k_sigma = float(nv_k_sigma)
        self.nv_min_k = float(nv_min_k)
        self.nv_max_k = float(nv_max_k)
        self.nv_morning_pad_k = float(nv_morning_pad_k)
        self.nv_morning_dur_hr = float(nv_morning_dur_hr)

        self.mpc_horizon = int(max(2, min(4, mpc_horizon)))
        self.mpc_unc_k_sigma = float(mpc_unc_k_sigma)
        self.mpc_unc_min_k = float(mpc_unc_min_k)
        self.mpc_wait_bias = float(mpc_wait_bias)
        self.mpc_term_discount = float(mpc_term_discount)
        self.mpc_max_wait_dev_k = float(mpc_max_wait_dev_k)

        self.step_damping = float(nv_step_damping) if self.use_newsvendor_margin else float(step_damping)
        self.init_g_cap = float(init_g_cap)
        self.geom_g_intercept = float(geom_g_intercept)
        self.geom_g_slope_per_m2 = float(geom_g_slope_per_m2)
        self.min_g_cap = float(min_g_cap) if self.use_geom_gcap else 450.0
        self.max_g_cap = float(max_g_cap)
        self.g_alpha = float(g_alpha)
        self.drift_alpha_off = float(drift_alpha_off)
        self.drift_alpha_on = float(drift_alpha_on)
        self.bias_alpha = float(bias_alpha)
        self.bias_max_k = float(bias_max_k)
        self.bias_to_free_weight = float(bias_to_free_weight)
        self.morning_gain_ff_k = float(morning_gain_ff_k)

        if self.use_smart_precond:
            self.preheat_eff = float(smart_preheat_eff)
            self.preheat_min_rate_k_hr = float(smart_preheat_min_rate_k_hr)
            self.preheat_lead_pad_hr = float(smart_preheat_lead_pad_hr)
            self.preheat_arrival_blend = float(smart_preheat_arrival_blend)
            self.precool_eff = float(smart_precool_eff)
            self.precool_lead_pad_hr = float(smart_precool_lead_pad_hr)
            self.precond_cool_extra_k = float(smart_precond_cool_extra_k)
        else:
            self.preheat_eff = float(preheat_eff)
            self.preheat_min_rate_k_hr = float(preheat_min_rate_k_hr)
            self.preheat_lead_pad_hr = float(preheat_lead_pad_hr)
            self.preheat_arrival_blend = float(preheat_arrival_blend)
            self.precool_eff = float(precool_eff)
            self.precool_lead_pad_hr = float(precool_lead_pad_hr)
            self.precond_cool_extra_k = float(precond_cool_extra_k)

        self.preheat_max_rate_k_hr = float(preheat_max_rate_k_hr)
        self.precool_min_rate_k_hr = float(precool_min_rate_k_hr)
        self.precool_max_rate_k_hr = float(precool_max_rate_k_hr)
        self.max_precond_hr = float(max_precond_hr)
        self.precond_heat_extra_k = float(precond_heat_extra_k)

        self.boiler_precharge_hr = float(boiler_precharge_hr)
        self.boiler_target_dp_bar = float(boiler_target_dp_bar)
        self.boiler_temp_margin_k = float(boiler_temp_margin_k)
        self.boiler_eod_discharge_hr = float(boiler_eod_discharge_hr)
        self.boiler_min_active_k = float(boiler_min_active_k)
        self.boiler_max_active_k = float(boiler_max_active_k)

        self.eod_coast_hr = float(eod_coast_hr)
        self.holiday_detect_offset_hr = float(holiday_detect_offset_hr)
        self.early_evening_shutdown = bool(early_evening_shutdown)
        self.min_dp_bar = float(min_dp_bar)
        self.coil_knee_frac = float(coil_knee_frac)
        self.use_economizer = bool(use_economizer)
        self.hot_no_reheat_oat_k = float(hot_no_reheat_oat_k)

        if self.use_newsvendor_margin:
            self.diurnal_precool_k = 0.0
            self.diurnal_oat_peak_thresh_k = 307.0
            self.diurnal_swing_full_k = 8.0
            self.tou_precool_k = self.cool_tou_precool_k if self.use_cool_tight_margin else 0.25
            self.tou_precool_start_hr = 10.5
            self.econ_flush_k = self.cool_econ_flush_k if self.use_cool_tight_margin else 0.90
            self.predawn_econ_flush_k = 0.0
        else:
            self.diurnal_precool_k = float(diurnal_precool_k)
            self.diurnal_oat_peak_thresh_k = float(diurnal_oat_peak_thresh_k)
            self.diurnal_swing_full_k = float(diurnal_swing_full_k)
            self.tou_precool_k = float(tou_precool_k)
            self.tou_precool_start_hr = float(tou_precool_start_hr)
            self.econ_flush_k = float(econ_flush_k)
            self.predawn_econ_flush_k = float(predawn_econ_flush_k)

        # Metadata parsing
        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.recirc_indices = list(building_meta_data["recirculation_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.zone_action_indices = building_meta_data["zone_action_indices"]
        self.field_names = list(building_meta_data["observation_field_names"])
        self.field_to_idx = {n: i for i, n in enumerate(self.field_names)}

        self.comfort_lo, self.comfort_hi = map(float, building_meta_data["comfort_temp_window"])
        self.eco_lo, self.eco_hi = map(float, building_meta_data["eco_temp_window"])
        self.morning_start_hour = float(building_meta_data["morning_start_hour"])
        self.evening_start_hour = float(building_meta_data["evening_start_hour"])

        obs_norm = building_meta_data.get("observation_normalization_metadata", {})
        zt_stat = obs_norm.get("zone_air_temperature_sensor", {"sample_mean": 295.0, "sample_std": 5.0})
        self.zt_mean = float(zt_stat["sample_mean"])
        self.zt_std = float(zt_stat["sample_std"])

        act_norm = building_meta_data.get("action_normalization_metadata", {})
        self.sat_min, self.sat_max = self._action_bounds(act_norm, "supply_air_temperature_setpoint", 285.0, 305.0)
        self.sp_min, self.sp_max = self._action_bounds(act_norm, "supply_air_static_pressure_setpoint", 0.0, 2000.0)
        self.swt_min, self.swt_max = self._action_bounds(act_norm, "supply_water_temperature_setpoint", 310.0, 350.0)
        self.dp_min, self.dp_max = self._action_bounds(act_norm, "differential_pressure_setpoint", 0.0, 20.0)

        self.hod_sin_idx = self.field_to_idx["hod_sin_000"]
        self.hod_cos_idx = self.field_to_idx["hod_cos_000"]
        self.dow_sin_idx = self.field_to_idx["dow_sin_000"]
        self.dow_cos_idx = self.field_to_idx["dow_cos_000"]
        self.num_occ_idx = self.field_to_idx.get("num_occupants")
        self.hws_temp_idx = self.field_to_idx.get("hws_supply_water_temperature_sensor")

        self.n_ahu = len(self.temp_indices)
        self.water_temp_act_idx = self.water_indices[0] if self.water_indices else None
        self.water_dp_act_idx = self.pressure_indices[-1] if len(self.pressure_indices) > self.n_ahu else None
        self.water_discrete_idx = self.n_discrete - 1

        ahu_assign = building_meta_data["ahu_zone_assignments"]
        ahu_ids = sorted(ahu_assign.keys(), key=self._num_suffix)[: self.n_ahu]
        self.ahus: list[dict[str, Any]] = []
        self.all_zone_t_idxs: list[int] = []
        self._room_by_tidx: dict[int, str] = {}

        for k, ahu_id in enumerate(ahu_ids):
            rooms = ahu_assign[ahu_id]
            zones = []
            for room in rooms:
                vav_id = room.replace("room_", "VAV_", 1)
                t_idx = self.field_to_idx.get(f"{vav_id}_zone_air_temperature_sensor")
                if t_idx is None:
                    continue
                flow_idx = self.field_to_idx.get(f"{vav_id}_supply_air_flowrate_setpoint")
                acts = self.zone_action_indices.get(vav_id, {})
                zones.append({
                    "room": room,
                    "vav_id": vav_id,
                    "t_idx": t_idx,
                    "flow_idx": flow_idx,
                    "damper_idx": acts.get("supply_air_damper_percentage_command"),
                    "reheat_idx": acts.get("reheat_valve_percentage_command"),
                })
                self.all_zone_t_idxs.append(t_idx)
                self._room_by_tidx[t_idx] = room

            oat_idx = self.field_to_idx.get(f"ahs_{ahu_id}_outside_air_temperature_sensor")
            self.ahus.append({
                "ahu_id": ahu_id,
                "k": k,
                "temp_idx": self.temp_indices[k],
                "pressure_idx": self.pressure_indices[k] if k < len(self.pressure_indices) else None,
                "recirc_idx": self.recirc_indices[k] if k < len(self.recirc_indices) else None,
                "run_idx": k,
                "oat_idx": oat_idx,
                "zones": zones,
            })

        self.n_zones_total = max(1, len(self.all_zone_t_idxs))

        # Geometry extraction: floor area (m^2)
        need_geom = self.use_geom_gcap or self.use_gain_step_model
        room_areas_m2 = self._extract_room_areas_m2(building_meta_data) if need_geom else {}
        self._g_cap: dict[int, float] = {}
        self._area_m2: dict[int, float] = {}
        self._gain_step: dict[int, float] = {}

        for t_idx in self.all_zone_t_idxs:
            rn = self._room_by_tidx[t_idx]
            area = room_areas_m2.get(rn, 100.0)
            self._area_m2[t_idx] = area
            if self.use_geom_gcap and rn in room_areas_m2:
                g0 = self.geom_g_intercept + self.geom_g_slope_per_m2 * area
                self._g_cap[t_idx] = float(np.clip(g0, self.min_g_cap, self.max_g_cap))
            else:
                self._g_cap[t_idx] = self.init_g_cap

            g_step_0 = (self.gain_init_w_m2 * area) / max(self._g_cap[t_idx], 350.0)
            self._gain_step[t_idx] = float(np.clip(g_step_0, 0.12, 0.70))

        self._g_updates: dict[int, int] = {t: 0 for t in self.all_zone_t_idxs}
        self._drift: dict[int, float] = {t: 0.0 for t in self.all_zone_t_idxs}
        self._pred_bias: dict[int, float] = {t: 0.0 for t in self.all_zone_t_idxs}
        self._pred_err_ema: dict[int, float] = {t: 0.10 for t in self.all_zone_t_idxs}
        self._prev_raw_hat: dict[int, float] = {}
        self._prev_obs_temps: dict[int, float] = {}
        self._prev_dt: dict[int, float] = {}
        self._prev_q_hvac: dict[int, float] = {}
        self._hvac_lag1: dict[int, tuple[bool, float, float, float]] = {}
        self._hvac_lag2: dict[int, tuple[bool, float, float, float]] = {}

        # Internal-gain comfort-mode lag trackers
        self._cm_lag1: bool = False
        self._cm_lag2: bool = False
        self._cm_lag3: bool = False

        # ASHP runtime detection state
        self._is_ashp: bool = False
        self._proven_boiler: bool = False
        self._prev_tw_sp: float | None = None
        self._prev_tw_obs: float | None = None
        self._ashp_votes: int = 0

        self._ahu_mode: list[int] = [0] * self.n_ahu
        self._cur_day: int = -1
        self._max_occ_today: float = 0.0
        self._max_occ_ever: float = 0.0
        self._min_occ_seen: float | None = None
        self._max_oat_24h: float = 295.0
        self._min_oat_24h: float = 295.0
        self._coil_heat_ema_w: float = 0.0
        self._step: int = 0

    @staticmethod
    def _num_suffix(name: str) -> int:
        m = re.search(r"(\d+)", name)
        return int(m.group(1)) if m else 0

    def _extract_room_areas_m2(self, meta: dict[str, Any]) -> dict[str, float]:
        """Extract exact room_i floor area (m^2) via 4-connected components on zone_map."""
        zm = meta.get("zone_map")
        if zm is None:
            zm = meta.get("floor_plan")
        if zm is None or _ndimage is None:
            return {}
        try:
            arr = np.asarray(zm)
            if arr.ndim != 2:
                return {}
            lbl, n_comp = _ndimage.label(arr == 0)
            if n_comp != len(self.all_zone_t_idxs):
                return {}
            cnts = np.bincount(lbl.ravel())
            return {f"room_{i}": float(cnts[i]) * 0.04 for i in range(1, n_comp + 1) if cnts[i] > 0}
        except Exception:
            return {}

    @staticmethod
    def _action_bounds(act_norm: dict, key_substr: str, d_min: float, d_max: float) -> tuple[float, float]:
        for k, v in act_norm.items():
            if key_substr in k:
                return float(v["min_native_value"]), float(v["max_native_value"])
        return d_min, d_max

    def _to_norm(self, val: float, vmin: float, vmax: float) -> float:
        if vmax <= vmin:
            return -1.0
        return float(np.clip(2.0 * (val - vmin) / (vmax - vmin) - 1.0, -1.0, 1.0))

    def _reward_weights_per_watt(self, hour_f: float, is_weekday: bool, oat: float = 290.0) -> tuple[float, float]:
        """Exact simulator reward loss per Watt of electricity and heating thermal load."""
        h = int(hour_f) % 24
        elec_usd_kwh = (WEEKDAY_ELEC_PRICE[h] if is_weekday else 16.0) / 100.0
        elec_kg_kwh = CARBON_BY_HOUR[h] / 1000.0

        max_e_kw = (C_ELEC_PER_AHU * self.n_ahu) / 1000.0
        max_g_kw = (C_GAS_PER_AHU * self.n_ahu) / 1000.0

        denom_cost = max_e_kw * elec_usd_kwh + max_g_kw * GAS_PRICE_USD_PER_KWH
        denom_carb = max_e_kw * elec_kg_kwh + max_g_kw * GAS_CARBON_KG_PER_KWH

        w_elec_per_w = (0.2 * elec_usd_kwh / denom_cost + 0.2 * elec_kg_kwh / denom_carb) / 1000.0
        if self._is_ashp and self.use_opt_boiler_dp_eod and self.opt_boiler_detect_ashp:
            oat_c = oat - 273.15
            cop = max(1.0, min(5.0, 3.2 + (oat_c - 7.0) * 0.05))
            w_heat_per_w = w_elec_per_w / cop
        else:
            w_heat_per_w = (0.2 * GAS_PRICE_USD_PER_KWH / denom_cost + 0.2 * GAS_CARBON_KG_PER_KWH / denom_carb) / 1000.0
        return w_elec_per_w, w_heat_per_w

    def _comfort_loss_vec(self, temps: np.ndarray, lo: float, hi: float) -> float:
        dev = np.maximum(0.0, np.maximum(temps - hi, lo - temps))
        if not np.any(dev > 0.0):
            return 0.0
        shortfall = np.where(dev <= 5.0, dev / 5.0, 1.0 + ((dev - 5.0) / 5.0) ** 2)
        return float(0.6 * np.sum(shortfall) / self.n_zones_total)

    def _decode_time(self, obs: np.ndarray) -> tuple[float, int]:
        ang_h = math.atan2(float(obs[self.hod_sin_idx]), float(obs[self.hod_cos_idx]))
        if ang_h < 0.0:
            ang_h += 2.0 * math.pi
        hour_f = 24.0 * ang_h / (2.0 * math.pi)
        if hour_f >= 23.999:
            hour_f = 0.0

        ang_d = math.atan2(float(obs[self.dow_sin_idx]), float(obs[self.dow_cos_idx]))
        if ang_d < 0.0:
            ang_d += 2.0 * math.pi
        day_i = int(round(7.0 * ang_d / (2.0 * math.pi))) % 7
        return hour_f, day_i

    def _decode_occupancy(self, obs: np.ndarray, hour_f: float, is_weekday: bool) -> float:
        """Recover exact occupant count from normalized obs[num_occupants] = (n - c) / (c + 1)."""
        if self.num_occ_idx is None:
            return 1.0
        raw = float(obs[self.num_occ_idx])
        is_off_hours = (not is_weekday) or (hour_f < self.morning_start_hour - 1e-4) or (hour_f >= self.evening_start_hour - 1e-4)
        if self._min_occ_seen is None or raw < self._min_occ_seen:
            self._min_occ_seen = raw
        if abs(raw) < 1e-4:
            return 0.0
        if self._min_occ_seen < -0.5:
            scale = 1.0 / max(1.0 + self._min_occ_seen, 1e-4)
            n_est = (raw - self._min_occ_seen) * scale
            if n_est < 0.25 and (self._min_occ_seen < -0.985 or is_off_hours or self._step > 6):
                return 0.0
            return max(0.0, n_est)
        if (raw - self._min_occ_seen) < 1e-4 and raw <= 0.0 and (is_off_hours or self._step > 6):
            return 0.0
        return max(0.0, raw - min(0.0, self._min_occ_seen))

    def _is_comfort_schedule_at(self, hour_f: float, day_i: int) -> bool:
        return (day_i < 5) and (self.morning_start_hour - 1e-4 <= hour_f < self.evening_start_hour - 1e-4)

    def _update_online_model_and_predict(
        self, obs_temps: dict[int, float], hour_f: float, cm_now: bool
    ) -> dict[int, float]:
        skip_g_update = self.use_geom_gcap and (
            (self.morning_start_hour - 0.05 <= hour_f <= self.morning_start_hour + 0.30)
            or (self.evening_start_hour - 0.05 <= hour_f <= self.evening_start_hour + 0.30)
        )
        gain_flip = self.use_gain_step_model and (self._cm_lag2 != self._cm_lag3) and self._step > 3

        pred_now: dict[int, float] = {}
        for t_idx, t_obs in obs_temps.items():
            if t_idx in self._prev_raw_hat and self._step > 2:
                e_pred = float(np.clip(t_obs - self._prev_raw_hat[t_idx], -self.bias_max_k, self.bias_max_k))
                self._pred_bias[t_idx] = (
                    (1.0 - self.bias_alpha) * self._pred_bias[t_idx] + self.bias_alpha * e_pred
                )
                self._pred_bias[t_idx] = float(np.clip(self._pred_bias[t_idx], -self.bias_max_k, self.bias_max_k))
                res_err = abs(t_obs - (self._prev_raw_hat[t_idx] + self._pred_bias[t_idx]))
                self._pred_err_ema[t_idx] = 0.88 * self._pred_err_ema[t_idx] + 0.12 * min(res_err, 1.0)

            if t_idx in self._prev_obs_temps and t_idx in self._hvac_lag2:
                dt = t_obs - self._prev_obs_temps[t_idx]
                ahu_on, g_air, t_sup, q_rh = self._hvac_lag2[t_idx]
                q_hvac = (g_air * (t_sup - t_obs) + q_rh) if ahu_on else 0.0

                if not skip_g_update and t_idx in self._prev_dt and t_idx in self._prev_q_hvac:
                    ddt = dt - self._prev_dt[t_idx]
                    dq = q_hvac - self._prev_q_hvac[t_idx]
                    if abs(dq) > 2500.0 and abs(ddt) > 0.35 and (dq * ddt) > 0.0:
                        g_obs = float(np.clip(dq / ddt, self.min_g_cap, self.max_g_cap))
                        if self.use_geom_gcap:
                            self._g_updates[t_idx] += 1
                            a_eff = max(self.g_alpha, 1.0 / (self._g_updates[t_idx] + 1.2))
                        else:
                            a_eff = self.g_alpha
                        self._g_cap[t_idx] = (1.0 - a_eff) * self._g_cap[t_idx] + a_eff * g_obs

                if not ahu_on:
                    raw_drift = float(np.clip(dt, -10.0, 10.0))
                    d_alpha = self.drift_alpha_off
                else:
                    dt_pred = q_hvac / self._g_cap[t_idx]
                    raw_drift = float(np.clip(dt - dt_pred, -10.0, 10.0))
                    d_alpha = self.drift_alpha_on

                if self.use_gain_step_model:
                    if gain_flip and ((not ahu_on) or (q_rh < 100.0)):
                        if self._cm_lag2 and not self._cm_lag3:
                            g_meas = float(np.clip(raw_drift - self._drift[t_idx], 0.0, 1.5))
                        else:
                            g_meas = float(np.clip(self._drift[t_idx] + self._gain_step[t_idx] - raw_drift, 0.0, 1.5))
                        self._gain_step[t_idx] = (
                            (1.0 - self.gain_adapt_alpha) * self._gain_step[t_idx] + self.gain_adapt_alpha * g_meas
                        )
                    base_obs = float(np.clip(raw_drift - (self._gain_step[t_idx] if self._cm_lag2 else 0.0), -10.0, 10.0))
                    self._drift[t_idx] = (1.0 - d_alpha) * self._drift[t_idx] + d_alpha * base_obs
                else:
                    self._drift[t_idx] = (1.0 - d_alpha) * self._drift[t_idx] + d_alpha * raw_drift

                self._prev_dt[t_idx] = dt
                self._prev_q_hvac[t_idx] = q_hvac

            if t_idx in self._hvac_lag1 and self._step > 1:
                ahu_on1, g_air1, t_sup1, q_rh1 = self._hvac_lag1[t_idx]
                g_c = self._g_cap[t_idx]
                if self.use_gain_step_model and self._cm_lag1:
                    g_add1 = self._gain_step[t_idx]
                    # Cold-wall-safe Smith predictor: during morning ramp-up on cold rooms,
                    # don't hallucinate full air warming before cold walls absorb the step gain.
                    hrs_m = hour_f - self.morning_start_hour
                    if 0.0 <= hrs_m < self.gain_heat_ramp_hr and t_obs < self.comfort_lo + 1.2:
                        ramp_m = hrs_m / max(self.gain_heat_ramp_hr, 0.05)
                        g_add1 *= self.gain_heat_start_frac + (1.0 - self.gain_heat_start_frac) * ramp_m
                else:
                    g_add1 = 0.0
                t_free1 = t_obs + self._drift[t_idx] + g_add1
                if not ahu_on1:
                    t_raw = t_free1
                else:
                    t_raw = (g_c * t_free1 + g_air1 * t_sup1 + q_rh1) / (g_c + g_air1)
                self._prev_raw_hat[t_idx] = t_raw
                t_hat = t_raw + self._pred_bias[t_idx]
                pred_now[t_idx] = float(np.clip(t_hat, t_obs - 8.0, t_obs + 8.0))
            else:
                self._prev_raw_hat[t_idx] = t_obs
                pred_now[t_idx] = t_obs

            self._prev_obs_temps[t_idx] = t_obs

        self._cm_lag3 = self._cm_lag2
        self._cm_lag2 = self._cm_lag1
        self._cm_lag1 = cm_now
        return pred_now

    def _eval_ahu_candidate(
        self,
        r: float,
        t_sp: float,
        z_temps: np.ndarray,
        z_free_heat: np.ndarray,
        z_free_cool: np.ndarray,
        z_gcaps: np.ndarray,
        z_action_type: np.ndarray,
        t_next_des_arr: np.ndarray,
        q_cool_zones: np.ndarray,
        tgt_lo: np.ndarray,
        tgt_hi: np.ndarray,
        vav_qmax: np.ndarray,
        ahu_max_flow: float,
        oat: float,
        t_water_cur: float,
        w_elec: float,
        w_gas: float,
        in_occupied_window: bool,
    ) -> tuple[float, float, float, float, float, np.ndarray, np.ndarray, np.ndarray]:
        """Exact 1-step AHU + VAV + Reheat (+ optional pump) physics evaluator in exact simulator reward units."""
        n_z = len(z_temps)
        t_ret_init = float(np.mean(z_temps))
        t_mix0 = r * t_ret_init + (1.0 - r) * oat
        t_sup0 = min(t_mix0, t_sp)

        t_w_phys0 = max(t_water_cur, t_sup0 + 1.0)
        if t_sup0 < VAV_MAX_DISCHARGE_K - 1.0 and t_w_phys0 > t_sup0 + 1.0:
            c_air_knee = MAX_WATER_CAP_PER_VAV * (t_w_phys0 - t_sup0) / (VAV_MAX_DISCHARGE_K - t_sup0)
            q_air_knee = self.coil_knee_frac * (c_air_knee / AIR_RHO_CP)
        else:
            q_air_knee = 2.0
        t_dis_cap = min(VAV_MAX_DISCHARGE_K, max(t_sup0, t_w_phys0 - 1.0))

        q_flow_req = np.zeros(n_z, dtype=np.float64)
        cool_mask = z_action_type == -1
        heat_mask = z_action_type == 1

        if np.any(cool_mask):
            denom = np.maximum(t_next_des_arr[cool_mask] - t_sup0, 0.5)
            q_c = np.where(
                t_next_des_arr[cool_mask] > t_sup0 + 0.3,
                q_cool_zones[cool_mask] / (AIR_RHO_CP * denom),
                vav_qmax[cool_mask],
            )
            q_flow_req[cool_mask] = np.minimum(vav_qmax[cool_mask], q_c)

        if np.any(heat_mask):
            q_net = z_gcaps[heat_mask] * np.maximum(0.0, t_next_des_arr[heat_mask] - z_free_heat[heat_mask])
            dt_heat = np.maximum(t_dis_cap - t_next_des_arr[heat_mask], 2.0)
            q_need = q_net / (AIR_RHO_CP * dt_heat)
            q_flow_req[heat_mask] = np.minimum(vav_qmax[heat_mask], np.minimum(q_air_knee, q_need))

        max_frac = float(np.max(q_flow_req / vav_qmax)) if n_z > 0 else 0.0
        p_st = float(np.clip(MAX_STATIC_PRESSURE_PA * (max_frac ** 2), MIN_STATIC_PRESSURE_PA, MAX_STATIC_PRESSURE_PA))
        sqrt_p = math.sqrt(p_st / MAX_STATIC_PRESSURE_PA)
        dampers = np.clip(q_flow_req / (vav_qmax * sqrt_p), 0.0, 1.0)
        actual_flows = np.maximum(dampers, MIN_DAMPER) * vav_qmax * sqrt_p
        tot_flow = float(np.sum(actual_flows))
        if tot_flow > ahu_max_flow:
            actual_flows = actual_flows * (ahu_max_flow / tot_flow)
            tot_flow = ahu_max_flow

        t_ret = float(np.dot(actual_flows, z_temps) / max(tot_flow, 1e-6))
        t_mix = r * t_ret + (1.0 - r) * oat
        t_sup = min(t_mix, t_sp)
        t_w_phys = max(t_water_cur, t_sup + 1.0)
        max_water_coil_w = MAX_WATER_CAP_PER_VAV * max(0.0, t_w_phys - t_sup)

        g_air = AIR_RHO_CP * actual_flows
        q_coil = np.zeros(n_z, dtype=np.float64)

        if np.any(heat_mask):
            q_req_h = np.maximum(
                0.0,
                z_gcaps[heat_mask] * (t_next_des_arr[heat_mask] - z_free_heat[heat_mask])
                + g_air[heat_mask] * (t_next_des_arr[heat_mask] - t_sup),
            )
            max_c_h = np.minimum(g_air[heat_mask] * max(0.0, VAV_MAX_DISCHARGE_K - t_sup), max_water_coil_w)
            q_coil[heat_mask] = np.minimum(q_req_h, max_c_h)

        idle_mask = z_action_type == 0
        if np.any(idle_mask):
            t_no_rh = (z_gcaps[idle_mask] * z_free_heat[idle_mask] + g_air[idle_mask] * t_sup) / (z_gcaps[idle_mask] + g_air[idle_mask])
            need_rh_idle = (t_no_rh < tgt_lo[idle_mask]) & ((oat <= self.hot_no_reheat_oat_k) | (t_no_rh < self.comfort_lo))
            if np.any(need_rh_idle):
                q_req_i = np.where(need_rh_idle, (z_gcaps[idle_mask] + g_air[idle_mask]) * (tgt_lo[idle_mask] - t_no_rh), 0.0)
                max_c_i = np.minimum(g_air[idle_mask] * max(0.0, VAV_MAX_DISCHARGE_K - t_sup), max_water_coil_w)
                q_coil[idle_mask] = np.minimum(q_req_i, max_c_i)

        z_free_eff = np.where(cool_mask, z_free_cool, z_free_heat)
        t_next = (z_gcaps * z_free_eff + g_air * t_sup + q_coil) / (z_gcaps + g_air)

        fan_w = (2.0 - r) * tot_flow * p_st / FAN_EFF
        chill_w = tot_flow * AIR_RHO_CP * max(0.0, t_mix - t_sup) / CHILLER_COP
        gas_w = float(np.sum(q_coil))

        pump_w = 0.0
        if self.use_pump_aware_eval and gas_w > 10.0:
            w_gap = max(t_w_phys - t_sup, 5.0)
            cw_arr = q_coil / w_gap
            max_cw_ahu = float(np.max(cw_arr))
            dp_ahu = float(np.clip((max_cw_ahu / WATER_CAP_PER_SQRT_BAR) ** 2, self.min_dp_bar, self.dp_max))
            q_water_tot = float(np.sum(cw_arr)) / WATER_RHO_CP
            pump_w = q_water_tot * (dp_ahu * 1e5) / PUMP_EFF

        energy_cost = w_elec * (fan_w + chill_w + pump_w) + w_gas * gas_w
        if in_occupied_window:
            comf_cost = self._comfort_loss_vec(t_next, self.comfort_lo, self.comfort_hi)
            margin_breach_hi = np.maximum(0.0, t_next - tgt_hi)
            margin_breach_lo = np.maximum(0.0, tgt_lo - t_next)
            soft_margin_pen = (0.015 / self.n_zones_total) * float(np.sum(margin_breach_hi + margin_breach_lo))
            unmet_c = np.sum(np.maximum(0.0, t_next[cool_mask] - t_next_des_arr[cool_mask])) if np.any(cool_mask) else 0.0
            unmet_h = np.sum(np.maximum(0.0, t_next_des_arr[heat_mask] - t_next[heat_mask])) if np.any(heat_mask) else 0.0
            track_pen = soft_margin_pen + (0.002 / self.n_zones_total) * float(unmet_c + unmet_h)
        else:
            comf_cost = 0.0
            unmet_c = np.sum(np.maximum(0.0, t_next[cool_mask] - t_next_des_arr[cool_mask])) if np.any(cool_mask) else 0.0
            unmet_h = np.sum(np.maximum(0.0, t_next_des_arr[heat_mask] - t_next[heat_mask])) if np.any(heat_mask) else 0.0
            track_pen = (0.08 / self.n_zones_total) * float(unmet_c + unmet_h)

        total_cost = energy_cost + comf_cost + track_pen
        return total_cost, fan_w + pump_w, chill_w, gas_w, p_st, dampers, actual_flows, t_next

    def _choose_sat_and_recirc_exact(
        self,
        z_temps: np.ndarray,
        z_free_heat: np.ndarray,
        z_free_cool: np.ndarray,
        z_gcaps: np.ndarray,
        z_action_type: np.ndarray,
        t_next_des_arr: np.ndarray,
        q_cool_zones: np.ndarray,
        tgt_lo: np.ndarray,
        tgt_hi: np.ndarray,
        vav_qmax: np.ndarray,
        ahu_max_flow: float,
        oat: float,
        t_water_cur: float,
        w_elec: float,
        w_gas: float,
        need_heat: bool,
        in_occupied_window: bool,
    ) -> tuple[float, float, float, float, float, float]:
        t_ret_init = float(np.mean(z_temps))
        t_mix_70 = MAX_RECIRC * t_ret_init + (1.0 - MAX_RECIRC) * oat

        candidates: list[tuple[float, float]] = [(MAX_RECIRC, self.sat_min), (MAX_RECIRC, self.sat_max)]

        sats = (287.0, 289.0, 291.0, 293.0, 295.0, 296.5) if need_heat else (287.0, 290.0, 292.5, 294.5, 296.0)
        for sat in sats:
            if self.sat_min < sat < self.sat_max and sat < t_mix_70 - 0.2:
                candidates.append((MAX_RECIRC, sat))

        if self.use_economizer and oat < t_ret_init - 0.5:
            for target_mix in (285.0, 288.0, 290.5, 292.5, 294.5, 295.8):
                if oat <= target_mix < t_ret_init - 0.4:
                    f_oa = (t_ret_init - target_mix) / max(t_ret_init - oat, 1e-3)
                    r = float(np.clip(1.0 - f_oa, 0.0, MAX_RECIRC))
                    candidates.append((r, self.sat_max))
            if not need_heat:
                candidates.append((0.0, self.sat_max))
                if oat > self.sat_min + 0.5:
                    candidates.append((0.0, self.sat_min))
            elif oat > 280.0:
                candidates.append((0.0, self.sat_max))
                if oat > self.sat_min + 0.5:
                    candidates.append((0.0, self.sat_min))
                    candidates.append((0.0, 291.0))

        seen = set()
        uniq_cands = []
        for r, sp in candidates:
            key = (round(r, 3), round(sp, 2))
            if key not in seen:
                seen.add(key)
                uniq_cands.append((r, sp))

        best_cost = float("inf")
        best_res = (MAX_RECIRC, self.sat_min, 0.0, 0.0, 0.0, 0.0)
        for r, sp in uniq_cands:
            cost, fan_w, chill_w, gas_w, p_st, _, _, _ = self._eval_ahu_candidate(
                r, sp, z_temps, z_free_heat, z_free_cool, z_gcaps, z_action_type,
                t_next_des_arr, q_cool_zones, tgt_lo, tgt_hi, vav_qmax, ahu_max_flow,
                oat, t_water_cur, w_elec, w_gas, in_occupied_window,
            )
            if cost < best_cost:
                best_cost = cost
                best_res = (r, sp, cost, fan_w, chill_w, gas_w)
        return best_res

    def _choose_cooling_sat_and_recirc_v7(
        self,
        z_temps: np.ndarray,
        oat: float,
        q_cool_zones: np.ndarray,
        vav_qmax: np.ndarray,
        ahu_max_flow: float,
        need_heat: bool,
    ) -> tuple[float, float]:
        hot_mask = q_cool_zones > 10.0
        min_hot_t = float(np.min(z_temps[hot_mask])) if np.any(hot_mask) else float(np.max(z_temps))
        t_ret_init = float(np.mean(z_temps))
        t_mix_70 = MAX_RECIRC * t_ret_init + (1.0 - MAX_RECIRC) * oat

        candidates: list[tuple[float, float]] = [(MAX_RECIRC, self.sat_min)]
        if t_mix_70 <= min_hot_t - 1.5:
            candidates.append((MAX_RECIRC, self.sat_max))

        if self.use_economizer and oat < t_ret_init - 0.6:
            if oat > self.sat_min + 0.5:
                candidates.append((0.0, self.sat_min))
            if oat <= min_hot_t - 1.2:
                candidates.append((0.0, self.sat_max))
                for target_mix in (self.sat_min, min_hot_t - 7.0, min_hot_t - 4.0):
                    if oat <= target_mix < t_ret_init - 0.5:
                        f_oa = (t_ret_init - target_mix) / max(t_ret_init - oat, 1e-3)
                        r = float(np.clip(1.0 - f_oa, 0.0, MAX_RECIRC))
                        candidates.append((r, self.sat_max))

        best_pair = (MAX_RECIRC, self.sat_min)
        best_cost_w = float("inf")
        for r, t_sp in candidates:
            t_mix = r * t_ret_init + (1.0 - r) * oat
            t_sup = min(t_mix, t_sp)
            if t_sup >= min_hot_t - 0.8:
                continue
            q_req = np.zeros_like(q_cool_zones)
            if np.any(hot_mask):
                dt_c = np.maximum(z_temps[hot_mask] - t_sup, 0.8)
                q_req[hot_mask] = np.minimum(vav_qmax[hot_mask], q_cool_zones[hot_mask] / (AIR_RHO_CP * dt_c))
            max_frac = float(np.max(q_req / vav_qmax))
            p_st = float(np.clip(MAX_STATIC_PRESSURE_PA * (max_frac ** 2), MIN_STATIC_PRESSURE_PA, MAX_STATIC_PRESSURE_PA))
            sqrt_p = math.sqrt(p_st / MAX_STATIC_PRESSURE_PA)
            dampers = np.clip(q_req / (vav_qmax * sqrt_p), MIN_DAMPER, 1.0)
            flows = dampers * vav_qmax * sqrt_p
            q_tot = float(np.sum(flows))
            if q_tot > ahu_max_flow:
                flows = flows * (ahu_max_flow / q_tot)
                q_tot = ahu_max_flow
            t_ret = float(np.dot(flows, z_temps) / max(q_tot, 1e-6))
            t_mix = r * t_ret + (1.0 - r) * oat
            t_sup = min(t_mix, t_sp)
            delivered = flows[hot_mask] * AIR_RHO_CP * np.maximum(z_temps[hot_mask] - t_sup, 0.0)
            unmet_w = float(np.sum(np.maximum(0.0, q_cool_zones[hot_mask] - delivered)))
            fan_w = (2.0 - r) * q_tot * p_st / FAN_EFF
            chill_w = q_tot * AIR_RHO_CP * max(0.0, t_mix - t_sup) / CHILLER_COP
            mixed_pen = (0.3 * AIR_RHO_CP * max(0.0, t_mix_70 - t_sup) * 0.25) if need_heat else 0.0
            total_w = fan_w + chill_w + mixed_pen + 5.0 * unmet_w
            if total_w < best_cost_w:
                best_cost_w = total_w
                best_pair = (r, t_sp)
        return best_pair

    def _simulate_ahu_horizon_cost(
        self,
        first_step_off: bool,
        z_temps_0: np.ndarray,
        z_drifts_heat: np.ndarray,
        z_drifts_cool: np.ndarray,
        z_bias_term: np.ndarray,
        z_unc: np.ndarray,
        z_gcaps: np.ndarray,
        vav_qmax: np.ndarray,
        ahu_max_flow: float,
        tgt_lo: np.ndarray,
        tgt_hi: np.ndarray,
        recirc_on: float,
        t_sup_sp_on: float,
        oat: float,
        t_water_cur: float,
        w_elec: float,
        w_gas: float,
        cool_gain_ff_0: float,
    ) -> float:
        """Exact H-step rollout comparing ON_NOW vs WAIT_1 (OFF at s=0) in exact simulator reward units."""
        H = self.mpc_horizon
        t_cur = z_temps_0.copy()
        tot_cost = 0.0
        n_z = len(t_cur)
        mid = 0.5 * (tgt_lo + tgt_hi)

        for s in range(H):
            ff_s = cool_gain_ff_0 if s == 0 else 0.0
            z_free_h = t_cur + z_drifts_heat + z_bias_term
            z_free_c = t_cur + z_drifts_cool + z_bias_term + ff_s

            if s == 0 and first_step_off:
                t_next = np.where(z_drifts_cool >= 0.0, z_free_c, z_free_h)
                c_lo = self._comfort_loss_vec(t_next - z_unc, self.comfort_lo, self.comfort_hi)
                c_hi = self._comfort_loss_vec(t_next + z_unc, self.comfort_lo, self.comfort_hi)
                tot_cost += max(c_lo, c_hi)
                t_cur = t_next
                continue

            if s > 0:
                need_h_s = bool(np.any((z_free_h - z_unc) < self.comfort_lo)) and (
                    oat <= self.hot_no_reheat_oat_k or bool(np.any(z_free_h < self.comfort_lo))
                )
                need_c_s = bool(np.any((z_free_c + z_unc) > self.comfort_hi))
                if not need_h_s and not need_c_s:
                    t_cur = np.where(z_drifts_cool >= 0.0, z_free_c, z_free_h)
                    continue
            else:
                need_h_s = bool(np.any(np.maximum(tgt_lo - t_cur, tgt_lo - z_free_h) > 0.0)) and (
                    oat <= self.hot_no_reheat_oat_k or bool(np.any(np.minimum(t_cur, z_free_h) < self.comfort_lo))
                )
                need_c_s = bool(np.any(np.maximum(t_cur - tgt_hi, z_free_c - tgt_hi) > 0.0))

            z_act = np.zeros(n_z, dtype=np.int32)
            t_nd = z_free_h.copy()
            q_cool = np.zeros(n_z, dtype=np.float64)
            for j in range(n_z):
                if need_h_s and (z_free_h[j] < tgt_lo[j] or t_cur[j] < tgt_lo[j]):
                    if t_cur[j] < mid[j] + 0.25:
                        z_act[j] = 1
                        t_nd[j] = min(
                            self.comfort_hi - 0.5,
                            z_free_h[j] + self.step_damping * max(0.0, tgt_lo[j] - z_free_h[j]),
                        )
                        if z_free_h[j] < self.comfort_lo:
                            t_nd[j] = max(t_nd[j], tgt_lo[j])
                elif need_c_s and (z_free_c[j] > tgt_hi[j] or t_cur[j] > tgt_hi[j]):
                    if t_cur[j] > mid[j] - 0.25:
                        z_act[j] = -1
                        t_nd[j] = max(
                            self.comfort_lo + 0.30,
                            z_free_c[j] - self.step_damping * max(0.0, z_free_c[j] - tgt_hi[j]),
                        )
                        if z_free_c[j] > self.comfort_hi:
                            t_nd[j] = min(t_nd[j], tgt_hi[j])
                        q_cool[j] = z_gcaps[j] * max(0.0, z_free_c[j] - t_nd[j])

            r_use = recirc_on if need_c_s else MAX_RECIRC
            sp_use = t_sup_sp_on if need_c_s else self.sat_max
            step_cost, _, _, _, _, _, _, t_next = self._eval_ahu_candidate(
                r_use, sp_use, t_cur, z_free_h, z_free_c, z_gcaps, z_act,
                t_nd, q_cool, tgt_lo, tgt_hi, vav_qmax, ahu_max_flow,
                oat, t_water_cur, w_elec, w_gas, True,
            )
            tot_cost += step_cost
            t_cur = t_next

        t_ret_end = float(np.mean(t_cur))
        t_mix_end = MAX_RECIRC * t_ret_end + (1.0 - MAX_RECIRC) * oat
        heat_mult = 1.0 + max(0.0, self.comfort_lo - t_mix_end) / max(VAV_MAX_DISCHARGE_K - self.comfort_lo, 5.0)
        cool_mult = (1.0 + max(0.0, t_mix_end - self.comfort_hi) / max(self.comfort_hi - self.sat_min, 5.0)) / CHILLER_COP

        h_mask = (z_drifts_heat < -0.01) & (t_cur < self.comfort_lo + 0.40)
        c_mask = (z_drifts_cool > 0.01) & (t_cur > self.comfort_hi - 0.40)
        if np.any(h_mask):
            d_h = np.maximum(0.0, (self.comfort_lo + 0.40) - t_cur[h_mask])
            tot_cost += self.mpc_term_discount * w_gas * heat_mult * float(np.sum(z_gcaps[h_mask] * d_h))
        if np.any(c_mask):
            d_c = np.maximum(0.0, t_cur[c_mask] - (self.comfort_hi - 0.40))
            tot_cost += self.mpc_term_discount * w_elec * cool_mult * float(np.sum(z_gcaps[c_mask] * d_c))

        return tot_cost

    def _eod_should_shut_ahu(
        self,
        k_rem: int,
        occ: float,
        z_temps: np.ndarray,
        z_eff_drifts: np.ndarray,
        z_bias_term: np.ndarray,
        z_unc: np.ndarray,
        z_gcaps: np.ndarray,
        z_action_type: np.ndarray,
        t_next_des_arr: np.ndarray,
        q_cool_zones: np.ndarray,
        tgt_lo: np.ndarray,
        tgt_hi: np.ndarray,
        vav_qmax: np.ndarray,
        ahu_max_flow: float,
        recirc: float,
        t_sup_sp: float,
        oat: float,
        t_water_cur: float,
        w_elec: float,
        w_gas: float,
    ) -> bool:
        """Exact Pontryagin finite-horizon Bellman test: shut AHU OFF for remaining k_rem steps vs run ON."""
        if k_rem < 1 or k_rem > 8:
            return False

        step_d = z_eff_drifts + z_bias_term
        unc_pad = self.eod_unc_scale * z_unc
        p_dep = 1.0 / 36.0
        n_occ = max(1.0, occ)

        def surv(s_step: int) -> float:
            if not self.eod_use_occ_surv:
                return 1.0
            p_stay_one = (1.0 - p_dep) ** s_step
            return float(1.0 - (1.0 - p_stay_one) ** n_occ)

        t_off = z_temps.copy()
        j_off_perm = 0.0
        max_dev_pred = 0.0
        for s in range(1, k_rem + 1):
            t_off = t_off + step_d
            pad_s = unc_pad * math.sqrt(float(s))
            dev_s = np.maximum(0.0, np.maximum((t_off + pad_s) - self.comfort_hi, self.comfort_lo - (t_off - pad_s)))
            max_dev_pred = max(max_dev_pred, float(np.max(dev_s)))
            if max_dev_pred > self.eod_max_dev_k:
                return False
            c_lo = self._comfort_loss_vec(t_off - pad_s, self.comfort_lo, self.comfort_hi)
            c_hi = self._comfort_loss_vec(t_off + pad_s, self.comfort_lo, self.comfort_hi)
            j_off_perm += surv(s) * max(c_lo, c_hi)

        _, fan_w, chill_w, gas_w, _, _, _, t_after_on = self._eval_ahu_candidate(
            recirc, t_sup_sp, z_temps, z_temps + step_d, z_temps + step_d, z_gcaps, z_action_type,
            t_next_des_arr, q_cool_zones, tgt_lo, tgt_hi, vav_qmax, ahu_max_flow,
            oat, t_water_cur, w_elec, w_gas, True,
        )
        e_on_0 = w_elec * (fan_w + chill_w) + w_gas * gas_w
        c_on_0 = surv(1) * self._comfort_loss_vec(t_after_on, self.comfort_lo, self.comfort_hi)

        j_cont = 0.0
        if k_rem > 1:
            t_c = t_after_on.copy()
            j_cont_off = 0.0
            for s in range(2, k_rem + 1):
                t_c = t_c + step_d
                pad_s = unc_pad * math.sqrt(float(s - 1))
                c_lo = self._comfort_loss_vec(t_c - pad_s, self.comfort_lo, self.comfort_hi)
                c_hi = self._comfort_loss_vec(t_c + pad_s, self.comfort_lo, self.comfort_hi)
                j_cont_off += surv(s) * max(c_lo, c_hi)
            j_cont_on = (k_rem - 1) * e_on_0
            j_cont = min(j_cont_off, j_cont_on)

        j_on_total = e_on_0 + c_on_0 + j_cont
        return (self.eod_off_bias * j_off_perm) < j_on_total

    def _try_vent_floor_batching(
        self,
        z_temps: np.ndarray,
        z_free_heat: np.ndarray,
        z_free_cool: np.ndarray,
        z_eff_drifts: np.ndarray,
        z_bias_term: np.ndarray,
        z_gcaps: np.ndarray,
        z_action_type: np.ndarray,
        t_next_des_arr: np.ndarray,
        q_cool_zones: np.ndarray,
        tgt_lo: np.ndarray,
        tgt_hi: np.ndarray,
        vav_qmax: np.ndarray,
        ahu_max_flow: float,
        recirc: float,
        t_sup_sp: float,
        oat: float,
        t_water_cur: float,
        w_elec: float,
        w_gas: float,
        need_heat: bool,
        need_cool: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Guarded ventilation-floor (s, S) batching on 200 Pa AHUs with idle MIN_DAMPER zones."""
        if need_heat and need_cool:
            return z_action_type, t_next_des_arr, q_cool_zones

        _, fan_1, chill_1, gas_1, p_1, dampers_1, _, _ = self._eval_ahu_candidate(
            recirc, t_sup_sp, z_temps, z_free_heat, z_free_cool, z_gcaps, z_action_type,
            t_next_des_arr, q_cool_zones, tgt_lo, tgt_hi, vav_qmax, ahu_max_flow,
            oat, t_water_cur, w_elec, w_gas, True,
        )
        if p_1 > self.batch_p_static_max_pa:
            return z_action_type, t_next_des_arr, q_cool_zones

        frac_min_damper = float(np.mean(dampers_1 <= MIN_DAMPER + 0.02))
        if frac_min_damper < 0.25:
            return z_action_type, t_next_des_arr, q_cool_zones

        e_1 = w_elec * (fan_1 + chill_1) + w_gas * gas_1
        if e_1 <= 1e-9:
            return z_action_type, t_next_des_arr, q_cool_zones

        step_d = z_eff_drifts + z_bias_term
        n_z = len(z_temps)
        mid = 0.5 * (tgt_lo + tgt_hi)
        best_j_bar = e_1
        best_tuple = (z_action_type, t_next_des_arr, q_cool_zones)

        for K in range(2, self.batch_max_horizon + 1):
            sleep_steps = K - 1
            act_k = z_action_type.copy()
            t_nd_k = t_next_des_arr.copy()
            q_c_k = q_cool_zones.copy()
            charge_deltas = []

            if need_heat:
                for j in range(n_z):
                    d_j = step_d[j]
                    if d_j < -0.005:
                        need_t = tgt_lo[j] + min(self.batch_max_charge_k, sleep_steps * (-d_j) + 0.03)
                        need_t = min(need_t, mid[j] - 0.15, self.comfort_hi - 0.40)
                        if z_free_heat[j] < need_t:
                            act_k[j] = 1
                            t_nd_k[j] = max(t_nd_k[j], need_t)
                            charge_deltas.append(max(0.0, t_nd_k[j] - tgt_lo[j]))
            else:
                for j in range(n_z):
                    d_j = step_d[j]
                    if d_j > 0.005:
                        need_t = tgt_hi[j] - min(self.batch_max_charge_k, sleep_steps * d_j + 0.03)
                        need_t = max(need_t, mid[j] + 0.15, self.comfort_lo + 0.40)
                        if z_free_cool[j] > need_t:
                            act_k[j] = -1
                            t_nd_k[j] = min(t_nd_k[j], need_t)
                            q_c_k[j] = z_gcaps[j] * max(0.0, z_free_cool[j] - t_nd_k[j])
                            charge_deltas.append(max(0.0, tgt_hi[j] - t_nd_k[j]))

            if not charge_deltas:
                continue

            _, fan_k, chill_k, gas_k, p_k, _, _, t_next_k = self._eval_ahu_candidate(
                recirc, t_sup_sp, z_temps, z_free_heat, z_free_cool, z_gcaps, act_k,
                t_nd_k, q_c_k, tgt_lo, tgt_hi, vav_qmax, ahu_max_flow,
                oat, t_water_cur, w_elec, w_gas, True,
            )
            if p_k > self.batch_max_p_ratio * p_1 and p_k > 280.0:
                continue

            k_eff = sleep_steps
            for j in range(n_z):
                d_j = step_d[j]
                if d_j < -0.005:
                    headroom = t_next_k[j] - tgt_lo[j]
                    if headroom <= 0.0:
                        k_eff = 0
                        break
                    k_eff = min(k_eff, int(math.floor(headroom / (-d_j))))
                elif d_j > 0.005:
                    headroom = tgt_hi[j] - t_next_k[j]
                    if headroom <= 0.0:
                        k_eff = 0
                        break
                    k_eff = min(k_eff, int(math.floor(headroom / d_j)))
            if k_eff < 1:
                continue

            e_k = w_elec * (fan_k + chill_k) + w_gas * gas_k
            mean_shift = 0.5 * float(np.mean(charge_deltas))
            dt_env = max(6.0, abs(float(np.mean(z_temps)) - oat))
            facade_extra = 0.70 * e_1 * (mean_shift / dt_env)
            j_bar = (e_k / float(1 + k_eff)) + facade_extra

            if self.batch_min_savings_bias * j_bar < best_j_bar:
                best_j_bar = j_bar
                best_tuple = (act_k, t_nd_k, q_c_k)

        return best_tuple

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        self._step += 1
        hour_f, day_i = self._decode_time(obs)
        hour_next = hour_f + STEP_HR
        day_next = day_i
        if hour_next >= 24.0 - 1e-6:
            hour_next -= 24.0
            day_next = (day_i + 1) % 7
        is_weekday_cur = day_i < 5
        is_weekday_next = day_next < 5
        cm_now = self._is_comfort_schedule_at(hour_f, day_i)
        occ = self._decode_occupancy(obs, hour_f, is_weekday_cur)

        if day_next != self._cur_day:
            self._cur_day = day_next
            self._max_occ_today = 0.0
        if hour_next < self.morning_start_hour - 1e-4:
            self._max_occ_today = 0.0
        if occ > self._max_occ_today:
            self._max_occ_today = occ
        if occ > self._max_occ_ever:
            self._max_occ_ever = occ

        oat = 290.0
        for ahu in self.ahus:
            if ahu["oat_idx"] is not None:
                v = float(obs[ahu["oat_idx"]])
                oat = v if v > 150.0 else (v * 10.0 + 295.0)
                break

        if self._step == 1:
            self._max_oat_24h = oat
            self._min_oat_24h = oat
        else:
            self._max_oat_24h = max(oat, self._max_oat_24h - 0.015)
            self._min_oat_24h = min(oat, self._min_oat_24h + 0.015)

        t_water_cur = self.boiler_max_active_k
        if self.hws_temp_idx is not None:
            wv = float(obs[self.hws_temp_idx])
            t_water_cur = wv if wv > 200.0 else (wv * 20.0 + 330.0)

        # Runtime tankless ASHP detection: ONLY test UPWARD jumps > +6.0 K
        # (a real boiler physically maxes at +2.5 K/5-min step upward, whereas downward
        # coil draw CAN drop > 4 K/step and clamp at 310 K!).
        if (
            self.use_opt_boiler_dp_eod
            and self.opt_boiler_detect_ashp
            and not self._proven_boiler
            and self._prev_tw_sp is not None
            and self._prev_tw_obs is not None
        ):
            if (self._prev_tw_sp - self._prev_tw_obs) > 6.0:
                if abs(t_water_cur - self._prev_tw_sp) < 0.25 and (t_water_cur - self._prev_tw_obs) > 5.5:
                    self._ashp_votes += 1
                    if self._ashp_votes >= 2:
                        self._is_ashp = True
                else:
                    self._proven_boiler = True
                    self._is_ashp = False
                    self._ashp_votes = 0
        self._prev_tw_obs = t_water_cur

        obs_temps: dict[int, float] = {
            t_idx: float(obs[t_idx]) * self.zt_std + self.zt_mean
            for t_idx in self.all_zone_t_idxs
        }
        temps_now = self._update_online_model_and_predict(obs_temps, hour_f, cm_now)
        self._hvac_lag2 = dict(self._hvac_lag1)

        w_elec, w_gas = self._reward_weights_per_watt(hour_next, is_weekday_next, oat)

        comfort_next = (
            is_weekday_next
            and (self.morning_start_hour - 1e-4) <= hour_next < (self.evening_start_hour - 1e-4)
        )
        if hour_next >= self.evening_start_hour - 1e-4:
            comfort_next = False

        if self.use_adaptive_holiday:
            n_occ_est = max(float(self.n_zones_total), self._max_occ_ever)
            hol_steps = int(np.clip(math.ceil(8.0 * 36.0 / max(n_occ_est, 18.0)), 4, 9))
            hol_offset = hol_steps * STEP_HR
        else:
            hol_offset = self.holiday_detect_offset_hr if self.n_zones_total < 50 else max(0.25, self.holiday_detect_offset_hr - 0.08)

        is_holiday = (
            is_weekday_next
            and hour_next >= self.morning_start_hour + hol_offset
            and hour_next < self.evening_start_hour
            and self._max_occ_today <= 0.0
        )
        depart_start_hr = max(self.morning_start_hour + 1.0, self.evening_start_hour - 6.0)
        is_empty_evening = (
            self.early_evening_shutdown
            and hour_next >= depart_start_hr + 0.05
            and occ <= 0.0
        )

        hrs_to_open: float | None = None
        if is_weekday_next and hour_next < self.morning_start_hour - 1e-4:
            hrs_to_open = self.morning_start_hour - hour_next
        elif day_next in (0, 1, 2, 3, 6) and hour_next >= self.evening_start_hour - 1e-4:
            hrs_to_open = (24.0 - hour_next) + self.morning_start_hour

        in_occupied_window = (
            (comfort_next or (occ > 0.0 and hour_next < self.evening_start_hour - 1e-4))
            and not is_holiday
            and not is_empty_evening
        )

        # Unlock extended preheat horizon ONLY during genuine deep cold-soak freeze
        eff_max_precond_hr = self.max_precond_hr
        if self.use_slab_precond:
            min_t_all = min(temps_now.values()) if temps_now else 294.0
            if min_t_all < self.comfort_lo - self.slab_deep_freeze_thresh_k:
                eff_max_precond_hr = self.slab_max_precond_hr

        in_precond_window = (
            not in_occupied_window
            and hrs_to_open is not None
            and hrs_to_open <= eff_max_precond_hr
        )

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        for r_idx in self.recirc_indices:
            continuous[r_idx] = 1.0

        if not in_occupied_window and not in_precond_window:
            self._ahu_mode = [0] * self.n_ahu
            for t_idx in self.all_zone_t_idxs:
                self._hvac_lag1[t_idx] = (False, 0.0, 295.0, 0.0)
            self._prev_tw_sp = self.swt_min
            return {"continuous_action": continuous, "discrete_action": discrete}

        hrs_to_close = max(0.0, self.evening_start_hour - hour_next) if in_occupied_window else 99.0
        k_rem_eod = int(round(hrs_to_close / STEP_HR)) if in_occupied_window else 999
        in_eod_window = self.use_pontryagin_eod and in_occupied_window and (hrs_to_close <= self.eod_window_hr + 1e-4)
        eod_hyst_scale = float(np.clip(hrs_to_close / max(self.eod_coast_hr, 0.1), 0.0, 1.0))

        # Morning internal-gain feedforward: replaced by exact step model when use_gain_step_model=True
        cool_gain_ff = 0.0
        if not self.use_gain_step_model:
            if in_occupied_window and (self.morning_start_hour + 0.02) <= hour_next <= (self.morning_start_hour + 0.20):
                cool_gain_ff = self.morning_gain_ff_k

        morn_pad_heat = 0.0
        morn_pad_cool = 0.0
        if self.use_newsvendor_margin and in_occupied_window:
            hrs_since_open = max(0.0, hour_next - self.morning_start_hour)
            if hrs_since_open < self.nv_morning_dur_hr:
                base_mp = self.nv_morning_pad_k * (1.0 - hrs_since_open / max(self.nv_morning_dur_hr, 0.05))
                morn_pad_heat = base_mp
                morn_pad_cool = (self.gain_cool_morn_pad_scale * base_mp) if self.use_gain_step_model else base_mp

        # Asymmetric heating gain ramp during first ~21 min after 06:00 so heating doesn't back off early
        gain_heat_mult = 1.0
        if self.use_gain_step_model and cm_now:
            hrs_since_morn = hour_f - self.morning_start_hour
            if 0.0 <= hrs_since_morn < self.gain_heat_ramp_hr:
                gain_heat_mult = self.gain_heat_start_frac + (1.0 - self.gain_heat_start_frac) * (
                    hrs_since_morn / max(self.gain_heat_ramp_hr, 0.05)
                )

        morning_cool_shift = 0.0
        if in_occupied_window and hour_next < 12.0 and (self._max_occ_today > 0.0 or hour_next > self.morning_start_hour + 0.2):
            diurnal_swing = max(0.0, self._max_oat_24h - self._min_oat_24h)
            if self.diurnal_precool_k > 0.0 and self._max_oat_24h > self.diurnal_oat_peak_thresh_k:
                hot_scale = float(np.clip((self._max_oat_24h - self.diurnal_oat_peak_thresh_k) / 6.0, 0.0, 1.0))
                swing_scale = float(np.clip((diurnal_swing - 4.0) / max(self.diurnal_swing_full_k, 1.0), 0.0, 1.0))
                cool_advantage = float(np.clip((self._max_oat_24h - oat) / 8.0, 0.25, 1.0))
                morning_cool_shift = max(morning_cool_shift, self.diurnal_precool_k * hot_scale * swing_scale * cool_advantage)
            if self.tou_precool_k > 0.0 and self._max_oat_24h > 304.5 and hour_next >= self.tou_precool_start_hr:
                ramp = float(np.clip((hour_next - self.tou_precool_start_hr) / max(12.0 - self.tou_precool_start_hr, 0.5), 0.0, 1.0))
                morning_cool_shift = max(morning_cool_shift, self.tou_precool_k * ramp)

        reheat_entries: list[tuple[int, float, int, float, float, float, float]] = []
        any_heating_needed = False
        need_boiler_precharge = False
        boiler_precharge_target_k = self.boiler_min_active_k
        max_required_q_coil_w = 0.0
        sum_required_q_coil_w = 0.0
        max_q_coil_t_sup = 285.0

        for ahu in self.ahus:
            k = ahu["k"]
            zones = ahu["zones"]
            if not zones:
                continue

            n_z = len(zones)
            z_temps = np.array([temps_now[z["t_idx"]] for z in zones], dtype=np.float64)
            z_drifts_base = np.array([self._drift[z["t_idx"]] for z in zones], dtype=np.float64)
            z_gains = np.array(
                [self._gain_step[z["t_idx"]] if (self.use_gain_step_model and cm_now) else 0.0 for z in zones],
                dtype=np.float64,
            )
            z_drifts_cool = z_drifts_base + z_gains
            z_drifts_heat = z_drifts_base + gain_heat_mult * z_gains
            z_drifts = z_drifts_cool  # canonical full-physics drift for MPC & load metrics

            z_biases = np.array([self._pred_bias[z["t_idx"]] for z in zones], dtype=np.float64)
            z_gcaps = np.array([self._g_cap[z["t_idx"]] for z in zones], dtype=np.float64)
            z_errs = np.array([self._pred_err_ema[z["t_idx"]] for z in zones], dtype=np.float64)
            z_unc = np.clip(self.mpc_unc_k_sigma * z_errs, self.mpc_unc_min_k, 0.22)

            vav_qmax = np.array(
                [float(obs[z["flow_idx"]]) if z["flow_idx"] is not None else 2.0 for z in zones],
                dtype=np.float64,
            )
            vav_qmax = np.where(vav_qmax > 0.1, vav_qmax, 2.0)
            ahu_max_flow = max(20.0, float(np.sum(vav_qmax)))

            bw = self.bias_to_free_weight if in_occupied_window else 0.35
            z_bias_term = bw * z_biases
            z_free_heat = z_temps + z_drifts_heat + z_bias_term
            z_free_cool = z_temps + z_drifts_cool + z_bias_term + cool_gain_ff

            max_neg_drift = max(0.0, float(-np.min(z_drifts_heat)))
            max_pos_drift = max(0.0, float(np.max(z_drifts_cool)))
            heat_load_frac = float(np.clip((max_neg_drift - 0.15) / 1.2, 0.0, 1.0))
            cool_load_frac = float(np.clip((max_pos_drift - 0.15) / 1.0, 0.0, 1.0))
            eff_hyst_heat = self.hyst_heat * eod_hyst_scale * (
                1.0 - (1.0 - self.hyst_heavy_scale_heat) * heat_load_frac
            )
            eff_hyst_cool = self.hyst_cool * eod_hyst_scale * (
                1.0 - (1.0 - self.hyst_heavy_scale_cool) * cool_load_frac
            )

            z_lo = np.full(n_z, self.comfort_lo, dtype=np.float64)
            z_hi = np.full(n_z, self.comfort_hi, dtype=np.float64)

            if self.use_newsvendor_margin:
                z_mlo = np.clip(self.nv_base_lo + self.nv_k_sigma * z_errs + morn_pad_heat, self.nv_min_k, self.nv_max_k)
                if self.use_cool_tight_margin:
                    z_mhi = np.clip(
                        self.cool_nv_base_hi + self.cool_nv_k_sigma * z_errs + morn_pad_cool,
                        self.cool_nv_min_k,
                        self.cool_nv_max_k,
                    )
                else:
                    z_mhi = np.clip(self.nv_base_hi + self.nv_k_sigma * z_errs + morn_pad_cool, self.nv_min_k, self.nv_max_k)
            else:
                z_mlo = np.full(n_z, self.margin_lo, dtype=np.float64)
                z_mhi = np.full(n_z, self.margin_hi, dtype=np.float64)

            # Smooth EOD safety-margin relaxation in the final steps before 19:00
            if in_eod_window and k_rem_eod <= self.eod_margin_relax_steps:
                eod_m_scale = max(0.0, float(k_rem_eod - 1) / float(self.eod_margin_relax_steps))
                z_mlo = z_mlo * eod_m_scale
                z_mhi = z_mhi * eod_m_scale

            eff_cool_extra = self.cool_precond_extra_k if self.use_cool_tight_margin else self.precond_cool_extra_k

            if in_occupied_window:
                tgt_lo = z_lo + z_mlo
                tgt_hi = np.maximum(tgt_lo + 0.35, z_hi - z_mhi - morning_cool_shift)
                if hour_next <= self.morning_start_hour + 0.02:
                    tgt_hi = np.minimum(tgt_hi, self.comfort_hi - z_mhi - eff_cool_extra)
                if (
                    self.use_economizer
                    and self.econ_flush_k > 0.0
                    and self._max_oat_24h > 304.5
                    and oat < self.comfort_hi - 3.0
                    and hour_next < 10.5
                ):
                    tgt_hi = np.maximum(tgt_lo + 0.35, np.minimum(tgt_hi, z_hi - z_mhi - self.econ_flush_k))
            else:
                assert hrs_to_open is not None
                t_ret_est = float(np.mean(z_temps))
                t_mix_70 = MAX_RECIRC * t_ret_est + (1.0 - MAX_RECIRC) * oat

                if self.use_slab_precond and self._is_ashp:
                    tw_avail = self.boiler_max_active_k
                else:
                    tw_avail = max(t_water_cur, self.boiler_max_active_k - 5.0)

                if t_mix_70 < VAV_MAX_DISCHARGE_K - 1.0:
                    c_knee_est = MAX_WATER_CAP_PER_VAV * max(1.0, tw_avail - t_mix_70) / (VAV_MAX_DISCHARGE_K - t_mix_70)
                    q_knee_est = min(2.0, self.coil_knee_frac * c_knee_est / AIR_RHO_CP)
                else:
                    q_knee_est = 2.0

                q_heat_max_w = q_knee_est * AIR_RHO_CP * max(4.0, VAV_MAX_DISCHARGE_K - 291.0)
                warm_wall_drag = max(0.0, (self.comfort_lo - oat) / 40.0) * 0.9
                raw_heat_rate_k_hr = 12.0 * np.maximum(
                    0.20, (q_heat_max_w / z_gcaps) + np.minimum(0.0, z_drifts_heat) - warm_wall_drag
                )

                final_heat_tgt = self.comfort_lo + self.margin_lo + self.precond_heat_extra_k
                final_cool_tgt = self.comfort_hi - self.margin_hi - eff_cool_extra

                if self.use_slab_precond:
                    heat_deficit = np.maximum(0.0, final_heat_tgt - z_temps)
                    # Deep cold-soak slab drag activates ONLY above slab_deficit_thresh_k (protects mild nights & holidays!)
                    excess_def = np.maximum(0.0, heat_deficit - self.slab_deficit_thresh_k)
                    slab_factor = 1.0 / (
                        1.0 + self.slab_drag_coeff * ((excess_def / 14.0) ** self.slab_drag_power)
                    )
                    zone_heat_rate = np.clip(
                        self.slab_preheat_eff * raw_heat_rate_k_hr * slab_factor,
                        self.slab_min_rate_k_hr,
                        self.preheat_max_rate_k_hr,
                    )
                    ph_pad = self.slab_preheat_lead_pad_hr
                    b_arr_h = self.slab_preheat_arrival_blend
                else:
                    zone_heat_rate = np.clip(
                        self.preheat_eff * raw_heat_rate_k_hr,
                        self.preheat_min_rate_k_hr,
                        self.preheat_max_rate_k_hr,
                    )
                    ph_pad = self.preheat_lead_pad_hr
                    b_arr_h = self.preheat_arrival_blend

                # Cooling preconditioning kept strictly v8-clean (zero late arrival spikes!)
                q_cool_max_w = vav_qmax * AIR_RHO_CP * max(4.0, 297.0 - self.sat_min)
                hot_wall_drag = max(0.0, (oat - self.comfort_hi) / 25.0) * 0.6
                raw_cool_rate_k_hr = 12.0 * np.maximum(
                    0.25, (q_cool_max_w / z_gcaps) - np.maximum(0.0, z_drifts_cool) - hot_wall_drag
                )
                zone_cool_rate = np.clip(
                    self.precool_eff * raw_cool_rate_k_hr,
                    self.precool_min_rate_k_hr,
                    self.precool_max_rate_k_hr,
                )

                heat_slack = np.maximum(0.0, hrs_to_open - ph_pad) * zone_heat_rate
                cool_slack = np.maximum(0.0, hrs_to_open - self.precool_lead_pad_hr) * zone_cool_rate

                heat_curve = final_heat_tgt - heat_slack
                cool_curve = final_cool_tgt + cool_slack

                heat_triggered = (final_heat_tgt - np.minimum(z_temps, z_free_heat)) > heat_slack
                cool_triggered = (np.maximum(z_temps, z_free_cool) - final_cool_tgt) > cool_slack

                tgt_lo = np.where(
                    heat_triggered,
                    b_arr_h * heat_curve + (1.0 - b_arr_h) * final_heat_tgt,
                    heat_curve,
                )
                tgt_hi = np.where(
                    cool_triggered,
                    (self.preheat_arrival_blend * cool_curve + (1.0 - self.preheat_arrival_blend) * final_cool_tgt)
                    if self.use_smart_precond else final_cool_tgt,
                    cool_curve,
                )

                if (
                    self.use_economizer
                    and self.predawn_econ_flush_k > 0.0
                    and hrs_to_open <= 1.5
                    and self._max_oat_24h > self.diurnal_oat_peak_thresh_k
                    and oat < self.comfort_hi - 3.5
                ):
                    flush_tgt = max(self.comfort_lo + 0.45, self.comfort_hi - self.margin_hi - self.predawn_econ_flush_k)
                    tgt_hi = np.minimum(tgt_hi, flush_tgt)

                if self.use_slab_precond and not self._is_ashp:
                    min_z = float(np.min(z_temps))
                    # Precharge early ONLY for deep multi-day freezes; on normal mornings use v8 horizon with mild-day guard
                    if min_z < self.comfort_lo - self.slab_deep_freeze_thresh_k:
                        max_need_hr = float(np.max(np.maximum(0.0, final_heat_tgt - z_temps) / np.maximum(zone_heat_rate, 0.5))) + ph_pad
                        if hrs_to_open <= max(self.boiler_precharge_hr, max_need_hr + self.slab_boiler_precharge_lead_hr):
                            need_boiler_precharge = True
                            boiler_precharge_target_k = self.boiler_max_active_k
                    elif hrs_to_open <= self.boiler_precharge_hr and min_z < self.comfort_lo - 1.5:
                        need_boiler_precharge = True
                        oat_coldness = float(np.clip((285.0 - oat) / 40.0, 0.0, 1.0))
                        boiler_precharge_target_k = max(
                            boiler_precharge_target_k,
                            self.boiler_min_active_k + oat_coldness * (self.boiler_max_active_k - self.boiler_min_active_k),
                        )
                else:
                    if hrs_to_open <= self.boiler_precharge_hr and float(np.min(z_temps)) < self.comfort_lo - 0.5:
                        need_boiler_precharge = True
                        oat_coldness = float(np.clip((285.0 - oat) / 40.0, 0.0, 1.0))
                        boiler_precharge_target_k = self.boiler_min_active_k + oat_coldness * (self.boiler_max_active_k - self.boiler_min_active_k)

            heat_def = np.maximum(tgt_lo - z_temps, tgt_lo - z_free_heat)
            cool_def = np.maximum(z_temps - tgt_hi, z_free_cool - tgt_hi)
            max_heat_def = float(np.max(heat_def))
            max_cool_def = float(np.max(cool_def))

            min_z_pred = float(np.min(np.minimum(z_temps, z_free_heat)))
            if oat > self.hot_no_reheat_oat_k and min_z_pred >= self.comfort_lo:
                max_heat_def = 0.0

            prev_mode = self._ahu_mode[k]
            h_heat = eff_hyst_heat if (in_occupied_window and prev_mode in (1, 2)) else 0.0
            h_cool = eff_hyst_cool if (in_occupied_window and prev_mode in (-1, 2)) else 0.0

            need_heat = (max_heat_def + h_heat) > 0.0 and (
                oat <= self.hot_no_reheat_oat_k or min_z_pred < self.comfort_lo
            )
            need_cool = (max_cool_def + h_cool) > 0.0
            if need_heat and need_cool:
                if max_heat_def <= 0.0:
                    need_heat = False
                if max_cool_def <= 0.0:
                    need_cool = False

            if not need_heat and not need_cool:
                self._ahu_mode[k] = 0
                discrete[ahu["run_idx"]] = 0
                continuous[ahu["temp_idx"]] = 1.0
                if ahu["pressure_idx"] is not None:
                    continuous[ahu["pressure_idx"]] = -1.0
                if ahu["recirc_idx"] is not None:
                    continuous[ahu["recirc_idx"]] = 1.0
                for z in zones:
                    if z["damper_idx"] is not None:
                        continuous[z["damper_idx"]] = -1.0
                    if z["reheat_idx"] is not None:
                        continuous[z["reheat_idx"]] = -1.0
                    self._hvac_lag1[z["t_idx"]] = (False, 0.0, 295.0, 0.0)
                continue

            mid = 0.5 * (tgt_lo + tgt_hi)
            charge_lo = np.minimum(tgt_lo + (eff_hyst_heat if (in_occupied_window and need_heat) else 0.0), mid)
            charge_hi = np.maximum(tgt_hi - (eff_hyst_cool if (in_occupied_window and need_cool) else 0.0), mid)

            z_action_type = np.zeros(n_z, dtype=np.int32)
            z_target = z_free_heat.copy()
            for j in range(n_z):
                if need_heat and (z_free_heat[j] < charge_lo[j] or z_temps[j] < tgt_lo[j]):
                    if z_temps[j] < mid[j] + 0.25 and (
                        oat <= self.hot_no_reheat_oat_k or min(z_temps[j], z_free_heat[j]) < self.comfort_lo
                    ):
                        z_action_type[j] = 1
                        z_target[j] = charge_lo[j]
                elif need_cool and (z_free_cool[j] > charge_hi[j] or z_temps[j] > tgt_hi[j]):
                    if z_temps[j] > mid[j] - 0.25:
                        z_action_type[j] = -1
                        z_target[j] = charge_hi[j]

            q_cool_zones = np.zeros(n_z, dtype=np.float64)
            t_next_des_arr = z_free_heat.copy()
            for j in range(n_z):
                if z_action_type[j] == -1:
                    t_nd = z_free_cool[j] - self.step_damping * max(0.0, z_free_cool[j] - z_target[j])
                    if z_temps[j] > z_hi[j] or z_free_cool[j] > z_hi[j]:
                        t_nd = min(t_nd, z_hi[j] - z_mhi[j])
                    t_nd = max(t_nd, self.comfort_lo + 0.30)
                    t_next_des_arr[j] = t_nd
                    q_cool_zones[j] = z_gcaps[j] * max(0.0, z_free_cool[j] - t_nd)
                elif z_action_type[j] == 1:
                    t_nd = z_free_heat[j] + self.step_damping * max(0.0, z_target[j] - z_free_heat[j])
                    if in_occupied_window and (z_temps[j] < z_lo[j] or z_free_heat[j] < z_lo[j]):
                        t_nd = max(t_nd, z_lo[j] + z_mlo[j])
                    t_nd = min(t_nd, self.comfort_hi - 0.5)
                    t_next_des_arr[j] = t_nd

            if not need_cool:
                recirc = MAX_RECIRC
                t_sup_sp = self.sat_max
            elif self.use_exact_mixed_sat:
                recirc, t_sup_sp, _, _, _, _ = self._choose_sat_and_recirc_exact(
                    z_temps, z_free_heat, z_free_cool, z_gcaps, z_action_type,
                    t_next_des_arr, q_cool_zones, tgt_lo, tgt_hi, vav_qmax, ahu_max_flow,
                    oat, t_water_cur, w_elec, w_gas, need_heat, in_occupied_window,
                )
            else:
                recirc, t_sup_sp = self._choose_cooling_sat_and_recirc_v7(
                    z_temps, oat, q_cool_zones, vav_qmax, ahu_max_flow, need_heat
                )

            # Module 3: Refined Pontryagin Bellman End-Of-Day Shutdown Test
            if in_eod_window and self._step > 6:
                if self._eod_should_shut_ahu(
                    k_rem_eod, occ, z_temps, z_drifts, z_bias_term, z_unc, z_gcaps,
                    z_action_type, t_next_des_arr, q_cool_zones, tgt_lo, tgt_hi,
                    vav_qmax, ahu_max_flow, recirc, t_sup_sp, oat, t_water_cur, w_elec, w_gas,
                ):
                    self._ahu_mode[k] = 0
                    discrete[ahu["run_idx"]] = 0
                    continuous[ahu["temp_idx"]] = 1.0
                    if ahu["pressure_idx"] is not None:
                        continuous[ahu["pressure_idx"]] = -1.0
                    if ahu["recirc_idx"] is not None:
                        continuous[ahu["recirc_idx"]] = 1.0
                    for z in zones:
                        if z["damper_idx"] is not None:
                            continuous[z["damper_idx"]] = -1.0
                        if z["reheat_idx"] is not None:
                            continuous[z["reheat_idx"]] = -1.0
                        self._hvac_lag1[z["t_idx"]] = (False, 0.0, 295.0, 0.0)
                    continue

            # v8 3-Step Horizon AHU "ON Now" vs "WAIT 5 min (OFF Now)" MPC
            if self.use_on_vs_wait_mpc and in_occupied_window and self._step > 6:
                if self.mpc_max_wait_dev_k > 0.0:
                    all_safe_if_wait = (
                        bool(np.all((z_free_heat - z_unc) >= self.comfort_lo - self.mpc_max_wait_dev_k))
                        and bool(np.all((z_free_cool + z_unc) <= self.comfort_hi + self.mpc_max_wait_dev_k))
                        and float(np.min(z_temps)) >= self.comfort_lo - self.mpc_max_wait_dev_k
                        and float(np.max(z_temps)) <= self.comfort_hi + self.mpc_max_wait_dev_k
                    )
                else:
                    all_safe_if_wait = (
                        bool(np.all((z_free_heat - z_unc) >= self.comfort_lo))
                        and bool(np.all((z_free_cool + z_unc) <= self.comfort_hi))
                        and float(np.min(z_temps)) >= self.comfort_lo + 0.02
                        and float(np.max(z_temps)) <= self.comfort_hi - 0.02
                    )
                if all_safe_if_wait:
                    j_on = self._simulate_ahu_horizon_cost(
                        False, z_temps, z_drifts_heat, z_drifts_cool, z_bias_term, z_unc, z_gcaps, vav_qmax,
                        ahu_max_flow, tgt_lo, tgt_hi, recirc, t_sup_sp, oat, t_water_cur,
                        w_elec, w_gas, cool_gain_ff,
                    )
                    j_wait = self._simulate_ahu_horizon_cost(
                        True, z_temps, z_drifts_heat, z_drifts_cool, z_bias_term, z_unc, z_gcaps, vav_qmax,
                        ahu_max_flow, tgt_lo, tgt_hi, recirc, t_sup_sp, oat, t_water_cur,
                        w_elec, w_gas, cool_gain_ff,
                    )
                    if self.mpc_wait_bias * j_wait < j_on:
                        self._ahu_mode[k] = 0
                        discrete[ahu["run_idx"]] = 0
                        continuous[ahu["temp_idx"]] = 1.0
                        if ahu["pressure_idx"] is not None:
                            continuous[ahu["pressure_idx"]] = -1.0
                        if ahu["recirc_idx"] is not None:
                            continuous[ahu["recirc_idx"]] = 1.0
                        for z in zones:
                            if z["damper_idx"] is not None:
                                continuous[z["damper_idx"]] = -1.0
                            if z["reheat_idx"] is not None:
                                continuous[z["reheat_idx"]] = -1.0
                            self._hvac_lag1[z["t_idx"]] = (False, 0.0, 295.0, 0.0)
                        continue

            # Module 6: Guarded Ventilation-Floor (s, S) Batching (strictly before evening departure!)
            if (
                self.use_vent_floor_batch
                and in_occupied_window
                and not in_eod_window
                and self._step > 6
                and hour_next < depart_start_hr + 1.0
                and occ > 0.0
            ):
                z_action_type, t_next_des_arr, q_cool_zones = self._try_vent_floor_batching(
                    z_temps, z_free_heat, z_free_cool, z_drifts, z_bias_term, z_gcaps,
                    z_action_type, t_next_des_arr, q_cool_zones, tgt_lo, tgt_hi,
                    vav_qmax, ahu_max_flow, recirc, t_sup_sp, oat, t_water_cur,
                    w_elec, w_gas, need_heat, need_cool,
                )

            discrete[ahu["run_idx"]] = 1
            if need_heat and need_cool:
                self._ahu_mode[k] = 2
            elif need_heat:
                self._ahu_mode[k] = 1
            else:
                self._ahu_mode[k] = -1

            t_ret = float(np.mean(z_temps))
            t_mix = recirc * t_ret + (1.0 - recirc) * oat
            t_sup_actual = min(t_mix, t_sup_sp)

            t_w_phys = max(t_water_cur, t_sup_actual + 1.0)
            if t_sup_actual < VAV_MAX_DISCHARGE_K - 1.0 and t_w_phys > t_sup_actual + 1.0:
                c_air_knee = MAX_WATER_CAP_PER_VAV * (t_w_phys - t_sup_actual) / (VAV_MAX_DISCHARGE_K - t_sup_actual)
                q_air_knee = self.coil_knee_frac * (c_air_knee / AIR_RHO_CP)
            else:
                q_air_knee = 2.0

            t_dis_cap = min(VAV_MAX_DISCHARGE_K, max(t_sup_actual, t_w_phys - 1.0))
            q_flow_req = np.zeros(n_z, dtype=np.float64)

            for j in range(n_z):
                if z_action_type[j] == -1:
                    denom = max(t_next_des_arr[j] - t_sup_actual, 0.8)
                    g_air_req = q_cool_zones[j] / denom
                    q_flow_req[j] = min(vav_qmax[j], g_air_req / AIR_RHO_CP)
                elif z_action_type[j] == 1:
                    q_net = z_gcaps[j] * max(0.0, t_next_des_arr[j] - z_free_heat[j])
                    dt_heat = max(t_dis_cap - t_next_des_arr[j], 2.0)
                    q_need = q_net / (AIR_RHO_CP * dt_heat)
                    q_flow_req[j] = min(vav_qmax[j], q_air_knee, q_need)

            max_frac = float(np.max(q_flow_req / vav_qmax)) if n_z > 0 else 0.0
            p_static = float(
                np.clip(
                    MAX_STATIC_PRESSURE_PA * (max_frac ** 2),
                    MIN_STATIC_PRESSURE_PA,
                    MAX_STATIC_PRESSURE_PA,
                )
            )

            sqrt_p = math.sqrt(p_static / MAX_STATIC_PRESSURE_PA)
            dampers = np.clip(q_flow_req / (vav_qmax * sqrt_p), 0.0, 1.0)
            actual_dampers = np.maximum(dampers, MIN_DAMPER)
            actual_flows = actual_dampers * vav_qmax * sqrt_p
            tot_flow = float(np.sum(actual_flows))
            if tot_flow > ahu_max_flow:
                actual_flows = actual_flows * (ahu_max_flow / tot_flow)
                tot_flow = ahu_max_flow

            t_ret = float(np.dot(actual_flows, z_temps) / max(tot_flow, 1e-6))
            t_mix = recirc * t_ret + (1.0 - recirc) * oat
            t_sup_actual = min(t_mix, t_sup_sp)
            t_w_phys = max(t_water_cur, t_sup_actual + 1.0)

            continuous[ahu["temp_idx"]] = self._to_norm(t_sup_sp, self.sat_min, self.sat_max)
            if ahu["pressure_idx"] is not None:
                continuous[ahu["pressure_idx"]] = self._to_norm(p_static, self.sp_min, self.sp_max)
            if ahu["recirc_idx"] is not None:
                continuous[ahu["recirc_idx"]] = (
                    1.0 if recirc >= MAX_RECIRC - 1e-4 else float(np.clip(2.0 * recirc - 1.0, -1.0, 1.0))
                )

            water_air_gap = max(t_w_phys - t_sup_actual, 5.0)
            for j, z in enumerate(zones):
                if z["damper_idx"] is not None:
                    continuous[z["damper_idx"]] = float(np.clip(2.0 * dampers[j] - 1.0, -1.0, 1.0))

                g_air_j = AIR_RHO_CP * actual_flows[j]
                rh_idx = z["reheat_idx"]

                q_coil = 0.0
                if z_action_type[j] == 1:
                    t_nd = t_next_des_arr[j]
                    q_coil = max(0.0, z_gcaps[j] * (t_nd - z_free_heat[j]) + g_air_j * (t_nd - t_sup_actual))
                elif z_action_type[j] == 0:
                    t_no_rh = (z_gcaps[j] * z_free_heat[j] + g_air_j * t_sup_actual) / (z_gcaps[j] + g_air_j)
                    if t_no_rh < tgt_lo[j] and (oat <= self.hot_no_reheat_oat_k or t_no_rh < self.comfort_lo):
                        q_coil = (z_gcaps[j] + g_air_j) * (tgt_lo[j] - t_no_rh)

                max_coil_w = g_air_j * max(0.0, VAV_MAX_DISCHARGE_K - t_sup_actual)
                q_coil = min(q_coil, max_coil_w)

                if rh_idx is not None and q_coil > 10.0:
                    any_heating_needed = True
                    c_w_req = q_coil / water_air_gap
                    reheat_entries.append((rh_idx, c_w_req, z["t_idx"], g_air_j, t_sup_actual, max_coil_w, water_air_gap))
                    sum_required_q_coil_w += q_coil
                    if q_coil > max_required_q_coil_w:
                        max_required_q_coil_w = q_coil
                        max_q_coil_t_sup = t_sup_actual
                else:
                    if rh_idx is not None:
                        continuous[rh_idx] = -1.0
                    self._hvac_lag1[z["t_idx"]] = (True, g_air_j, t_sup_actual, 0.0)

        self._coil_heat_ema_w = 0.85 * self._coil_heat_ema_w + 0.15 * sum_required_q_coil_w

        if any_heating_needed and reheat_entries:
            max_cw = max(e[1] for e in reheat_entries)
            dp_bar = float(
                np.clip(
                    (max_cw / WATER_CAP_PER_SQRT_BAR) ** 2,
                    self.min_dp_bar,
                    self.dp_max,
                )
            )
            cw_full = WATER_CAP_PER_SQRT_BAR * math.sqrt(dp_bar)
            for rh_idx, c_w_req, t_idx, g_air_j, t_sup_actual, max_coil_w, water_air_gap in reheat_entries:
                valve = float(np.clip(c_w_req / max(cw_full, 1e-6), 0.0, 1.0))
                continuous[rh_idx] = float(np.clip(2.0 * valve - 1.0, -1.0, 1.0))
                q_rh_actual = min(max_coil_w, valve * cw_full * water_air_gap)
                self._hvac_lag1[t_idx] = (True, g_air_j, t_sup_actual, q_rh_actual)

            discrete[self.water_discrete_idx] = 1
            if self.water_dp_act_idx is not None:
                continuous[self.water_dp_act_idx] = self._to_norm(dp_bar, self.dp_min, self.dp_max)

            cw_design = WATER_CAP_PER_SQRT_BAR * math.sqrt(max(1.0, self.boiler_target_dp_bar))
            tw_req = max_q_coil_t_sup + (max_required_q_coil_w / cw_design) + self.boiler_temp_margin_k

            if self.use_opt_boiler_dp_eod:
                if self._is_ashp:
                    tw_req = self.boiler_max_active_k
                elif in_occupied_window:
                    cw_hi = WATER_CAP_PER_SQRT_BAR * math.sqrt(19.5)
                    min_tw_load = max_q_coil_t_sup + (max_required_q_coil_w / cw_hi) + 1.0
                    cw_low_dp = WATER_CAP_PER_SQRT_BAR * math.sqrt(max(1.0, self.opt_boiler_target_dp_bar))
                    tw_low_dp = max_q_coil_t_sup + (max_required_q_coil_w / cw_low_dp) + self.boiler_temp_margin_k

                    eff_rem_hr = max(0.0, hrs_to_close - (0.45 if hour_next >= depart_start_hr else 0.0))
                    rem_sec = eff_rem_hr * 3600.0
                    est_load_w = max(sum_required_q_coil_w, self._coil_heat_ema_w)
                    sustained_load_w = min(sum_required_q_coil_w, self._coil_heat_ema_w)
                    est_rem_j = est_load_w * rem_sec
                    sustained_rem_j = sustained_load_w * rem_sec
                    usable_tank_j = BOILER_TANK_CAP_J_PER_K * max(0.0, t_water_cur - max(self.boiler_min_active_k, min_tw_load))
                    tw_tgt_cap = min(tw_low_dp, self.boiler_max_active_k)
                    dtw_charge = max(0.0, tw_tgt_cap - t_water_cur)
                    charge_j = BOILER_TANK_CAP_J_PER_K * dtw_charge
                    # Exact fixed-1.5m^3-tank discharge time & pump-vs-tank-loss payback using SUSTAINED load
                    # (immune to 06:00 warmup transients on mild/1-AHU buildings!)
                    tau_discharge_hr = charge_j / (max(sustained_load_w, 1.0) * 3600.0)
                    sum_cw = sum(e[1] for e in reheat_entries)
                    p_pump_cur_w = (sum_cw / WATER_RHO_CP) * (dp_bar * 1e5) / PUMP_EFF
                    dp_ratio = min(1.0, self.opt_boiler_target_dp_bar / max(dp_bar, 0.1))
                    p_pump_saved_w = p_pump_cur_w * max(0.0, 1.0 - (dp_ratio ** 1.5))
                    q_tank_loss_extra_w = 6.3 * dtw_charge
                    if (
                        hrs_to_close <= self.opt_boiler_eod_hr
                        or usable_tank_j >= self.opt_boiler_discharge_ratio * est_rem_j
                    ):
                        # Drain tank cleanly before evening departure (~0 stranded MJ at close!)
                        tw_req = min_tw_load
                    elif (
                        self._max_occ_today > 0.0
                        and occ > 0.0
                        and hour_next >= self.morning_start_hour + 0.50
                        and sustained_load_w >= self.opt_boiler_min_heavy_w
                        and dp_bar >= self.opt_boiler_target_dp_bar + 1.5
                        and tau_discharge_hr <= self.opt_boiler_max_tau_hr
                        and sustained_rem_j >= 1.5 * charge_j
                        and (w_elec * p_pump_saved_w >= 2.5 * w_gas * q_tank_loss_extra_w)
                    ):
                        # Sustained heavy winter load with fast guaranteed tank discharge & strong pump savings!
                        tw_req = tw_low_dp
                    else:
                        # Mild / 1-AHU / pre-arrival / warmup transient -> never strand heat in the 1.5 m^3 tank!
                        tw_req = min(tw_req, max(min_tw_load + 1.5, t_water_cur))
                # else (in preheat): keep standard v8 tw_req so mild mornings never overcharge tank!
            elif self.use_min_tw_boiler:
                cw_hi = WATER_CAP_PER_SQRT_BAR * math.sqrt(19.0)
                min_tw_for_load = max_q_coil_t_sup + (max_required_q_coil_w / cw_hi) + 1.5
                if not in_occupied_window and oat < 282.0:
                    tw_req = max(min_tw_for_load + 2.0, min(t_water_cur, 344.0))
                elif in_occupied_window:
                    rem_sec = hrs_to_close * 3600.0
                    usable_tank_j = BOILER_TANK_CAP_J_PER_K * max(0.0, t_water_cur - max(self.boiler_min_active_k, min_tw_for_load))
                    est_rem_j = max(sum_required_q_coil_w, self._coil_heat_ema_w) * rem_sec
                    if hrs_to_close <= self.boiler_eod_discharge_hr or (hrs_to_close <= 6.5 and usable_tank_j > 0.80 * est_rem_j):
                        tw_req = min_tw_for_load
                    else:
                        tw_req = min(tw_req, min_tw_for_load + 2.0)
            elif in_occupied_window and hrs_to_close <= self.boiler_eod_discharge_hr:
                tw_eod = max_q_coil_t_sup + (max_required_q_coil_w / MAX_WATER_CAP_PER_VAV) + 1.0
                tw_req = min(tw_req, tw_eod)

            tw_sp = float(np.clip(tw_req, self.boiler_min_active_k, self.boiler_max_active_k))
            if self.water_temp_act_idx is not None:
                continuous[self.water_temp_act_idx] = self._to_norm(tw_sp, self.swt_min, self.swt_max)
            self._prev_tw_sp = tw_sp

        elif need_boiler_precharge:
            discrete[self.water_discrete_idx] = 0
            tw_pre = float(np.clip(boiler_precharge_target_k, self.boiler_min_active_k, self.boiler_max_active_k))
            if self.water_temp_act_idx is not None:
                continuous[self.water_temp_act_idx] = self._to_norm(tw_pre, self.swt_min, self.swt_max)
            if self.water_dp_act_idx is not None:
                continuous[self.water_dp_act_idx] = -1.0
            self._prev_tw_sp = tw_pre
        else:
            discrete[self.water_discrete_idx] = 0
            if self.water_temp_act_idx is not None:
                continuous[self.water_temp_act_idx] = -1.0
            if self.water_dp_act_idx is not None:
                continuous[self.water_dp_act_idx] = -1.0
            self._prev_tw_sp = self.swt_min

        return {
            "continuous_action": continuous,
            "discrete_action": discrete,
        }


# Final locked v9 parameters (strictly tuned & selected on DEV only).
LOCKED_V9_PARAMS: dict[str, object] = {
    # v8 locked base
    "use_geom_gcap": True,
    "use_exact_mixed_sat": True,
    "use_newsvendor_margin": True,
    "use_on_vs_wait_mpc": True,
    "use_smart_precond": False,
    "use_min_tw_boiler": False,
    "use_adaptive_holiday": True,
    # v9 validated CORE4 physics upgrades
    "use_gain_step_model": True,
    "use_slab_precond": True,
    "use_pontryagin_eod": True,
    "use_opt_boiler_dp_eod": True,
    "use_cool_tight_margin": False,
    "use_vent_floor_batch": False,
    "use_pump_aware_eval": False,
    # Module 1: Cold-wall-safe exact 5x internal-gain step
    "gain_init_w_m2": 6.5,
    "gain_adapt_alpha": 0.35,
    "gain_heat_start_frac": 0.0,
    "gain_heat_ramp_hr": 0.35,
    "gain_cool_morn_pad_scale": 0.35,
    # Module 2: Heating-only deep-soak slab preconditioning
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
    # Module 3: Refined Pontryagin finite-horizon EOD
    "eod_window_hr": 0.50,
    "eod_off_bias": 1.02,
    "eod_unc_scale": 0.15,
    "eod_max_dev_k": 3.0,
    "eod_use_occ_surv": True,
    "eod_margin_relax_steps": 4,
    # Module 4: Exact fixed-tank joint Boiler-Tw / Pump-dP + EOD discharge + ASHP detection
    "opt_boiler_target_dp_bar": 2.2,
    "opt_boiler_discharge_ratio": 0.72,
    "opt_boiler_min_heavy_w": 35000.0,
    "opt_boiler_max_tau_hr": 1.2,
    "opt_boiler_eod_hr": 2.1,
    "opt_boiler_detect_ashp": True,
}
