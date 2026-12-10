"""Khởi tạo cấu hình tòa nhà, hình học zone_map, giải mã thời gian & hàm chi phí (PHẦN 1 — CHIẾN).

Chịu trách nhiệm:
  - Phân tích `building_meta_data` và `action_spec` thành cấu trúc AHU -> VAV/Zone.
  - Tính diện tích sàn từng phòng từ `zone_map` (trích xuất thành phần liên thông 4 hướng)
    để khởi tạo độ cứng nhiệt G_cap ngay ở bước 0 (khử dao động sáng thứ Hai).
  - Quy đổi trọng số phạt tiện nghi / điện / carbon về đơn vị USD & Watt (`_reward_weights_per_watt`).
  - Giải mã giờ trong ngày, ngày trong tuần, và tổng số người (`_decode_time`, `_decode_occupancy`).
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from .constants import (
    AIR_CAP_RATE_PER_M2,
    AIR_RHO_CP,
    BOILER_TANK_CAP_J_PER_K,
    CARBON_BY_HOUR,
    CHILLER_COP,
    C_ELEC_PER_AHU,
    C_GAS_PER_AHU,
    DEFAULT_VAV_KV,
    FAN_EFF,
    GAS_CARBON_EXACT_KG_PER_KWH,
    GAS_CARBON_KG_PER_KWH,
    GAS_PRICE_USD_PER_KWH,
    MAX_RECIRC,
    MAX_STATIC_PRESSURE_PA,
    MAX_WATER_CAP_PER_VAV,
    MIN_DAMPER,
    MIN_STATIC_PRESSURE_PA,
    PERSON_SENSIBLE_W,
    PUMP_EFF,
    STEP_HR,
    STEP_SEC,
    VAV_MAX_DISCHARGE_K,
    WATER_CAP_PER_SQRT_BAR,
    WATER_RHO_CP,
    WEEKDAY_ELEC_PRICE,
    _ndimage,
)


class BuildingSetupMixin:
    """Mixin khởi tạo hình học tòa nhà, quy đổi đơn vị và giải mã quan sát."""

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
        # --- v10 modular breakthrough feature toggles (all False => bitwise v9 parity!) ---
        use_two_node_observer: bool = False,
        use_thermal_occ_sensing: bool = False,
        use_sparse_pulse_sleep: bool = False,
        use_adaptive_bang_precond: bool = False,
        use_exact_boiler_ashp_v10: bool = False,
        use_universal_kaggle_guards: bool = False,
        use_v10_tight_margin: bool = False,
        # --- Module A: 3-Node Exact Geometry (Air + Slab + Wall) Observer params ---
        obs_mass_w_m2k: float = 4.89,
        obs_mass_rate: float = 0.022,
        obs_iw_w_mk: float = 13.5,
        obs_ew_w_mk: float = 6.25,
        obs_wall_rate: float = 0.045,
        obs_load_alpha: float = 0.35,
        obs_trend_alpha: float = 0.30,
        obs_gain_init_w_m2: float = 8.0,
        obs_gain_alpha: float = 0.40,
        obs_pred_bias_alpha: float = 0.08,
        obs_use_for_control: bool = True,
        obs_use_3node_geom: bool = True,
        obs_use_smooth_trend: bool = True,
        # --- Module B: Bayesian Thermal Occupancy Sensing params ---
        occ_track_morning: bool = True,
        occ_use_urem_closure: bool = True,
        occ_one_lo: float = 0.65,
        occ_one_hi: float = 1.50,
        occ_multi_tol: float = 0.35,
        occ_gray: float = 0.42,
        occ_max_spread: float = 0.25,
        occ_min_samples: int = 4,
        occ_sig_min_w: float = 30.0,
        occ_sig_max_w: float = 180.0,
        occ_release_cold_k: float = 4.0,
        occ_release_cold_fri_k: float = 12.0,
        occ_release_warm_k: float = 12.0,
        occ_use_weighted_comfort: bool = True,
        occ_allow_partial_assign: bool = True,
        occ_morning_gray: float = 0.36,
        occ_use_2step_confirm: bool = False,
        occ_quiet_dt_max: float = 0.25,
        occ_quiet_dqh_max: float = 2500.0,
        occ_morn_local_bg_max: float = 0.30,
        # --- Module C: Sparse-Occupancy AHU Pulse-and-Sleep params ---
        sparse_min_empty_frac: float = 0.50,
        sparse_max_active_zones: int = 5,
        sparse_max_horizon: int = 6,
        sparse_max_charge_k: float = 2.0,
        sparse_savings_bias: float = 1.04,
        sparse_allow_heat: bool = True,
        sparse_allow_cool: bool = True,
        # --- Module D: Adaptive Per-Zone Late Bang-Bang Preconditioning (Heat + Cool) params ---
        bang_preheat_eff: float = 0.85,
        bang_preheat_min_rate_k_hr: float = 2.5,
        bang_preheat_lead_pad_hr: float = 0.08,
        bang_preheat_arrival_blend: float = 0.0,
        bang_precond_heat_extra_k: float = 0.02,
        bang_precool_eff: float = 0.85,
        bang_precool_max_rate_k_hr: float = 28.0,
        bang_precool_lead_pad_hr: float = 0.06,
        bang_precond_cool_extra_k: float = 0.08,
        bang_max_precond_hr: float = 1.5,
        bang_slab_deep_thresh_k: float = 17.5,
        bang_self_tune_lead: bool = True,
        bang_lead_step_up_hr: float = 0.12,
        bang_lead_step_dn_hr: float = 0.05,
        # --- Module E: Enhanced Boiler/ASHP & Tighter 3-Node Margin params ---
        v10_boiler_target_dp_bar: float = 1.4,
        v10_boiler_min_heavy_w: float = 18000.0,
        v10_boiler_max_tau_hr: float = 1.8,
        v10_boiler_eod_hr: float = 1.6,
        v10_nv_base_lo: float = 0.010,
        v10_nv_base_hi: float = 0.008,
        v10_nv_k_sigma: float = 1.10,
        v10_nv_min_k: float = 0.018,
        v10_nv_max_k: float = 0.18,
        # --- v9 Module 1: Exact 5x Internal-Gain Step params ---
        gain_init_w_m2: float = 6.5,
        gain_adapt_alpha: float = 0.35,
        gain_heat_start_frac: float = 0.0,
        gain_heat_ramp_hr: float = 0.35,
        gain_cool_morn_pad_scale: float = 0.35,
        # --- v9 Module 2: Heating-Only Deep-Soak Slab Precond params ---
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
        # --- v9 Module 3: Refined Pontryagin Bellman EOD params ---
        eod_window_hr: float = 0.50,
        eod_off_bias: float = 1.02,
        eod_unc_scale: float = 0.15,
        eod_max_dev_k: float = 3.0,
        eod_use_occ_surv: bool = True,
        eod_margin_relax_steps: int = 4,
        # --- v9 Module 4: Joint Boiler-Tw / Pump-dP + Tank Discharge ---
        opt_boiler_target_dp_bar: float = 2.2,
        opt_boiler_discharge_ratio: float = 0.72,
        opt_boiler_min_heavy_w: float = 35000.0,
        opt_boiler_max_tau_hr: float = 1.2,
        opt_boiler_eod_hr: float = 2.1,
        opt_boiler_detect_ashp: bool = True,
        # --- v9 Module 5: Asymmetric Tight Cooling Margin ---
        cool_nv_base_hi: float = 0.010,
        cool_nv_k_sigma: float = 1.15,
        cool_nv_min_k: float = 0.022,
        cool_nv_max_k: float = 0.20,
        cool_tou_precool_k: float = 0.0,
        cool_econ_flush_k: float = 0.0,
        cool_precond_extra_k: float = 0.28,
        # --- v9 Module 6: Guarded Ventilation-Floor (s, S) Batching ---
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
        use_adaptive_bang_precool: bool = False,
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

        # v10 flags
        self.use_two_node_observer = bool(use_two_node_observer)
        self.use_thermal_occ_sensing = bool(use_thermal_occ_sensing)
        if self.use_thermal_occ_sensing:
            self.use_two_node_observer = True
        self.use_sparse_pulse_sleep = bool(use_sparse_pulse_sleep)
        self.use_adaptive_bang_precond = bool(use_adaptive_bang_precond)
        # The original ablation switch enables both directions.
        self.use_adaptive_bang_precool = bool(use_adaptive_bang_precool or use_adaptive_bang_precond)
        self.use_exact_boiler_ashp_v10 = bool(use_exact_boiler_ashp_v10)
        self.use_universal_kaggle_guards = bool(use_universal_kaggle_guards)
        self.use_v10_tight_margin = bool(use_v10_tight_margin)

        # v10 params
        self.obs_mass_w_m2k = float(obs_mass_w_m2k)
        self.obs_mass_rate = float(obs_mass_rate)
        self.obs_iw_w_mk = float(obs_iw_w_mk)
        self.obs_ew_w_mk = float(obs_ew_w_mk)
        self.obs_wall_rate = float(obs_wall_rate)
        self.obs_load_alpha = float(obs_load_alpha)
        self.obs_trend_alpha = float(obs_trend_alpha)
        self.obs_gain_init_w_m2 = float(obs_gain_init_w_m2)
        self.obs_gain_alpha = float(obs_gain_alpha)
        self.obs_pred_bias_alpha = float(obs_pred_bias_alpha)
        self.obs_use_for_control = bool(obs_use_for_control)
        self.obs_use_3node_geom = bool(obs_use_3node_geom)
        self.obs_use_smooth_trend = bool(obs_use_smooth_trend)

        self.occ_track_morning = bool(occ_track_morning)
        self.occ_use_urem_closure = bool(occ_use_urem_closure)
        self.occ_one_lo = float(occ_one_lo)
        self.occ_one_hi = float(occ_one_hi)
        self.occ_multi_tol = float(occ_multi_tol)
        self.occ_gray = float(occ_gray)
        self.occ_max_spread = float(occ_max_spread)
        self.occ_min_samples = int(max(1, occ_min_samples))
        self.occ_sig_min_w = float(occ_sig_min_w)
        self.occ_sig_max_w = float(occ_sig_max_w)
        self.occ_release_cold_k = float(occ_release_cold_k)
        self.occ_release_cold_fri_k = float(occ_release_cold_fri_k)
        self.occ_release_warm_k = float(occ_release_warm_k)
        self.occ_use_weighted_comfort = bool(occ_use_weighted_comfort)
        self.occ_allow_partial_assign = bool(occ_allow_partial_assign)
        self.occ_morning_gray = float(occ_morning_gray)
        self.occ_use_2step_confirm = bool(occ_use_2step_confirm)
        self.occ_quiet_dt_max = float(occ_quiet_dt_max)
        self.occ_quiet_dqh_max = float(occ_quiet_dqh_max)
        self.occ_morn_local_bg_max = float(occ_morn_local_bg_max)

        self.sparse_min_empty_frac = float(sparse_min_empty_frac)
        self.sparse_max_active_zones = int(max(1, sparse_max_active_zones))
        self.sparse_max_horizon = int(max(2, min(10, sparse_max_horizon)))
        self.sparse_max_charge_k = float(sparse_max_charge_k)
        self.sparse_savings_bias = float(sparse_savings_bias)
        self.sparse_allow_heat = bool(sparse_allow_heat)
        self.sparse_allow_cool = bool(sparse_allow_cool)

        self.bang_preheat_eff = float(bang_preheat_eff)
        self.bang_preheat_min_rate_k_hr = float(bang_preheat_min_rate_k_hr)
        self.bang_preheat_lead_pad_hr = float(bang_preheat_lead_pad_hr)
        self.bang_preheat_arrival_blend = float(bang_preheat_arrival_blend)
        self.bang_precond_heat_extra_k = float(bang_precond_heat_extra_k)
        self.bang_precool_eff = float(bang_precool_eff)
        self.bang_precool_max_rate_k_hr = float(bang_precool_max_rate_k_hr)
        self.bang_precool_lead_pad_hr = float(bang_precool_lead_pad_hr)
        self.bang_precond_cool_extra_k = float(bang_precond_cool_extra_k)
        self.bang_max_precond_hr = float(bang_max_precond_hr)
        self.bang_slab_deep_thresh_k = float(bang_slab_deep_thresh_k)
        self.bang_self_tune_lead = bool(bang_self_tune_lead)
        self.bang_lead_step_up_hr = float(bang_lead_step_up_hr)
        self.bang_lead_step_dn_hr = float(bang_lead_step_dn_hr)

        self.v10_boiler_target_dp_bar = float(v10_boiler_target_dp_bar)
        self.v10_boiler_min_heavy_w = float(v10_boiler_min_heavy_w)
        self.v10_boiler_max_tau_hr = float(v10_boiler_max_tau_hr)
        self.v10_boiler_eod_hr = float(v10_boiler_eod_hr)
        self.v10_nv_base_lo = float(v10_nv_base_lo)
        self.v10_nv_base_hi = float(v10_nv_base_hi)
        self.v10_nv_k_sigma = float(v10_nv_k_sigma)
        self.v10_nv_min_k = float(v10_nv_min_k)
        self.v10_nv_max_k = float(v10_nv_max_k)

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
        self.cm_now_idx = self.field_to_idx.get("comfort_mode_now")
        self.cm_soon_idx = self.field_to_idx.get("comfort_mode_soon")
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
        self._tidx_to_zpos: dict[int, int] = {}

        for k, ahu_id in enumerate(ahu_ids):
            rooms = ahu_assign[ahu_id]
            zones = []
            for room in rooms:
                vav_id = room.replace("room_", "VAV_", 1)
                t_idx = self.field_to_idx.get(f"{vav_id}_zone_air_temperature_sensor")
                if t_idx is None:
                    continue
                flow_idx = self.field_to_idx.get(f"{vav_id}_supply_air_flowrate_setpoint")
                hsp_idx = self.field_to_idx.get(f"{vav_id}_zone_air_heating_temperature_setpoint_sensor")
                csp_idx = self.field_to_idx.get(f"{vav_id}_zone_air_cooling_temperature_setpoint_sensor")
                acts = self.zone_action_indices.get(vav_id, {})
                zpos = len(self.all_zone_t_idxs)
                zones.append({
                    "room": room,
                    "vav_id": vav_id,
                    "t_idx": t_idx,
                    "zpos": zpos,
                    "flow_idx": flow_idx,
                    "hsp_idx": hsp_idx,
                    "csp_idx": csp_idx,
                    "damper_idx": acts.get("supply_air_damper_percentage_command"),
                    "reheat_idx": acts.get("reheat_valve_percentage_command"),
                })
                self.all_zone_t_idxs.append(t_idx)
                self._room_by_tidx[t_idx] = room
                self._tidx_to_zpos[t_idx] = zpos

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
                "zpos_arr": np.array([z["zpos"] for z in zones], dtype=np.int32),
            })

        self.n_zones_total = max(1, len(self.all_zone_t_idxs))
        n_z_all = self.n_zones_total

        # Geometry extraction: floor area (m^2) + exact interior/exterior wall perimeters (m)
        need_geom = self.use_geom_gcap or self.use_gain_step_model or self.use_two_node_observer
        if need_geom:
            room_areas_m2, room_liw_m, room_lew_m = self._extract_room_geometry(building_meta_data)
        else:
            room_areas_m2, room_liw_m, room_lew_m = {}, {}, {}
        self._g_cap: dict[int, float] = {}
        self._area_m2: dict[int, float] = {}
        self._gain_step: dict[int, float] = {}
        self._areas_arr = np.full(n_z_all, 100.0, dtype=np.float64)
        self._liw_arr = np.full(n_z_all, 22.0, dtype=np.float64)
        self._lew_arr = np.full(n_z_all, 18.0, dtype=np.float64)

        for pos, t_idx in enumerate(self.all_zone_t_idxs):
            rn = self._room_by_tidx[t_idx]
            area = room_areas_m2.get(rn, 100.0)
            self._area_m2[t_idx] = area
            self._areas_arr[pos] = area
            if rn in room_liw_m:
                self._liw_arr[pos] = room_liw_m[rn]
                self._lew_arr[pos] = room_lew_m[rn]
            if self.use_geom_gcap and rn in room_areas_m2:
                g0 = self.geom_g_intercept + self.geom_g_slope_per_m2 * area
                self._g_cap[t_idx] = float(np.clip(g0, self.min_g_cap, self.max_g_cap))
            else:
                self._g_cap[t_idx] = self.init_g_cap

            g_step_0 = (self.gain_init_w_m2 * area) / max(self._g_cap[t_idx], 350.0)
            self._gain_step[t_idx] = float(np.clip(g_step_0, 0.12, 0.70))

        # v9 observer state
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

        # Module A: 3-Node Exact Geometry (Air + Slab + Wall Perimeter) Observer state
        self._c_air_rate = AIR_CAP_RATE_PER_M2 * self._areas_arr             # W/K (12.06 * A)
        self._g_mass = self.obs_mass_w_m2k * self._areas_arr                 # W/K (4.89 * A slab)
        if self.obs_use_3node_geom:
            self._g_wall = self.obs_iw_w_mk * self._liw_arr + self.obs_ew_w_mk * self._lew_arr
        else:
            self._g_wall = np.zeros(n_z_all, dtype=np.float64)
        self._g_2node = self._c_air_rate + self._g_mass + self._g_wall       # W/K
        self._t_mass = np.full(n_z_all, 294.0, dtype=np.float64)
        self._t_wall = np.full(n_z_all, 294.0, dtype=np.float64)
        self._q_base = np.zeros(n_z_all, dtype=np.float64)                   # W (legacy EMA fallback)
        self._q_smooth = np.zeros(n_z_all, dtype=np.float64)                 # W (zero-echo smooth non-occ load)
        self._dq_smooth = np.zeros(n_z_all, dtype=np.float64)                # W/step (smooth trend)
        self._q_occ = np.zeros(n_z_all, dtype=np.float64)                    # W (cumulative attributed occ heat)
        self._q_smooth_inited: bool = False
        self._prev_q_hvac2 = np.zeros(n_z_all, dtype=np.float64)
        self._q_gain = self.obs_gain_init_w_m2 * self._areas_arr             # W
        self._obs_t_prev: np.ndarray | None = None
        self._obs_pred_hat: np.ndarray | None = None
        self._obs_bias_2n = np.zeros(n_z_all, dtype=np.float64)
        self._rec_lag1: dict[str, Any] | None = None
        self._rec_lag2: dict[str, Any] | None = None
        self._last_delta_q = np.zeros(n_z_all, dtype=np.float64)

        # Module B: Full-Day Bayesian Thermal Occupancy Sensing state
        self._occ_lag1: float = 0.0
        self._occ_lag2: float = 0.0
        self._occ_w_samples: list[float] = []
        self._occ_w_person: float = PERSON_SENSIBLE_W
        self._occ_sense_dead: bool = False
        self._occ_leaving: bool = False
        self._occ_cap_est: int = 2
        self._occ_cap_seen_peak: bool = False
        self._occ_arr_min = np.zeros(n_z_all, dtype=np.int32)
        self._occ_arr_upper = np.zeros(n_z_all, dtype=np.int32)
        self._occ_dep_conf = np.zeros(n_z_all, dtype=np.int32)
        self._occ_u_init: int = 999
        self._occ_released = np.zeros(n_z_all, dtype=bool)
        self._occ_pending_gray: tuple[int, np.ndarray] | None = None
        self._occ_day_seen_occ: bool = False
        self._occ_stats: dict[str, int] = {
            "arr_events": 0, "arr_clean": 0,
            "dep_events": 0, "dep_clean": 0,
            "dep_credited": 0, "released_zone_steps": 0,
            "empty_ahu_steps": 0, "sparse_pulse_steps": 0,
            "urem_zero_steps": 0,
        }

        # Module D: Self-tuning per-zone preheat & precool lead adjustments (hours)
        self._zone_lead_adj_hr = np.zeros(n_z_all, dtype=np.float64)
        self._zone_cool_lead_adj_hr = np.zeros(n_z_all, dtype=np.float64)
        self._precond_did_heat_today = np.zeros(n_z_all, dtype=bool)
        self._precond_did_cool_today = np.zeros(n_z_all, dtype=bool)
        self._precond_checked_today: bool = False

        # ASHP runtime detection state
        self._is_ashp: bool = False
        self._proven_boiler: bool = False
        self._prev_tw_sp: float | None = None
        self._prev_tw_obs: float | None = None
        self._prev_coil_any: bool = False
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

    def _extract_room_geometry(
        self, meta: dict[str, Any]
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        """Extract exact room_i floor area (m^2), interior wall length (m), and exterior wall length (m)
        from zone_map in < 2 ms via vectorized 4-connected labeling + bincount."""
        zm = meta.get("zone_map")
        if zm is None:
            zm = meta.get("floor_plan")
        if zm is None or _ndimage is None:
            return {}, {}, {}
        try:
            arr = np.asarray(zm)
            if arr.ndim != 2:
                return {}, {}, {}
            lbl, n_comp = _ndimage.label(arr == 0)
            if n_comp != len(self.all_zone_t_idxs):
                return {}, {}, {}
            cnts = np.bincount(lbl.ravel(), minlength=n_comp + 1)
            areas = {f"room_{i}": float(cnts[i]) * 0.04 for i in range(1, n_comp + 1) if cnts[i] > 0}

            # Classify wall CVs (arr == 1) into exterior wall (4-adjacent to outside arr == 2 or grid border) vs interior wall
            out = arr == 2
            struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
            out_adj = _ndimage.binary_dilation(out, structure=struct4)
            out_adj[0, :] = True
            out_adj[-1, :] = True
            out_adj[:, 0] = True
            out_adj[:, -1] = True
            wall = arr == 1
            ext_w = wall & out_adj
            int_w = wall & (~ext_w)

            fi = np.zeros(n_comp + 1, dtype=np.int64)
            fe = np.zeros(n_comp + 1, dtype=np.int64)
            H, W = arr.shape
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                r0 = slice(max(0, dr), H + min(0, dr))
                c0 = slice(max(0, dc), W + min(0, dc))
                r1 = slice(max(0, -dr), H + min(0, -dr))
                c1 = slice(max(0, -dc), W + min(0, -dc))
                sub_lbl = lbl[r1, c1]
                mi = (sub_lbl > 0) & int_w[r0, c0]
                me = (sub_lbl > 0) & ext_w[r0, c0]
                if np.any(mi):
                    fi += np.bincount(sub_lbl[mi], minlength=n_comp + 1)
                if np.any(me):
                    fe += np.bincount(sub_lbl[me], minlength=n_comp + 1)

            liw = {f"room_{i}": float(fi[i]) * 0.20 for i in range(1, n_comp + 1) if cnts[i] > 0}
            lew = {f"room_{i}": float(fe[i]) * 0.20 for i in range(1, n_comp + 1) if cnts[i] > 0}
            return areas, liw, lew
        except Exception:
            return {}, {}, {}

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
        gas_carb = GAS_CARBON_EXACT_KG_PER_KWH if self.use_universal_kaggle_guards else GAS_CARBON_KG_PER_KWH

        max_e_kw = (C_ELEC_PER_AHU * self.n_ahu) / 1000.0
        max_g_kw = (C_GAS_PER_AHU * self.n_ahu) / 1000.0

        denom_cost = max_e_kw * elec_usd_kwh + max_g_kw * GAS_PRICE_USD_PER_KWH
        denom_carb = max_e_kw * elec_kg_kwh + max_g_kw * gas_carb

        w_elec_per_w = (0.2 * elec_usd_kwh / denom_cost + 0.2 * elec_kg_kwh / denom_carb) / 1000.0
        if self._is_ashp and (self.use_opt_boiler_dp_eod or self.use_exact_boiler_ashp_v10) and self.opt_boiler_detect_ashp:
            oat_c = oat - 273.15
            cop = max(1.0, min(5.0, 3.2 + (oat_c - 7.0) * 0.05))
            w_heat_per_w = w_elec_per_w / cop
        else:
            w_heat_per_w = (0.2 * GAS_PRICE_USD_PER_KWH / denom_cost + 0.2 * gas_carb / denom_carb) / 1000.0
        return w_elec_per_w, w_heat_per_w

    def _comfort_loss_vec(
        self,
        temps: np.ndarray,
        lo: float | np.ndarray,
        hi: float | np.ndarray,
        zone_weights: np.ndarray | None = None,
    ) -> float:
        dev = np.maximum(0.0, np.maximum(temps - hi, lo - temps))
        if not np.any(dev > 0.0):
            return 0.0
        shortfall = np.where(dev <= 5.0, dev / 5.0, 1.0 + ((dev - 5.0) / 5.0) ** 2)
        if zone_weights is not None:
            return float(0.6 * np.dot(shortfall, zone_weights))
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
        if self.use_universal_kaggle_guards:
            # Guard against occ == c (raw == 0.0) when c > 0 has already been observed (_min_occ_seen < -0.5)
            if abs(raw) < 1e-4 and (self._min_occ_seen >= -0.5):
                return 0.0
        else:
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
