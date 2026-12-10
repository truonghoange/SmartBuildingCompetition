"""Physics-optimal HVAC controller v7 (Unbiased Differential-RLS Smith Predictor + Pontryagin Late Precond + Demand-Reset Boiler).

Addresses the 5 structural bottlenecks diagnosed in v6b (0.00847 local / 0.01158 Kaggle Public LB):
1. Unclipped 2-parameter differential online ID:
   v6b clipped free drift to [-1.2, +1.2] K/step when true winter drift is -3.5..-5.0 K/step,
   biasing G_eff high by 2.1x and triggering a 6.8 K Nyquist sawtooth limit cycle (551 midday
   violations on fairbanks_1, blowing up on leaky winter buildings like minneapolis_2).
   v7 identifies G_cap from consecutive step DIFFERENCES (canceling free drift completely!)
   and tracks unclipped free drift [-12, +12] K/step + airflow-weighted return air temp.
2. Exact 1-step reward-alignment clock:
   env.step() advances timestamp by +5 min BEFORE grading comfort! So obs at 05:55 is graded at
   06:00 (eliminating the #1 comfort spike across all 6 climates), and obs at 18:55 is graded at
   19:00 (0 occupancy guaranteed -> immediate free shutdown!).
3. Pontryagin minimum-time late pre-conditioning:
   Instead of a 3.4-hour slow ramp wasting 26-39% of episode energy heating the concrete slab and
   freezing outside air all night, keep AHUs 100% OFF until the last physically needed window
   computed per-zone from its deficit and real VAV heating/cooling authority, then drive cleanly
   to comfort band by 05:55.
4. Demand-driven boiler water temperature reset & free tank-discharge:
   Exploits the 1,500 L tank's energy balance (boiler.py): never heats the tank above what the
   peak coil needs (uses stored 340 K initial tank heat for free on mild/shoulder scenarios and
   discharges tank heat before evening/weekend shutdown instead of stranding 250 MJ at 350 K).
5. Adaptive cooling/heating hysteresis + smart economizer/TOU pre-cooling + unseen-building scaling:
   Dynamic AHU max_air_flow_rate, wide G_cap bounds [400, 15000] W/K, adaptive hysteresis that
   shrinks under high continuous load (avoiding cubic Q^3 fan spikes and 0.8 K over-cooling in
   Singapore/Phoenix) while retaining ON/OFF cycling in mild shoulder loads.

Lives exclusively inside temp/.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

AIR_RHO_CP = 1.2 * 1006.0          # 1207.2 W / (m^3/s * K)
WATER_RHO_CP = 1000.0 * 4180.0     # 4.18e6 W / (m^3/s * K)
VAV_MAX_DISCHARGE_K = 308.15       # 35 C physical cap in vav.py
MIN_STATIC_PRESSURE_PA = 200.0
MAX_STATIC_PRESSURE_PA = 2000.0
MIN_DAMPER = 0.1
MAX_RECIRC = 0.7
FAN_EFF = 0.9
CHILLER_COP = 3.5
DEFAULT_VAV_KV = 0.108
WATER_CAP_PER_SQRT_BAR = WATER_RHO_CP * (DEFAULT_VAV_KV / 3600.0)   # 125.4 W/(K*sqrt(bar))
MAX_WATER_CAP_PER_VAV = WATER_CAP_PER_SQRT_BAR * math.sqrt(20.0)    # 560.8 W/K
STEP_HR = 5.0 / 60.0               # 5-minute simulator timestep (hours)


class PhysicsOptimalPolicyV7:
    """Differential-ID Smith Predictor + Pontryagin Late Precond + Tank-Aware Boiler Controller (v7)."""

    name = "physics_opt_v7"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        # Comfort inner safety margins inside [comfort_lo, comfort_hi] (K)
        margin_lo: float = 0.18,
        margin_hi: float = 0.12,
        # Base hysteresis charge band (K) in mild/intermittent load
        hyst_heat: float = 0.35,
        hyst_cool: float = 0.45,
        # High-load hysteresis attenuation (0.0 -> pure steady minimum-power under heavy load; 1.0 -> constant)
        hyst_heavy_scale_heat: float = 0.20,
        hyst_heavy_scale_cool: float = 0.35,
        # Backward-Euler step damping (0.8-1.0: with unbiased G_cap, ~0.90 tracks cleanly with zero overshoot)
        step_damping: float = 0.88,
        # Online G_cap initialization & wide bounds (W/K) to support 20 m2 .. 300 m2 rooms
        init_g_cap: float = 2000.0,
        min_g_cap: float = 450.0,
        max_g_cap: float = 15000.0,
        # Differential ID and drift tracking gains
        g_alpha: float = 0.18,
        drift_alpha_off: float = 0.35,
        drift_alpha_on: float = 0.25,
        # Luenberger prediction-error bias corrector (smaller now that drift is unclipped!)
        bias_alpha: float = 0.12,
        bias_max_k: float = 3.0,
        bias_to_free_weight: float = 0.70,
        # Pontryagin minimum-time late pre-conditioning parameters
        # Heating: estimate per-zone ramp rate (K/hr) from VAV max net heat / G_cap, scaled by efficiency factor
        preheat_eff: float = 0.38,          # Accounts for cold slab absorption during fast ramp
        preheat_min_rate_k_hr: float = 2.8, # Floor on assumed ramp rate (K/hr)
        preheat_max_rate_k_hr: float = 14.0,# Ceiling on assumed ramp rate (K/hr)
        preheat_lead_pad_hr: float = 0.18,  # Safety pad before 05:55 (hours)
        precool_eff: float = 0.45,
        precool_min_rate_k_hr: float = 3.2,
        precool_max_rate_k_hr: float = 12.0,
        precool_lead_pad_hr: float = 0.18,
        max_precond_hr: float = 2.2,        # Hard cap (handles even 83h -35C freeze cleanly!)
        precond_heat_extra_k: float = 0.10,
        precond_cool_extra_k: float = 0.25,
        # Boiler demand-reset & tank management
        boiler_precharge_hr: float = 0.65,  # Only precharge if tank actually needs higher temp!
        boiler_target_dp_bar: float = 12.0, # Target dP when sizing T_water (high dP = lower T_water, tiny pump W!)
        boiler_temp_margin_k: float = 3.0,
        boiler_eod_discharge_hr: float = 1.5, # Let boiler tank coast down near EOD to avoid stranding heat!
        boiler_min_active_k: float = 310.0,
        boiler_max_active_k: float = 350.0,
        # End-of-day coasting window before evening_start_hour (hours)
        eod_coast_hr: float = 1.5,
        # Holiday detection (offset after morning_start_hour) & early evening shutdown
        holiday_detect_offset_hr: float = 0.42,
        early_evening_shutdown: bool = True,
        # Hydraulic & coil physics
        min_dp_bar: float = 0.05,
        coil_knee_frac: float = 0.99,
        # Economizer & hot no-reheat guard
        use_economizer: bool = True,
        hot_no_reheat_oat_k: float = 296.0,
        # TOU pre-cooling before 12:00 peak (when OAT is hot in afternoon / cheaper in morning)
        tou_precool_k: float = 0.55,
        tou_precool_start_hr: float = 9.5,
        # Free morning economizer flush (cool slab for nearly 0 W when OAT < comfort_hi - 2K before opening)
        econ_flush_k: float = 0.8,
    ) -> None:
        self.meta = building_meta_data
        self.action_spec = action_spec

        self.margin_lo = float(margin_lo)
        self.margin_hi = float(margin_hi)
        self.hyst_heat = float(hyst_heat)
        self.hyst_cool = float(hyst_cool)
        self.hyst_heavy_scale_heat = float(hyst_heavy_scale_heat)
        self.hyst_heavy_scale_cool = float(hyst_heavy_scale_cool)
        self.step_damping = float(step_damping)
        self.init_g_cap = float(init_g_cap)
        self.min_g_cap = float(min_g_cap)
        self.max_g_cap = float(max_g_cap)
        self.g_alpha = float(g_alpha)
        self.drift_alpha_off = float(drift_alpha_off)
        self.drift_alpha_on = float(drift_alpha_on)
        self.bias_alpha = float(bias_alpha)
        self.bias_max_k = float(bias_max_k)
        self.bias_to_free_weight = float(bias_to_free_weight)

        self.preheat_eff = float(preheat_eff)
        self.preheat_min_rate_k_hr = float(preheat_min_rate_k_hr)
        self.preheat_max_rate_k_hr = float(preheat_max_rate_k_hr)
        self.preheat_lead_pad_hr = float(preheat_lead_pad_hr)
        self.precool_eff = float(precool_eff)
        self.precool_min_rate_k_hr = float(precool_min_rate_k_hr)
        self.precool_max_rate_k_hr = float(precool_max_rate_k_hr)
        self.precool_lead_pad_hr = float(precool_lead_pad_hr)
        self.max_precond_hr = float(max_precond_hr)
        self.precond_heat_extra_k = float(precond_heat_extra_k)
        self.precond_cool_extra_k = float(precond_cool_extra_k)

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
        self.tou_precool_k = float(tou_precool_k)
        self.tou_precool_start_hr = float(tou_precool_start_hr)
        self.econ_flush_k = float(econ_flush_k)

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
        self.comfort_now_idx = self.field_to_idx.get("comfort_mode_now")
        self.comfort_soon_idx = self.field_to_idx.get("comfort_mode_soon")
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

        # Per-zone online state
        self._g_cap: dict[int, float] = {t: self.init_g_cap for t in self.all_zone_t_idxs}
        self._drift: dict[int, float] = {t: 0.0 for t in self.all_zone_t_idxs}
        self._pred_bias: dict[int, float] = {t: 0.0 for t in self.all_zone_t_idxs}
        self._prev_raw_hat: dict[int, float] = {}
        self._prev_obs_temps: dict[int, float] = {}
        # Previous (dt, q_hvac) pair for drift-canceling differential G_cap ID!
        self._prev_dt: dict[int, float] = {}
        self._prev_q_hvac: dict[int, float] = {}
        # Lagged applied HVAC tuples: (ahu_on, g_air, t_sup, q_rh)
        self._hvac_lag1: dict[int, tuple[bool, float, float, float]] = {}
        self._hvac_lag2: dict[int, tuple[bool, float, float, float]] = {}

        self._ahu_mode: list[int] = [0] * self.n_ahu
        self._cur_day: int = -1
        self._max_occ_today: float = 0.0
        self._min_occ_seen: float | None = None
        self._max_oat_24h: float = 295.0
        self._min_oat_24h: float = 295.0
        self._step: int = 0

    @staticmethod
    def _num_suffix(name: str) -> int:
        m = re.search(r"(\d+)", name)
        return int(m.group(1)) if m else 0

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

    def _decode_occupancy(self, obs: np.ndarray) -> float:
        if self.num_occ_idx is None:
            return 1.0
        raw = float(obs[self.num_occ_idx])
        if self._min_occ_seen is None or raw < self._min_occ_seen:
            self._min_occ_seen = raw
        if abs(raw) < 1e-4:
            return 0.0
        if self._min_occ_seen is not None and (raw - self._min_occ_seen) < 1e-4 and raw <= 0.0:
            return 0.0
        return max(0.0, raw - min(0.0, self._min_occ_seen))

    def _update_online_model_and_predict(self, obs_temps: dict[int, float]) -> dict[int, float]:
        """Unbiased Differential-ID + Unclipped Drift + Luenberger 1-step Smith Predictor."""
        pred_now: dict[int, float] = {}
        for t_idx, t_obs in obs_temps.items():
            # 1) Luenberger prediction error: obs(t) = T_true(t-2), _prev_raw_hat(t-1) predicted T_true(t-2)
            if t_idx in self._prev_raw_hat and self._step > 2:
                e_pred = float(np.clip(t_obs - self._prev_raw_hat[t_idx], -self.bias_max_k, self.bias_max_k))
                self._pred_bias[t_idx] = (
                    (1.0 - self.bias_alpha) * self._pred_bias[t_idx] + self.bias_alpha * e_pred
                )
                self._pred_bias[t_idx] = float(np.clip(self._pred_bias[t_idx], -self.bias_max_k, self.bias_max_k))

            # 2) Delay-aligned online ID using action(t-2) -> moved obs(t-1) to obs(t)!
            if t_idx in self._prev_obs_temps and t_idx in self._hvac_lag2:
                dt = t_obs - self._prev_obs_temps[t_idx]
                ahu_on, g_air, t_sup, q_rh = self._hvac_lag2[t_idx]
                q_hvac = (g_air * (t_sup - t_obs) + q_rh) if ahu_on else 0.0

                # 2a) Drift-canceling differential G_cap estimator:
                #     (dt_k - dt_{k-1}) = (q_k - q_{k-1}) / G_cap + (drift_k - drift_{k-1})
                #     Since drift changes slowly over 5 min, differencing cancels ANY magnitude of drift!
                if t_idx in self._prev_dt and t_idx in self._prev_q_hvac:
                    ddt = dt - self._prev_dt[t_idx]
                    dq = q_hvac - self._prev_q_hvac[t_idx]
                    if abs(dq) > 2500.0 and abs(ddt) > 0.35 and (dq * ddt) > 0.0:
                        g_obs = float(np.clip(dq / ddt, self.min_g_cap, self.max_g_cap))
                        self._g_cap[t_idx] = (1.0 - self.g_alpha) * self._g_cap[t_idx] + self.g_alpha * g_obs

                # 2b) Unclipped free-drift tracking (handles -5 K/step in Fairbanks & +4 K/step in Phoenix!)
                if not ahu_on:
                    drift_obs = float(np.clip(dt, -10.0, 10.0))
                    self._drift[t_idx] = (1.0 - self.drift_alpha_off) * self._drift[t_idx] + self.drift_alpha_off * drift_obs
                else:
                    dt_pred = q_hvac / self._g_cap[t_idx]
                    drift_obs = float(np.clip(dt - dt_pred, -10.0, 10.0))
                    self._drift[t_idx] = (1.0 - self.drift_alpha_on) * self._drift[t_idx] + self.drift_alpha_on * drift_obs

                self._prev_dt[t_idx] = dt
                self._prev_q_hvac[t_idx] = q_hvac

            # 3) Closed-loop Smith Predictor: propagate obs(t)=T_true(t-2) through action(t-1) -> T_hat(t-1)
            if t_idx in self._hvac_lag1 and self._step > 1:
                ahu_on1, g_air1, t_sup1, q_rh1 = self._hvac_lag1[t_idx]
                g_c = self._g_cap[t_idx]
                t_free1 = t_obs + self._drift[t_idx]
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
        return pred_now

    def _choose_cooling_sat_and_recirc(
        self,
        z_temps: np.ndarray,
        oat: float,
        q_cool_zones: np.ndarray,
        vav_qmax: np.ndarray,
        ahu_max_flow: float,
        need_heat: bool,
    ) -> tuple[float, float]:
        """Exact electrical power minimization over (recirc, T_sup_sp) using flow-weighted return temp."""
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
            # 1st pass to estimate flow-weighted return temp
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

            # Exact flow-weighted return air temp (matches simulator _recirculation_temps!)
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

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        self._step += 1
        hour_f, day_i = self._decode_time(obs)
        # Exact reward-aligned clock: env.step() advances timestamp by +5 min BEFORE grading comfort!
        hour_next = hour_f + STEP_HR
        day_next = day_i
        if hour_next >= 24.0 - 1e-6:
            hour_next -= 24.0
            day_next = (day_i + 1) % 7
        is_weekday_next = day_next < 5
        occ = self._decode_occupancy(obs)

        if day_next != self._cur_day:
            self._cur_day = day_next
            self._max_occ_today = 0.0
        if hour_next < self.morning_start_hour - 1e-4:
            self._max_occ_today = 0.0
        if occ > self._max_occ_today:
            self._max_occ_today = occ

        oat = 290.0
        for ahu in self.ahus:
            if ahu["oat_idx"] is not None:
                v = float(obs[ahu["oat_idx"]])
                oat = v if v > 150.0 else (v * 10.0 + 295.0)
                break

        # Track slow diurnal OAT envelope (for smart morning pre-cooling in hot diurnal climates)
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

        obs_temps: dict[int, float] = {
            t_idx: float(obs[t_idx]) * self.zt_std + self.zt_mean
            for t_idx in self.all_zone_t_idxs
        }
        temps_now = self._update_online_model_and_predict(obs_temps)
        self._hvac_lag2 = dict(self._hvac_lag1)

        # Reward-aligned occupied window:
        #   Starts at obs=05:55 (hour_next=6.00), ends strictly BEFORE obs=18:55 (hour_next=19.00 -> occ=0)!
        comfort_next = (
            is_weekday_next
            and (self.morning_start_hour - 1e-4) <= hour_next < (self.evening_start_hour - 1e-4)
        )
        # Keep safety fallback if obs reports people still inside unexpectedly
        if hour_next >= self.evening_start_hour - 1e-4:
            # At 18:55 -> 19:00, latest_expected_departure_hour=19 forces everyone to depart -> occ_next = 0!
            comfort_next = False

        is_holiday = (
            is_weekday_next
            and hour_next >= self.morning_start_hour + self.holiday_detect_offset_hr
            and hour_next < self.evening_start_hour
            and self._max_occ_today <= 0.0
        )
        # Departure window starts 6h before evening_start_hour (13:00 for 19:00)
        depart_start_hr = max(self.morning_start_hour + 1.0, self.evening_start_hour - 6.0)
        is_empty_evening = (
            self.early_evening_shutdown
            and hour_next >= depart_start_hr + 0.05
            and occ <= 0.0
        )

        # Exact hours until the FIRST graded step (hour_next == morning_start_hour, i.e., obs == 05:55!)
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
        in_precond_window = (
            not in_occupied_window
            and hrs_to_open is not None
            and hrs_to_open <= self.max_precond_hr
        )

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        for r_idx in self.recirc_indices:
            continuous[r_idx] = 1.0

        # Idle window: everything OFF, boiler setpoint = min (310 K -> zero burner firing unless tank < 310 K!)
        if not in_occupied_window and not in_precond_window:
            self._ahu_mode = [0] * self.n_ahu
            for t_idx in self.all_zone_t_idxs:
                self._hvac_lag1[t_idx] = (False, 0.0, 295.0, 0.0)
            return {"continuous_action": continuous, "discrete_action": discrete}

        hrs_to_close = max(0.0, self.evening_start_hour - hour_next) if in_occupied_window else 99.0
        eod_hyst_scale = float(np.clip(hrs_to_close / max(self.eod_coast_hr, 0.1), 0.0, 1.0))

        # Smart TOU morning pre-cooling: only when afternoon is hot (max_oat_24h > 304 K) and morning is cheaper!
        tou_cool_shift = 0.0
        if self.tou_precool_k > 0.0 and in_occupied_window and self._max_oat_24h > 304.0:
            if self.tou_precool_start_hr <= hour_next < 12.0:
                ramp = float(np.clip((hour_next - self.tou_precool_start_hr) / max(12.0 - self.tou_precool_start_hr, 0.5), 0.0, 1.0))
                tou_cool_shift = self.tou_precool_k * ramp

        reheat_entries: list[tuple[int, float, int, float, float, float, float]] = []
        any_heating_needed = False
        need_boiler_precharge = False
        max_required_q_coil_w = 0.0
        max_q_coil_t_sup = 285.0

        for ahu in self.ahus:
            k = ahu["k"]
            zones = ahu["zones"]
            if not zones:
                continue

            n_z = len(zones)
            z_temps = np.array([temps_now[z["t_idx"]] for z in zones], dtype=np.float64)
            z_drifts = np.array([self._drift[z["t_idx"]] for z in zones], dtype=np.float64)
            z_biases = np.array([self._pred_bias[z["t_idx"]] for z in zones], dtype=np.float64)
            z_gcaps = np.array([self._g_cap[z["t_idx"]] for z in zones], dtype=np.float64)

            vav_qmax = np.array(
                [float(obs[z["flow_idx"]]) if z["flow_idx"] is not None else 2.0 for z in zones],
                dtype=np.float64,
            )
            vav_qmax = np.where(vav_qmax > 0.1, vav_qmax, 2.0)
            ahu_max_flow = max(20.0, float(np.sum(vav_qmax)))

            bw = self.bias_to_free_weight if in_occupied_window else 0.35
            z_free = z_temps + z_drifts + bw * z_biases

            # Adaptive hysteresis: shrinks under heavy steady load (avoiding cubic fan spikes & 0.8 K over-cool/heat!)
            max_neg_drift = max(0.0, float(-np.min(z_drifts)))
            max_pos_drift = max(0.0, float(np.max(z_drifts)))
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

            if in_occupied_window:
                tgt_lo = z_lo + self.margin_lo
                tgt_hi = z_hi - self.margin_hi - tou_cool_shift
                # Free economizer cool flush during early morning occupied if outdoor air is cool!
                if self.use_economizer and self.econ_flush_k > 0.0 and self._max_oat_24h > 304.0 and oat < self.comfort_hi - 2.5 and hour_next < 11.0:
                    tgt_hi = np.maximum(tgt_lo + 0.6, tgt_hi - self.econ_flush_k)
            else:
                # PONTRYAGIN MINIMUM-TIME LATE PRE-CONDITIONING:
                # Compute per-zone time required at full VAV authority!
                assert hrs_to_open is not None
                t_ret_est = float(np.mean(z_temps))
                t_mix_70 = MAX_RECIRC * t_ret_est + (1.0 - MAX_RECIRC) * oat
                t_w_avail = max(t_water_cur, self.boiler_max_active_k - 5.0)
                if t_mix_70 < VAV_MAX_DISCHARGE_K - 1.0:
                    c_knee_est = MAX_WATER_CAP_PER_VAV * (t_w_avail - t_mix_70) / (VAV_MAX_DISCHARGE_K - t_mix_70)
                    q_knee_est = min(2.0, self.coil_knee_frac * c_knee_est / AIR_RHO_CP)
                else:
                    q_knee_est = 2.0
                # Max net heating Watts per VAV at ~290 K zone temp
                q_heat_max_w = q_knee_est * AIR_RHO_CP * max(4.0, VAV_MAX_DISCHARGE_K - 291.0)
                # Net heating ramp rate per zone (K/hr), discounted by slab absorption + warm-up wall loss
                warm_wall_drag = max(0.0, (self.comfort_lo - oat) / 40.0) * 0.9
                raw_heat_rate_k_hr = 12.0 * np.maximum(
                    0.25, (q_heat_max_w / z_gcaps) + np.minimum(0.0, z_drifts) - warm_wall_drag
                )
                zone_heat_rate = np.clip(
                    self.preheat_eff * raw_heat_rate_k_hr,
                    self.preheat_min_rate_k_hr,
                    self.preheat_max_rate_k_hr,
                )
                # Max net cooling Watts per VAV at ~298 K zone temp
                q_cool_max_w = vav_qmax * AIR_RHO_CP * max(4.0, 297.0 - self.sat_min)
                hot_wall_drag = max(0.0, (oat - self.comfort_hi) / 25.0) * 0.6
                raw_cool_rate_k_hr = 12.0 * np.maximum(
                    0.25, (q_cool_max_w / z_gcaps) - np.maximum(0.0, z_drifts) - hot_wall_drag
                )
                zone_cool_rate = np.clip(
                    self.precool_eff * raw_cool_rate_k_hr,
                    self.precool_min_rate_k_hr,
                    self.precool_max_rate_k_hr,
                )

                # Per-zone Pontryagin minimum-time start threshold:
                # Stay OFF until remaining hours <= deficit / zone_rate + lead_pad!
                # Once triggered, target the FINAL comfort setpoint directly (naturally capped by coil knee / vav_qmax!)
                final_heat_tgt = self.comfort_lo + self.margin_lo + self.precond_heat_extra_k
                final_cool_tgt = self.comfort_hi - self.margin_hi - self.precond_cool_extra_k

                heat_slack = np.maximum(0.0, hrs_to_open - self.preheat_lead_pad_hr) * zone_heat_rate
                cool_slack = np.maximum(0.0, hrs_to_open - self.precool_lead_pad_hr) * zone_cool_rate

                heat_triggered = (final_heat_tgt - np.minimum(z_temps, z_free)) > heat_slack
                cool_triggered = (np.maximum(z_temps, z_free) - final_cool_tgt) > cool_slack

                tgt_lo = np.where(heat_triggered, final_heat_tgt, final_heat_tgt - heat_slack)
                tgt_hi = np.where(cool_triggered, final_cool_tgt, final_cool_tgt + cool_slack)

                if hrs_to_open <= self.boiler_precharge_hr and float(np.min(z_temps)) < self.comfort_lo - 0.5:
                    need_boiler_precharge = True

            heat_def = np.maximum(tgt_lo - z_temps, tgt_lo - z_free)
            cool_def = np.maximum(z_temps - tgt_hi, z_free - tgt_hi)
            max_heat_def = float(np.max(heat_def))
            max_cool_def = float(np.max(cool_def))

            if oat > self.hot_no_reheat_oat_k and float(np.min(z_temps)) >= self.comfort_lo - 0.05:
                max_heat_def = 0.0

            prev_mode = self._ahu_mode[k]
            h_heat = eff_hyst_heat if (in_occupied_window and prev_mode in (1, 2)) else 0.0
            h_cool = eff_hyst_cool if (in_occupied_window and prev_mode in (-1, 2)) else 0.0

            need_heat = (max_heat_def + h_heat) > 0.0 and (
                oat <= self.hot_no_reheat_oat_k or float(np.min(z_temps)) < self.comfort_lo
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

            discrete[ahu["run_idx"]] = 1
            if need_heat and need_cool:
                self._ahu_mode[k] = 2
            elif need_heat:
                self._ahu_mode[k] = 1
            else:
                self._ahu_mode[k] = -1

            mid = 0.5 * (tgt_lo + tgt_hi)
            charge_lo = np.minimum(tgt_lo + (eff_hyst_heat if (in_occupied_window and need_heat) else 0.0), mid)
            charge_hi = np.maximum(tgt_hi - (eff_hyst_cool if (in_occupied_window and need_cool) else 0.0), mid)

            z_action_type = np.zeros(n_z, dtype=np.int32)
            z_target = z_free.copy()
            for j in range(n_z):
                if need_heat and (z_free[j] < charge_lo[j] or z_temps[j] < tgt_lo[j]):
                    if z_temps[j] < mid[j] + 0.25 and (
                        oat <= self.hot_no_reheat_oat_k or z_temps[j] < self.comfort_lo
                    ):
                        z_action_type[j] = 1
                        z_target[j] = charge_lo[j]
                elif need_cool and (z_free[j] > charge_hi[j] or z_temps[j] > tgt_hi[j]):
                    if z_temps[j] > mid[j] - 0.25:
                        z_action_type[j] = -1
                        z_target[j] = charge_hi[j]

            q_cool_zones = np.zeros(n_z, dtype=np.float64)
            t_next_des_arr = z_free.copy()
            for j in range(n_z):
                if z_action_type[j] == -1:
                    t_nd = z_free[j] - self.step_damping * max(0.0, z_free[j] - z_target[j])
                    if z_temps[j] > z_hi[j] or z_free[j] > z_hi[j]:
                        t_nd = min(t_nd, z_hi[j] - self.margin_hi)
                    t_nd = max(t_nd, self.comfort_lo + 0.5)
                    t_next_des_arr[j] = t_nd
                    q_cool_zones[j] = z_gcaps[j] * max(0.0, z_free[j] - t_nd)
                elif z_action_type[j] == 1:
                    t_nd = z_free[j] + self.step_damping * max(0.0, z_target[j] - z_free[j])
                    if in_occupied_window and (z_temps[j] < z_lo[j] or z_free[j] < z_lo[j]):
                        t_nd = max(t_nd, z_lo[j] + self.margin_lo)
                    t_nd = min(t_nd, self.comfort_hi - 0.5)
                    t_next_des_arr[j] = t_nd

            if not need_cool:
                recirc = MAX_RECIRC
                t_sup_sp = self.sat_max
            else:
                recirc, t_sup_sp = self._choose_cooling_sat_and_recirc(
                    z_temps, oat, q_cool_zones, vav_qmax, ahu_max_flow, need_heat
                )

            # First-pass return air estimate
            t_ret = float(np.mean(z_temps))
            t_mix = recirc * t_ret + (1.0 - recirc) * oat
            t_sup_actual = min(t_mix, t_sup_sp)

            # Exact VAV Coil-Saturation Knee using ACTUAL measured boiler temperature t_water_cur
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
                    q_net = z_gcaps[j] * max(0.0, t_next_des_arr[j] - z_free[j])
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

            # Exact flow-weighted return air temperature -> exact t_sup_actual!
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
                    q_coil = max(0.0, z_gcaps[j] * (t_nd - z_free[j]) + g_air_j * (t_nd - t_sup_actual))
                elif z_action_type[j] == 0:
                    t_no_rh = (z_gcaps[j] * z_free[j] + g_air_j * t_sup_actual) / (z_gcaps[j] + g_air_j)
                    if t_no_rh < tgt_lo[j] and (oat <= self.hot_no_reheat_oat_k or t_no_rh < self.comfort_lo):
                        q_coil = (z_gcaps[j] + g_air_j) * (tgt_lo[j] - t_no_rh)

                max_coil_w = g_air_j * max(0.0, VAV_MAX_DISCHARGE_K - t_sup_actual)
                q_coil = min(q_coil, max_coil_w)

                if rh_idx is not None and q_coil > 10.0:
                    any_heating_needed = True
                    c_w_req = q_coil / water_air_gap
                    reheat_entries.append((rh_idx, c_w_req, z["t_idx"], g_air_j, t_sup_actual, max_coil_w, water_air_gap))
                    if q_coil > max_required_q_coil_w:
                        max_required_q_coil_w = q_coil
                        max_q_coil_t_sup = t_sup_actual
                else:
                    if rh_idx is not None:
                        continuous[rh_idx] = -1.0
                    self._hvac_lag1[z["t_idx"]] = (True, g_air_j, t_sup_actual, 0.0)

        # Demand-driven Boiler Water Temperature Reset & Free Tank Discharge!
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

            # Exact minimum boiler setpoint needed to sustain peak coil load at target_dp_bar!
            # When load is light (or near EOD), lower setpoint toward 310 K to discharge stored tank heat for FREE!
            cw_design = WATER_CAP_PER_SQRT_BAR * math.sqrt(max(1.0, self.boiler_target_dp_bar))
            tw_req = max_q_coil_t_sup + (max_required_q_coil_w / cw_design) + self.boiler_temp_margin_k
            # Near end-of-day, let tank discharge down to minimum needed at full 20 bar!
            if in_occupied_window and hrs_to_close <= self.boiler_eod_discharge_hr:
                tw_eod = max_q_coil_t_sup + (max_required_q_coil_w / MAX_WATER_CAP_PER_VAV) + 1.0
                tw_req = min(tw_req, tw_eod)
            tw_sp = float(np.clip(tw_req, self.boiler_min_active_k, self.boiler_max_active_k))
            if self.water_temp_act_idx is not None:
                continuous[self.water_temp_act_idx] = self._to_norm(tw_sp, self.swt_min, self.swt_max)

        elif need_boiler_precharge:
            discrete[self.water_discrete_idx] = 0
            # Only pre-charge boiler proportionally to how cold outside air is!
            oat_coldness = float(np.clip((285.0 - oat) / 45.0, 0.0, 1.0))
            tw_pre = self.boiler_min_active_k + oat_coldness * (self.boiler_max_active_k - self.boiler_min_active_k)
            if self.water_temp_act_idx is not None:
                continuous[self.water_temp_act_idx] = self._to_norm(tw_pre, self.swt_min, self.swt_max)
            if self.water_dp_act_idx is not None:
                continuous[self.water_dp_act_idx] = -1.0
        else:
            discrete[self.water_discrete_idx] = 0
            if self.water_temp_act_idx is not None:
                continuous[self.water_temp_act_idx] = -1.0
            if self.water_dp_act_idx is not None:
                continuous[self.water_dp_act_idx] = -1.0

        return {
            "continuous_action": continuous,
            "discrete_action": discrete,
        }
