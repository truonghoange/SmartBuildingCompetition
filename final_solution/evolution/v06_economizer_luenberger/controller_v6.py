"""Physics-optimal HVAC controller v6:
Clean modular evolution of v3 (Dev-5=0.01679, Val-5=0.00933):
1. Exact 1-step Smith Predictor + delay-aligned G_eff & drift ID (v3's rock-solid core)
2. Exact VAV Coil-Saturation Knee using ACTUAL measured boiler temp t_water_cur
3. Exact Watts-Minimization Economizer (compares exact fan+chiller W of pure econ vs chiller!)
4. Gentle adaptive G_eff upward bump ONLY when a zone is persistently violating & barely moving
   (solves huge 345m2 corner rooms like room_25 with zero oscillation on small rooms!)
5. End-of-day coasting (taper hysteresis & margin in last 60 min before 19:00; boiler stays hot)
6. Extreme-cold slab protection floor (on nights before workdays when OAT < 260 K, prevents
   corner floor slabs from freezing past the VAV 18kW recovery limit!)
7. Morning 06:00 arrival buffer absorbing the 5x internal gain jump at 06:00:00
8. Optimal band-edge riding + faster holiday detection (06:25) + post-13:00 empty shutdown

Lives exclusively inside temp/. Zero hardcoding of building layouts or weather labels.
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
ECON_K_PER_PA = CHILLER_COP / (FAN_EFF * AIR_RHO_CP)  # ~0.00322 K/Pa
DEFAULT_VAV_KV = 0.108             # m^3/h / sqrt(bar)
WATER_CAP_PER_SQRT_BAR = WATER_RHO_CP * (DEFAULT_VAV_KV / 3600.0)  # 125.4 W/(K*sqrt(bar))
MAX_WATER_CAP_PER_VAV = WATER_CAP_PER_SQRT_BAR * math.sqrt(20.0)   # 560.8 W/K at dP=20 bar


class PhysicsOptimalPolicyV6:
    """First-principles Smith-Predictor + Coil-Knee + Exact-Watts-Econ Optimal Controller (v6)."""

    name = "physics_opt_v6"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        # Comfort safety margins inside [294, 297] (K)
        margin_lo: float = 0.14,
        margin_hi: float = 0.12,
        # Pulse-and-coast hysteresis charge band (K) when AHU is ON
        hyst_heat: float = 0.35,
        hyst_cool: float = 0.32,
        # Backward-Euler step damping
        step_damping: float = 0.78,
        # Online G_eff initialization & bounds (W/K)
        init_g_eff: float = 1900.0,
        min_g_eff: float = 650.0,
        max_g_eff: float = 8500.0,
        # Gentle G_eff bump when persistently violating and barely moving
        viol_geff_bump: float = 1.08,
        # Free-drift lookahead weight
        drift_weight: float = 1.0,
        # Pre-conditioning ramp rates (K/hour) before morning_start_hour
        preheat_ramp_k_per_hr: float = 3.2,
        precool_ramp_k_per_hr: float = 4.2,
        preheat_lead_pad_hr: float = 0.25,
        precool_lead_pad_hr: float = 0.22,
        max_precond_hr: float = 4.5,
        # Morning arrival buffer right before 06:00 (absorbs 5x internal gain jump)
        precond_heat_extra_k: float = 0.15,
        precond_cool_extra_k: float = 0.28,
        # Extreme-cold slab protection floor on nights preceding a workday
        night_floor_oat_k: float = 256.0,
        night_floor_temp_k: float = 290.5,
        # Boiler pre-charge lead before morning_start_hour (hours)
        boiler_precharge_hr: float = 1.40,
        # End-of-day coasting window before evening_start_hour (hours)
        eod_coast_hr: float = 1.0,
        # Holiday detection & early evening shutdown
        holiday_detect_hour: float = 6.42,
        early_evening_shutdown: bool = True,
        # Active boiler water temperature setpoint (K)
        water_temp_active_k: float = 350.0,
        min_dp_bar: float = 0.05,
        # Coil-knee airflow safety factor
        coil_knee_frac: float = 0.96,
        # Economizer
        use_economizer: bool = True,
        hot_no_reheat_oat_k: float = 296.0,
        # Optional TOU pre-cooling before 12:00 peak (K)
        tou_precool_k: float = 0.0,
    ) -> None:
        self.meta = building_meta_data
        self.action_spec = action_spec

        self.margin_lo = float(margin_lo)
        self.margin_hi = float(margin_hi)
        self.hyst_heat = float(hyst_heat)
        self.hyst_cool = float(hyst_cool)
        self.step_damping = float(step_damping)
        self.init_g_eff = float(init_g_eff)
        self.min_g_eff = float(min_g_eff)
        self.max_g_eff = float(max_g_eff)
        self.viol_geff_bump = float(viol_geff_bump)
        self.drift_weight = float(drift_weight)
        self.preheat_ramp_k_per_hr = float(preheat_ramp_k_per_hr)
        self.precool_ramp_k_per_hr = float(precool_ramp_k_per_hr)
        self.preheat_lead_pad_hr = float(preheat_lead_pad_hr)
        self.precool_lead_pad_hr = float(precool_lead_pad_hr)
        self.max_precond_hr = float(max_precond_hr)
        self.precond_heat_extra_k = float(precond_heat_extra_k)
        self.precond_cool_extra_k = float(precond_cool_extra_k)
        self.night_floor_oat_k = float(night_floor_oat_k)
        self.night_floor_temp_k = float(night_floor_temp_k)
        self.boiler_precharge_hr = float(boiler_precharge_hr)
        self.eod_coast_hr = float(eod_coast_hr)
        self.holiday_detect_hour = float(holiday_detect_hour)
        self.early_evening_shutdown = bool(early_evening_shutdown)
        self.water_temp_active_k = float(water_temp_active_k)
        self.min_dp_bar = float(min_dp_bar)
        self.coil_knee_frac = float(coil_knee_frac)
        self.use_economizer = bool(use_economizer)
        self.hot_no_reheat_oat_k = float(hot_no_reheat_oat_k)
        self.tou_precool_k = float(tou_precool_k)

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

        self._g_eff: dict[int, float] = {t: self.init_g_eff for t in self.all_zone_t_idxs}
        self._drift: dict[int, float] = {t: 0.0 for t in self.all_zone_t_idxs}
        self._prev_obs_temps: dict[int, float] = {}
        self._hvac_lag1: dict[int, tuple[bool, float, float, float]] = {}
        self._hvac_lag2: dict[int, tuple[bool, float, float, float]] = {}

        self._ahu_mode: list[int] = [0] * self.n_ahu
        self._cur_day: int = -1
        self._max_occ_today: float = 0.0
        self._min_occ_seen: float | None = None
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

    def _update_online_model_and_predict(
        self, obs_temps: dict[int, float], in_occupied_window: bool
    ) -> dict[int, float]:
        """Delay-aligned online ID using action(t-2), then 1-step Smith Predictor using action(t-1)."""
        pred_now: dict[int, float] = {}
        for t_idx, t_obs in obs_temps.items():
            if t_idx in self._prev_obs_temps and t_idx in self._hvac_lag2:
                dt = t_obs - self._prev_obs_temps[t_idx]
                ahu_on, g_air, t_sup, q_rh = self._hvac_lag2[t_idx]
                if not ahu_on:
                    self._drift[t_idx] = 0.72 * self._drift[t_idx] + 0.28 * float(np.clip(dt, -1.2, 1.2))
                else:
                    q_hvac = g_air * (t_sup - t_obs) + q_rh
                    dt_hvac = dt - self._drift[t_idx]
                    if abs(q_hvac) > 1200.0 and abs(dt_hvac) > 0.25 and (q_hvac * dt_hvac) > 0.0:
                        g_obs = float(np.clip(q_hvac / dt_hvac, self.min_g_eff, self.max_g_eff))
                        self._g_eff[t_idx] = 0.85 * self._g_eff[t_idx] + 0.15 * g_obs
                    elif in_occupied_window and self.viol_geff_bump > 1.0:
                        # If zone is persistently outside [comfort_lo, comfort_hi] while actively
                        # being conditioned in the right direction yet barely moving, gently raise G_eff!
                        if t_obs < self.comfort_lo - 0.35 and q_hvac > 1500.0 and dt < 0.18:
                            self._g_eff[t_idx] = min(self.max_g_eff, self._g_eff[t_idx] * self.viol_geff_bump)
                        elif t_obs > self.comfort_hi + 0.35 and q_hvac < -1500.0 and dt > -0.18:
                            self._g_eff[t_idx] = min(self.max_g_eff, self._g_eff[t_idx] * self.viol_geff_bump)
                    dt_pred = q_hvac / self._g_eff[t_idx]
                    drift_obs = float(np.clip(dt - dt_pred, -1.2, 1.2))
                    self._drift[t_idx] = 0.92 * self._drift[t_idx] + 0.08 * drift_obs

            if t_idx in self._hvac_lag1 and self._step > 1:
                ahu_on1, g_air1, t_sup1, q_rh1 = self._hvac_lag1[t_idx]
                g_e = self._g_eff[t_idx]
                t_free1 = t_obs + self._drift[t_idx]
                if not ahu_on1:
                    t_hat = t_free1
                else:
                    t_hat = (g_e * t_free1 + g_air1 * t_sup1 + q_rh1) / (g_e + g_air1)
                pred_now[t_idx] = float(np.clip(t_hat, t_obs - 5.0, t_obs + 5.0))
            else:
                pred_now[t_idx] = t_obs

            self._prev_obs_temps[t_idx] = t_obs
        return pred_now

    def _choose_cooling_sat_and_recirc(
        self,
        t_ret: float,
        oat: float,
        q_cool_zones: np.ndarray,
        z_temps: np.ndarray,
        vav_qmax: np.ndarray,
        need_heat: bool,
    ) -> tuple[float, float]:
        """Exact electrical power minimization over (T_sup, recirc) candidates."""
        t_mix_70 = MAX_RECIRC * t_ret + (1.0 - MAX_RECIRC) * oat

        # Candidate list: (recirc, t_sup_sp)
        candidates: list[tuple[float, float]] = []
        # 1) Standard chiller at 285 K, max recirc (0.7)
        candidates.append((MAX_RECIRC, self.sat_min))
        # 2) Free cooling at 70% recirc (zero chiller) if mixed air is colder than hot zones
        hot_mask = q_cool_zones > 10.0
        min_hot_t = float(np.min(z_temps[hot_mask])) if np.any(hot_mask) else float(np.max(z_temps))
        if t_mix_70 <= min_hot_t - 1.5:
            candidates.append((MAX_RECIRC, self.sat_max))

        if self.use_economizer and oat < t_ret - 0.6:
            # 3) Full OA (recirc=0.0) + chiller at 285 K (if OA > 285 K)
            if oat > self.sat_min + 0.5:
                candidates.append((0.0, self.sat_min))
            # 4) Pure economizer (zero chiller!) at several target supply temps
            if oat <= min_hot_t - 1.2:
                # 100% OA pure free cooling
                candidates.append((0.0, self.sat_max))
                # Blended OA to land near 285 K or 289 K (when OA is very cold)
                for target_mix in (self.sat_min, min_hot_t - 7.0, min_hot_t - 4.0):
                    if oat <= target_mix < t_ret - 0.5:
                        f_oa = (t_ret - target_mix) / max(t_ret - oat, 1e-3)
                        r = float(np.clip(1.0 - f_oa, 0.0, MAX_RECIRC))
                        candidates.append((r, self.sat_max))

        best_pair = (MAX_RECIRC, self.sat_min)
        best_cost_w = float("inf")

        for r, t_sp in candidates:
            t_mix = r * t_ret + (1.0 - r) * oat
            t_sup = min(t_mix, t_sp)
            # Check feasibility: must actually cool every hot zone!
            if t_sup >= min_hot_t - 0.8:
                continue
            # Compute airflow needed per zone under this t_sup
            q_req = np.zeros_like(q_cool_zones)
            if np.any(hot_mask):
                dt_c = np.maximum(z_temps[hot_mask] - t_sup, 0.8)
                q_req[hot_mask] = np.minimum(vav_qmax[hot_mask], q_cool_zones[hot_mask] / (AIR_RHO_CP * dt_c))
            # Check if candidate saturates VAV airflow while failing to deliver needed cooling
            max_frac = float(np.max(q_req / vav_qmax))
            p_st = float(np.clip(MAX_STATIC_PRESSURE_PA * (max_frac ** 2), MIN_STATIC_PRESSURE_PA, MAX_STATIC_PRESSURE_PA))
            sqrt_p = math.sqrt(p_st / MAX_STATIC_PRESSURE_PA)
            dampers = np.clip(q_req / (vav_qmax * sqrt_p), MIN_DAMPER, 1.0)
            flows = dampers * vav_qmax * sqrt_p
            q_tot = min(20.0, float(np.sum(flows)))

            # Penalty if this candidate cannot deliver the requested cooling even at max flow
            delivered = flows[hot_mask] * AIR_RHO_CP * np.maximum(z_temps[hot_mask] - t_sup, 0.0)
            unmet_w = float(np.sum(np.maximum(0.0, q_cool_zones[hot_mask] - delivered)))

            # Exact electrical power (Watts): supply fan + exhaust fan + chiller
            fan_w = (2.0 - r) * q_tot * p_st / FAN_EFF
            chill_w = q_tot * AIR_RHO_CP * max(0.0, t_mix - t_sup) / CHILLER_COP
            # If also heating on same AHU, penalize unnecessarily cold air slightly
            mixed_pen = (0.3 * AIR_RHO_CP * max(0.0, t_mix_70 - t_sup) * 0.2) if need_heat else 0.0
            total_w = fan_w + chill_w + mixed_pen + 5.0 * unmet_w

            if total_w < best_cost_w:
                best_cost_w = total_w
                best_pair = (r, t_sp)

        return best_pair

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        self._step += 1
        hour_f, day_i = self._decode_time(obs)
        is_weekday = day_i < 5
        occ = self._decode_occupancy(obs)

        if day_i != self._cur_day:
            self._cur_day = day_i
            self._max_occ_today = 0.0
        if hour_f < self.morning_start_hour - 0.05:
            self._max_occ_today = 0.0
        if occ > self._max_occ_today:
            self._max_occ_today = occ

        oat = 290.0
        for ahu in self.ahus:
            if ahu["oat_idx"] is not None:
                v = float(obs[ahu["oat_idx"]])
                oat = v if v > 150.0 else (v * 10.0 + 295.0)
                break

        t_water_cur = self.water_temp_active_k
        if self.hws_temp_idx is not None:
            wv = float(obs[self.hws_temp_idx])
            t_water_cur = wv if wv > 200.0 else (wv * 20.0 + 330.0)

        comfort_now = (
            float(obs[self.comfort_now_idx]) > 0.5
            if self.comfort_now_idx is not None
            else (is_weekday and self.morning_start_hour <= hour_f < self.evening_start_hour)
        )

        is_holiday = (
            is_weekday
            and hour_f >= self.holiday_detect_hour
            and hour_f < self.evening_start_hour
            and self._max_occ_today <= 0.0
        )
        is_empty_evening = (
            self.early_evening_shutdown
            and hour_f >= 13.05
            and occ <= 0.0
        )

        hrs_to_open: float | None = None
        if is_weekday and hour_f < self.morning_start_hour:
            hrs_to_open = self.morning_start_hour - hour_f
        elif day_i in (0, 1, 2, 3, 6) and hour_f >= self.evening_start_hour:
            hrs_to_open = (24.0 - hour_f) + self.morning_start_hour

        in_occupied_window = (
            (comfort_now or occ > 0.0)
            and not is_holiday
            and not is_empty_evening
        )
        in_precond_window = (
            not in_occupied_window
            and hrs_to_open is not None
            and hrs_to_open <= self.max_precond_hr
        )
        # Extreme-cold slab protection on nights preceding a workday (e.g., Fairbanks -35C!)
        in_extreme_cold_guard = (
            not in_occupied_window
            and not in_precond_window
            and hrs_to_open is not None
            and oat < self.night_floor_oat_k
        )

        obs_temps: dict[int, float] = {
            t_idx: float(obs[t_idx]) * self.zt_std + self.zt_mean
            for t_idx in self.all_zone_t_idxs
        }
        temps_now = self._update_online_model_and_predict(obs_temps, in_occupied_window)
        self._hvac_lag2 = dict(self._hvac_lag1)

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        for r_idx in self.recirc_indices:
            continuous[r_idx] = 1.0

        if not in_occupied_window and not in_precond_window and not in_extreme_cold_guard:
            self._ahu_mode = [0] * self.n_ahu
            for t_idx in self.all_zone_t_idxs:
                self._hvac_lag1[t_idx] = (False, 0.0, 295.0, 0.0)
            return {"continuous_action": continuous, "discrete_action": discrete}

        # End-of-day coasting taper
        hrs_to_close = max(0.0, self.evening_start_hour - hour_f) if in_occupied_window else 99.0
        eod_hyst_scale = float(np.clip(hrs_to_close / max(self.eod_coast_hr, 0.1), 0.0, 1.0))
        eod_margin_scale = float(np.clip(hrs_to_close / 0.35, 0.50, 1.0))

        eff_margin_lo = self.margin_lo * eod_margin_scale
        eff_margin_hi = self.margin_hi * eod_margin_scale
        eff_hyst_heat = self.hyst_heat * eod_hyst_scale
        eff_hyst_cool = self.hyst_cool * eod_hyst_scale

        # Optional TOU pre-cooling before 12:00 peak
        tou_cool_shift = 0.0
        if self.tou_precool_k > 0.0 and in_occupied_window and oat > 302.0 and 10.5 <= hour_f < 11.95:
            tou_cool_shift = self.tou_precool_k * float(np.clip((hour_f - 10.5) / 1.0, 0.0, 1.0))

        # Pre-conditioning ramp offsets
        preheat_offset = 0.0
        precool_offset = 0.0
        if in_precond_window and hrs_to_open is not None:
            cold_factor = float(np.clip((oat - 230.0) / 50.0, 0.55, 1.0))
            eff_preheat_ramp = self.preheat_ramp_k_per_hr * cold_factor
            preheat_offset = max(0.0, hrs_to_open - self.preheat_lead_pad_hr) * eff_preheat_ramp
            precool_offset = max(0.0, hrs_to_open - self.precool_lead_pad_hr) * self.precool_ramp_k_per_hr

        reheat_entries: list[tuple[int, float, int, float, float, float, float]] = []
        any_heating_needed = False
        need_boiler_precharge = False

        for ahu in self.ahus:
            k = ahu["k"]
            zones = ahu["zones"]
            if not zones:
                continue

            n_z = len(zones)
            z_temps = np.array([temps_now[z["t_idx"]] for z in zones], dtype=np.float64)
            z_drifts = np.array([self._drift[z["t_idx"]] for z in zones], dtype=np.float64)
            z_geffs = np.array([self._g_eff[z["t_idx"]] for z in zones], dtype=np.float64)
            z_free = z_temps + self.drift_weight * z_drifts

            if in_occupied_window:
                z_lo = np.full(n_z, self.comfort_lo, dtype=np.float64)
                z_hi = np.full(n_z, self.comfort_hi, dtype=np.float64)
                tgt_lo = z_lo + eff_margin_lo
                tgt_hi = z_hi - eff_margin_hi - tou_cool_shift
            elif in_precond_window:
                z_lo = np.full(n_z, self.comfort_lo, dtype=np.float64)
                z_hi = np.full(n_z, self.comfort_hi, dtype=np.float64)
                # Arrival buffer absorbs 5x internal gain jump at 06:00
                arr_lo = self.comfort_lo + self.margin_lo + self.precond_heat_extra_k - preheat_offset
                # Also enforce extreme-cold slab floor if active
                if oat < self.night_floor_oat_k:
                    arr_lo = max(arr_lo, self.night_floor_temp_k)
                tgt_lo = np.full(n_z, arr_lo, dtype=np.float64)
                tgt_hi = np.full(
                    n_z,
                    self.comfort_hi - self.margin_hi - self.precond_cool_extra_k + precool_offset,
                    dtype=np.float64,
                )
                if hrs_to_open is not None and hrs_to_open <= self.boiler_precharge_hr:
                    if float(np.min(z_temps)) < self.comfort_lo + 0.5:
                        need_boiler_precharge = True
            else:
                # Extreme-cold slab protection guard (only heats if below night_floor_temp_k!)
                z_lo = np.full(n_z, self.night_floor_temp_k, dtype=np.float64)
                z_hi = np.full(n_z, 310.0, dtype=np.float64)
                tgt_lo = z_lo.copy()
                tgt_hi = z_hi.copy()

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

            vav_qmax = np.array(
                [float(obs[z["flow_idx"]]) if z["flow_idx"] is not None else 2.0 for z in zones],
                dtype=np.float64,
            )
            vav_qmax = np.where(vav_qmax > 0.1, vav_qmax, 2.0)

            t_ret = float(np.mean(z_temps))

            # Precompute cooling thermal power needed per zone (for exact Watts-minimization economizer!)
            q_cool_zones = np.zeros(n_z, dtype=np.float64)
            t_next_des_arr = z_free.copy()
            for j in range(n_z):
                if z_action_type[j] == -1:
                    t_nd = z_free[j] - self.step_damping * max(0.0, z_free[j] - z_target[j])
                    if z_temps[j] > z_hi[j]:
                        t_nd = min(t_nd, z_hi[j] - eff_margin_hi)
                    t_nd = max(t_nd, self.comfort_lo + 0.8)
                    t_next_des_arr[j] = t_nd
                    q_cool_zones[j] = z_geffs[j] * max(0.0, z_free[j] - t_nd)
                elif z_action_type[j] == 1:
                    t_nd = z_free[j] + self.step_damping * max(0.0, z_target[j] - z_free[j])
                    if z_temps[j] < z_lo[j]:
                        t_nd = max(t_nd, z_lo[j] + eff_margin_lo)
                    t_nd = min(t_nd, self.comfort_hi - 0.8)
                    t_next_des_arr[j] = t_nd

            # Choose exact optimal (recirc, T_sup_sp)
            if not need_cool:
                recirc = MAX_RECIRC
                t_sup_sp = self.sat_max  # chiller OFF
            else:
                recirc, t_sup_sp = self._choose_cooling_sat_and_recirc(
                    t_ret, oat, q_cool_zones, z_temps, vav_qmax, need_heat
                )

            t_mix = recirc * t_ret + (1.0 - recirc) * oat
            t_sup_actual = min(t_mix, t_sup_sp)

            # Exact VAV Coil-Saturation Knee using ACTUAL measured boiler temperature t_water_cur!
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
                    q_net = z_geffs[j] * max(0.0, t_next_des_arr[j] - z_free[j])
                    dt_heat = max(t_dis_cap - t_next_des_arr[j], 2.0)
                    q_need = q_net / (AIR_RHO_CP * dt_heat)
                    q_flow_req[j] = min(vav_qmax[j], q_air_knee, q_need)

            # ASHRAE 36 Optimal Fan Law: max damper = 1.0 first, P_static >= 200 Pa!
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
            if tot_flow > 20.0:
                actual_flows *= 20.0 / tot_flow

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
                    q_coil = max(0.0, z_geffs[j] * (t_nd - z_free[j]) + g_air_j * (t_nd - t_sup_actual))
                elif z_action_type[j] == 0:
                    t_no_rh = (z_geffs[j] * z_free[j] + g_air_j * t_sup_actual) / (z_geffs[j] + g_air_j)
                    if t_no_rh < tgt_lo[j] and (oat <= self.hot_no_reheat_oat_k or t_no_rh < self.comfort_lo):
                        q_coil = (z_geffs[j] + g_air_j) * (tgt_lo[j] - t_no_rh)

                max_coil_w = g_air_j * max(0.0, VAV_MAX_DISCHARGE_K - t_sup_actual)
                q_coil = min(q_coil, max_coil_w)

                if rh_idx is not None and q_coil > 10.0:
                    any_heating_needed = True
                    c_w_req = q_coil / water_air_gap
                    reheat_entries.append((rh_idx, c_w_req, z["t_idx"], g_air_j, t_sup_actual, max_coil_w, water_air_gap))
                else:
                    if rh_idx is not None:
                        continuous[rh_idx] = -1.0
                    self._hvac_lag1[z["t_idx"]] = (True, g_air_j, t_sup_actual, 0.0)

        # Building-wide HWS Optimization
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
            if self.water_temp_act_idx is not None:
                continuous[self.water_temp_act_idx] = self._to_norm(
                    self.water_temp_active_k, self.swt_min, self.swt_max
                )
            if self.water_dp_act_idx is not None:
                continuous[self.water_dp_act_idx] = self._to_norm(dp_bar, self.dp_min, self.dp_max)
        elif need_boiler_precharge:
            discrete[self.water_discrete_idx] = 0
            if self.water_temp_act_idx is not None:
                continuous[self.water_temp_act_idx] = self._to_norm(
                    self.water_temp_active_k, self.swt_min, self.swt_max
                )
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
