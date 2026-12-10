"""Physics-optimal HVAC controller v2: exact Backward-Euler inversion + online zone stiffness ID.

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
ECON_K_PER_PA = 3.5 / (0.9 * AIR_RHO_CP)  # ~0.00322 K/Pa
DEFAULT_VAV_KV = 0.108             # m^3/h / sqrt(bar)
WATER_CAP_PER_SQRT_BAR = WATER_RHO_CP * (DEFAULT_VAV_KV / 3600.0)  # 125.4 W/(K*sqrt(bar))


class PhysicsOptimalPolicyV2:
    """First-principles Backward-Euler MPC / Optimal HVAC Controller (v2)."""

    name = "physics_opt_v2"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        # Comfort inner margins inside [294, 297] (K)
        margin_lo: float = 0.18,
        margin_hi: float = 0.18,
        # Pulse-and-coast hysteresis charge band (K) when AHU is ON
        hyst_heat: float = 0.45,
        hyst_cool: float = 0.45,
        # Backward-Euler step damping (0 < alpha <= 1): fraction of gap closed in 1 step
        step_damping: float = 0.72,
        # Initial zone 5-min thermal stiffness G_eff (W/K) before online ID adapts
        init_g_eff: float = 2200.0,
        # Free-drift lookahead weight
        drift_weight: float = 1.0,
        # Pre-conditioning ramp rates (K/hour) before morning_start_hour
        preheat_ramp_k_per_hr: float = 2.0,
        precool_ramp_k_per_hr: float = 3.5,
        preheat_lead_pad_hr: float = 0.25,
        precool_lead_pad_hr: float = 0.17,
        max_precond_hr: float = 5.5,
        # Boiler pre-charge lead before morning_start_hour (hours)
        boiler_precharge_hr: float = 1.5,
        # Holiday detection hour on weekdays if max_occ_today == 0
        holiday_detect_hour: float = 6.58,
        # Early evening shutdown after latest_arrival (13:00) when occ == 0
        early_evening_shutdown: bool = True,
        # Boiler water setpoint when heating (K)
        water_temp_active_k: float = 350.0,
        # Minimum pump differential pressure when heating (bar)
        min_dp_bar: float = 0.05,
        # Use economizer
        use_economizer: bool = True,
        # Cooling supply air temp strategy: 'coldest' (285K, min flow) or 'adaptive'
        cool_sat_margin_k: float = 10.0,
        # Free-cooling threshold: if mixed air <= T_zone - free_cool_min_dt, no chiller needed
        free_cool_min_dt: float = 2.5,
    ) -> None:
        self.meta = building_meta_data
        self.action_spec = action_spec

        self.margin_lo = float(margin_lo)
        self.margin_hi = float(margin_hi)
        self.hyst_heat = float(hyst_heat)
        self.hyst_cool = float(hyst_cool)
        self.step_damping = float(step_damping)
        self.init_g_eff = float(init_g_eff)
        self.drift_weight = float(drift_weight)
        self.preheat_ramp_k_per_hr = float(preheat_ramp_k_per_hr)
        self.precool_ramp_k_per_hr = float(precool_ramp_k_per_hr)
        self.preheat_lead_pad_hr = float(preheat_lead_pad_hr)
        self.precool_lead_pad_hr = float(precool_lead_pad_hr)
        self.max_precond_hr = float(max_precond_hr)
        self.boiler_precharge_hr = float(boiler_precharge_hr)
        self.holiday_detect_hour = float(holiday_detect_hour)
        self.early_evening_shutdown = bool(early_evening_shutdown)
        self.water_temp_active_k = float(water_temp_active_k)
        self.min_dp_bar = float(min_dp_bar)
        self.use_economizer = bool(use_economizer)
        self.cool_sat_margin_k = float(cool_sat_margin_k)
        self.free_cool_min_dt = float(free_cool_min_dt)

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
                lo_idx = self.field_to_idx.get(f"{vav_id}_zone_air_heating_temperature_setpoint_sensor")
                hi_idx = self.field_to_idx.get(f"{vav_id}_zone_air_cooling_temperature_setpoint_sensor")
                flow_idx = self.field_to_idx.get(f"{vav_id}_supply_air_flowrate_setpoint")
                acts = self.zone_action_indices.get(vav_id, {})
                zones.append({
                    "room": room,
                    "vav_id": vav_id,
                    "t_idx": t_idx,
                    "lo_idx": lo_idx,
                    "hi_idx": hi_idx,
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

        # Online per-zone thermal model: G_eff (W/K) and free-drift dT_free (K / 5-min step)
        self._g_eff: dict[int, float] = {t: self.init_g_eff for t in self.all_zone_t_idxs}
        self._drift: dict[int, float] = {t: 0.0 for t in self.all_zone_t_idxs}
        self._prev_temps: dict[int, float] = {}
        # Remember previous step's applied (g_air, t_sup, q_reheat, ahu_on) per zone for online ID
        self._prev_hvac: dict[int, tuple[bool, float, float, float]] = {}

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
        # FIX: use round() instead of floor() so 5.99999998 -> 6 (Sunday), not 5 (Saturday)!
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

    def _update_online_model(self, temps_k: dict[int, float]) -> None:
        """Update per-zone free drift and effective 5-min thermal stiffness G_eff (W/K)."""
        for t_idx, t_cur in temps_k.items():
            if t_idx not in self._prev_temps:
                continue
            dt = t_cur - self._prev_temps[t_idx]
            prev_info = self._prev_hvac.get(t_idx)
            if prev_info is None:
                continue
            ahu_on, g_air, t_sup, q_rh = prev_info
            if not ahu_on:
                # Pure free-floating step -> exact observation of free drift!
                self._drift[t_idx] = 0.70 * self._drift[t_idx] + 0.30 * float(np.clip(dt, -1.5, 1.5))
            else:
                # Active HVAC step -> backward-Euler delivered HVAC power at end-of-step temp t_cur:
                q_hvac = g_air * (t_sup - t_cur) + q_rh
                dt_hvac = dt - self._drift[t_idx]
                # Only update G_eff when signal-to-noise is strong and sign matches physics
                if abs(q_hvac) > 800.0 and abs(dt_hvac) > 0.12 and (q_hvac * dt_hvac) > 0.0:
                    g_obs = float(np.clip(q_hvac / dt_hvac, 450.0, 14000.0))
                    self._g_eff[t_idx] = 0.85 * self._g_eff[t_idx] + 0.15 * g_obs
                # Also gently adapt drift residual using current G_eff
                dt_pred_hvac = q_hvac / self._g_eff[t_idx]
                drift_obs = float(np.clip(dt - dt_pred_hvac, -1.5, 1.5))
                self._drift[t_idx] = 0.90 * self._drift[t_idx] + 0.10 * drift_obs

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

        # Outdoor temperature
        oat = 290.0
        for ahu in self.ahus:
            if ahu["oat_idx"] is not None:
                v = float(obs[ahu["oat_idx"]])
                oat = v if v > 150.0 else (v * 10.0 + 295.0)
                break

        # Current boiler water temperature
        t_water_cur = self.water_temp_active_k
        if self.hws_temp_idx is not None:
            wv = float(obs[self.hws_temp_idx])
            t_water_cur = wv if wv > 200.0 else (wv * 20.0 + 330.0)

        # Decode all zone temperatures & update online physics model
        temps_k: dict[int, float] = {}
        for t_idx in self.all_zone_t_idxs:
            temps_k[t_idx] = float(obs[t_idx]) * self.zt_std + self.zt_mean

        self._update_online_model(temps_k)
        for t_idx, tk in temps_k.items():
            self._prev_temps[t_idx] = tk

        # Schedule & occupancy state machine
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

        # Hours until next weekday morning_start_hour
        hrs_to_open: float | None = None
        if is_weekday and hour_f < self.morning_start_hour:
            hrs_to_open = self.morning_start_hour - hour_f
        elif day_i in (0, 1, 2, 3, 6) and hour_f >= self.evening_start_hour:
            # Sun/Mon/Tue/Wed/Thu evening -> next morning is Mon/Tue/Wed/Thu/Fri!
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

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        for r_idx in self.recirc_indices:
            continuous[r_idx] = 1.0

        if not in_occupied_window and not in_precond_window:
            self._ahu_mode = [0] * self.n_ahu
            for t_idx in self.all_zone_t_idxs:
                self._prev_hvac[t_idx] = (False, 0.0, 295.0, 0.0)
            return {"continuous_action": continuous, "discrete_action": discrete}

        # Pre-conditioning ramp offsets (in deep cold, slower ramp -> starts earlier!)
        preheat_offset = 0.0
        precool_offset = 0.0
        if in_precond_window and hrs_to_open is not None:
            # Cold outside air slows warmup because ventilation loss steals capacity
            cold_factor = float(np.clip((oat - 235.0) / 45.0, 0.45, 1.0))
            eff_preheat_ramp = self.preheat_ramp_k_per_hr * cold_factor
            preheat_offset = max(0.0, hrs_to_open - self.preheat_lead_pad_hr) * eff_preheat_ramp
            precool_offset = max(0.0, hrs_to_open - self.precool_lead_pad_hr) * self.precool_ramp_k_per_hr

        # Collect building-wide reheat requests: (reheat_idx, c_w_req, t_idx, g_air, t_sup, max_coil_w, water_air_gap)
        reheat_entries: list[tuple[int, float, int, float, float, float, float]] = []
        any_heating_needed = False
        need_boiler_precharge = False

        for ahu in self.ahus:
            k = ahu["k"]
            zones = ahu["zones"]
            if not zones:
                continue

            n_z = len(zones)
            z_temps = np.array([temps_k[z["t_idx"]] for z in zones], dtype=np.float64)
            z_drifts = np.array([self._drift[z["t_idx"]] for z in zones], dtype=np.float64)
            z_geffs = np.array([self._g_eff[z["t_idx"]] for z in zones], dtype=np.float64)
            z_free = z_temps + self.drift_weight * z_drifts

            if in_occupied_window:
                z_lo = np.empty(n_z, dtype=np.float64)
                z_hi = np.empty(n_z, dtype=np.float64)
                for j, z in enumerate(zones):
                    lo = float(obs[z["lo_idx"]]) if z["lo_idx"] is not None else self.comfort_lo
                    hi = float(obs[z["hi_idx"]]) if z["hi_idx"] is not None else self.comfort_hi
                    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo or lo < 250.0:
                        lo, hi = self.comfort_lo, self.comfort_hi
                    z_lo[j] = max(lo, self.comfort_lo) if occ > 0.0 else lo
                    z_hi[j] = min(hi, self.comfort_hi) if occ > 0.0 else hi
                tgt_lo = z_lo + self.margin_lo
                tgt_hi = z_hi - self.margin_hi
            else:
                z_lo = np.full(n_z, self.comfort_lo, dtype=np.float64)
                z_hi = np.full(n_z, self.comfort_hi, dtype=np.float64)
                tgt_lo = np.full(n_z, self.comfort_lo + self.margin_lo - preheat_offset, dtype=np.float64)
                tgt_hi = np.full(n_z, self.comfort_hi - self.margin_hi + precool_offset, dtype=np.float64)
                if hrs_to_open is not None and hrs_to_open <= self.boiler_precharge_hr:
                    if float(np.min(z_temps)) < self.comfort_lo + 0.5:
                        need_boiler_precharge = True

            # Check deficits against free-floating prediction z_free and current temp z_temps
            heat_def = np.maximum(tgt_lo - z_temps, tgt_lo - z_free)
            cool_def = np.maximum(z_temps - tgt_hi, z_free - tgt_hi)
            max_heat_def = float(np.max(heat_def))
            max_cool_def = float(np.max(cool_def))

            prev_mode = self._ahu_mode[k]
            h_heat = self.hyst_heat if (in_occupied_window and prev_mode in (1, 2)) else 0.0
            h_cool = self.hyst_cool if (in_occupied_window and prev_mode in (-1, 2)) else 0.0

            need_heat = (max_heat_def + h_heat) > 0.0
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
                    self._prev_hvac[z["t_idx"]] = (False, 0.0, 295.0, 0.0)
                continue

            # AHU ON!
            discrete[ahu["run_idx"]] = 1
            if need_heat and need_cool:
                self._ahu_mode[k] = 2
            elif need_heat:
                self._ahu_mode[k] = 1
            else:
                self._ahu_mode[k] = -1

            # Per-zone target next-step temperature T_tgt (strictly inside [tgt_lo, tgt_hi]!)
            mid = 0.5 * (tgt_lo + tgt_hi)
            charge_lo = np.minimum(tgt_lo + (self.hyst_heat if (in_occupied_window and need_heat) else 0.0), mid)
            charge_hi = np.maximum(tgt_hi - (self.hyst_cool if (in_occupied_window and need_cool) else 0.0), mid)

            # Classify each zone: +1 = heat, -1 = cool, 0 = coast/satisfied
            z_action_type = np.zeros(n_z, dtype=np.int32)
            z_target = z_free.copy()
            for j in range(n_z):
                if need_heat and (z_free[j] < charge_lo[j] or z_temps[j] < tgt_lo[j]):
                    # Only heat if genuinely below charge_lo and NOT hot
                    if z_temps[j] < mid[j] + 0.3:
                        z_action_type[j] = 1
                        z_target[j] = charge_lo[j]
                elif need_cool and (z_free[j] > charge_hi[j] or z_temps[j] > tgt_hi[j]):
                    if z_temps[j] > mid[j] - 0.3:
                        z_action_type[j] = -1
                        z_target[j] = charge_hi[j]

            # Estimate return air temp
            t_ret = float(np.mean(z_temps))
            t_mix_70 = MAX_RECIRC * t_ret + (1.0 - MAX_RECIRC) * oat

            # Choose Supply Air Temperature & Recirculation
            recirc = MAX_RECIRC
            if not need_cool:
                # Pure heating: NEVER run chiller, max recirculation (0.7)
                t_sup_sp = self.sat_max  # 305 K
            else:
                # Cooling or Mixed!
                # First check if mixed air at 70% recirc is ALREADY cold enough for free cooling!
                hot_zones_t = z_temps[z_action_type == -1]
                min_hot_t = float(np.min(hot_zones_t)) if len(hot_zones_t) > 0 else float(np.max(z_temps))
                if t_mix_70 <= min_hot_t - self.free_cool_min_dt:
                    # Cold outside air ALREADY gives free cooling at 70% recirc -> NO CHILLER!
                    recirc = MAX_RECIRC
                    t_sup_sp = self.sat_max  # chiller completely off!
                elif self.use_economizer and oat < t_ret - 0.8:
                    # Economizer opportunity!
                    # If 100% outside air gives >= free_cool_min_dt cooling AND cooling demand is modest,
                    # skip chiller entirely!
                    if oat <= min_hot_t - self.free_cool_min_dt and max_cool_def < 1.2:
                        # Blend OA to land on a nice cool supply temp (e.g. min_hot_t - 6K, floored at oat)
                        desired_mix = max(oat, self.sat_min, min_hot_t - 6.0)
                        f_oa = (t_ret - desired_mix) / max(t_ret - oat, 1e-3)
                        recirc = float(np.clip(1.0 - f_oa, 0.0, MAX_RECIRC))
                        t_sup_sp = self.sat_max  # pure free cooling, zero chiller!
                    else:
                        # Need colder than OA or heavy cooling: full OA (recirc=0) to pre-cool before chiller
                        recirc = 0.0
                        t_sup_sp = self.sat_min
                else:
                    # Hot outside air (Phoenix/Singapore/Atlanta summer):
                    # Max recirculation (70%) + cold supply air (285 K) minimizes airflow, fan & OA load!
                    recirc = MAX_RECIRC
                    t_sup_sp = self.sat_min

                # If mixed heating + cooling on same AHU and chiller is active, don't freeze heating zones
                # unless cooling zone truly needs it
                if need_heat and t_sup_sp < self.sat_max:
                    if t_mix_70 <= min_hot_t - 1.5:
                        t_sup_sp = self.sat_max

            t_mix = recirc * t_ret + (1.0 - recirc) * oat
            t_sup_actual = min(t_mix, t_sup_sp)

            # Exact Backward-Euler inversion for per-zone required airflow Q_i (m^3/s)!
            vav_qmax = np.array(
                [float(obs[z["flow_idx"]]) if z["flow_idx"] is not None else 2.0 for z in zones],
                dtype=np.float64,
            )
            vav_qmax = np.where(vav_qmax > 0.1, vav_qmax, 2.0)

            t_dis_cap = min(VAV_MAX_DISCHARGE_K, max(t_sup_actual, t_water_cur - 1.5))
            q_flow_req = np.zeros(n_z, dtype=np.float64)
            q_net_req = np.zeros(n_z, dtype=np.float64)

            for j in range(n_z):
                if z_action_type[j] == -1:
                    # Cooling: exact backward-Euler conductance G_air* to move step_damping of way to z_target[j]
                    # T_next = (G_eff * T_free + G_air * T_sup) / (G_eff + G_air)
                    t_next_des = z_free[j] - self.step_damping * max(0.0, z_free[j] - z_target[j])
                    # Extra urgency if actually outside comfort band right now
                    if z_temps[j] > z_hi[j]:
                        t_next_des = min(t_next_des, z_hi[j] - self.margin_hi)
                    denom = max(t_next_des - t_sup_actual, 1.0)
                    g_air_req = z_geffs[j] * max(0.0, z_free[j] - t_next_des) / denom
                    q_flow_req[j] = g_air_req / AIR_RHO_CP
                    q_net_req[j] = -z_geffs[j] * max(0.0, z_free[j] - t_next_des)
                elif z_action_type[j] == 1:
                    # Heating: exact backward-Euler net heat Q_net*
                    t_next_des = z_free[j] + self.step_damping * max(0.0, z_target[j] - z_free[j])
                    if z_temps[j] < z_lo[j]:
                        t_next_des = max(t_next_des, z_lo[j] + self.margin_lo)
                    q_net = z_geffs[j] * max(0.0, t_next_des - z_free[j])
                    q_net_req[j] = q_net
                    # Deliver at max discharge temperature T_dis_cap to minimize airflow, fan & cold OA!
                    dt_heat = max(t_dis_cap - t_next_des, 2.0)
                    q_flow_req[j] = q_net / (AIR_RHO_CP * dt_heat)

            # ASHRAE 36 Optimal Fan Law: max damper = 1.0 first, P_static >= 200 Pa!
            max_frac = float(np.max(q_flow_req / vav_qmax)) if n_z > 0 else 0.0
            p_static = float(
                np.clip(
                    MAX_STATIC_PRESSURE_PA * (max_frac ** 2),
                    MIN_STATIC_PRESSURE_PA,
                    MAX_STATIC_PRESSURE_PA,
                )
            )

            # Re-verify economizer breakeven at actual p_static
            if self.use_economizer and need_cool and recirc < MAX_RECIRC:
                if (t_ret - oat) <= p_static * ECON_K_PER_PA:
                    recirc = MAX_RECIRC
                    t_mix = recirc * t_ret + (1.0 - recirc) * oat
                    t_sup_actual = min(t_mix, t_sup_sp)

            sqrt_p = math.sqrt(p_static / MAX_STATIC_PRESSURE_PA)
            dampers = np.clip(q_flow_req / (vav_qmax * sqrt_p), 0.0, 1.0)
            actual_dampers = np.maximum(dampers, MIN_DAMPER)
            actual_flows = actual_dampers * vav_qmax * sqrt_p
            tot_flow = float(np.sum(actual_flows))
            if tot_flow > 20.0:
                actual_flows *= 20.0 / tot_flow

            # Write AHU commands
            continuous[ahu["temp_idx"]] = self._to_norm(t_sup_sp, self.sat_min, self.sat_max)
            if ahu["pressure_idx"] is not None:
                continuous[ahu["pressure_idx"]] = self._to_norm(p_static, self.sp_min, self.sp_max)
            if ahu["recirc_idx"] is not None:
                continuous[ahu["recirc_idx"]] = (
                    1.0 if recirc >= MAX_RECIRC - 1e-4 else float(np.clip(2.0 * recirc - 1.0, -1.0, 1.0))
                )

            # Write VAV dampers & compute exact required reheat coil heat Q_coil (W)
            t_water_eff = max(t_water_cur, self.water_temp_active_k - 5.0)
            water_air_gap = max(t_water_eff - t_sup_actual, 5.0)

            for j, z in enumerate(zones):
                if z["damper_idx"] is not None:
                    continuous[z["damper_idx"]] = float(np.clip(2.0 * dampers[j] - 1.0, -1.0, 1.0))

                g_air_j = AIR_RHO_CP * actual_flows[j]
                rh_idx = z["reheat_idx"]

                # Compute exact backward-Euler reheat needed at actual_flows[j]:
                # G_eff*(T_next - T_free) = G_air*(T_sup - T_next) + Q_coil
                # => Q_coil = G_eff*(T_next - T_free) + G_air*(T_next - T_sup)
                q_coil = 0.0
                if z_action_type[j] == 1:
                    t_next_des = z_free[j] + self.step_damping * max(0.0, z_target[j] - z_free[j])
                    if z_temps[j] < z_lo[j]:
                        t_next_des = max(t_next_des, z_lo[j] + self.margin_lo)
                    q_coil = max(0.0, z_geffs[j] * (t_next_des - z_free[j]) + g_air_j * (t_next_des - t_sup_actual))
                elif z_action_type[j] == 0:
                    # Satisfied zone receiving forced min_damper flow:
                    # Predict where it would land with Q_coil = 0:
                    t_no_rh = (z_geffs[j] * z_free[j] + g_air_j * t_sup_actual) / (z_geffs[j] + g_air_j)
                    # ONLY reheat if cold ventilation air would actually pull it below tgt_lo!
                    if t_no_rh < tgt_lo[j]:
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
                    self._prev_hvac[z["t_idx"]] = (True, g_air_j, t_sup_actual, 0.0)

        # Building-wide HWS Optimization (Minimum Pump dP + Boiler Temp)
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
                self._prev_hvac[t_idx] = (True, g_air_j, t_sup_actual, q_rh_actual)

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
