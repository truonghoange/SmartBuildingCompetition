"""Physics-optimal HVAC controller (v1) derived from exact simulator equations.

Lives exclusively inside temp/. Zero hardcoding of building layouts or weather labels;
adapts automatically to any unseen building via building_meta_data and live observations.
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


class PhysicsOptimalPolicy:
    """First-principles optimal HVAC controller for Smart Buildings."""

    name = "physics_opt_v1"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        # Comfort safety margins inside [lo, hi] (K)
        margin_lo: float = 0.28,
        margin_hi: float = 0.28,
        # Hysteresis / thermal storage charge band (K) when AHU is already ON
        hyst_heat: float = 0.55,
        hyst_cool: float = 0.55,
        # Derivative lookahead weight on 5-min dT
        deriv_lookahead: float = 0.85,
        # Proportional thermal power gain (W per K per zone thermal-mass unit, scaled by floor area)
        heat_gain_w_per_m2_k: float = 95.0,
        cool_gain_w_per_m2_k: float = 95.0,
        # Pre-conditioning ramp slope (K/hour) before morning_start_hour
        preheat_ramp_k_per_hr: float = 3.2,
        precool_ramp_k_per_hr: float = 4.0,
        preheat_lead_pad_hr: float = 0.25,
        precool_lead_pad_hr: float = 0.20,
        max_precond_hr: float = 4.5,
        # Boiler pre-charge lead before morning_start_hour (hours) when cold
        boiler_precharge_hr: float = 1.5,
        # Holiday detection: if weekday and hour >= holiday_detect_hour and max_occ_today == 0
        holiday_detect_hour: float = 6.85,
        # Early evening shutdown: if hour >= 13.0 and occ == 0
        early_evening_shutdown: bool = True,
        # Keep min water temp when heating active (K)
        water_temp_active_k: float = 348.0,
        # Minimum dP when heating (bar)
        min_dp_bar: float = 0.08,
        # Use economizer
        use_economizer: bool = True,
    ) -> None:
        self.meta = building_meta_data
        self.action_spec = action_spec

        self.margin_lo = float(margin_lo)
        self.margin_hi = float(margin_hi)
        self.hyst_heat = float(hyst_heat)
        self.hyst_cool = float(hyst_cool)
        self.deriv_lookahead = float(deriv_lookahead)
        self.heat_gain_w_per_m2_k = float(heat_gain_w_per_m2_k)
        self.cool_gain_w_per_m2_k = float(cool_gain_w_per_m2_k)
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

        # Observation normalizer stats
        obs_norm = building_meta_data.get("observation_normalization_metadata", {})
        zt_stat = obs_norm.get("zone_air_temperature_sensor", {"sample_mean": 295.0, "sample_std": 5.0})
        self.zt_mean = float(zt_stat["sample_mean"])
        self.zt_std = float(zt_stat["sample_std"])

        # Action native bounds
        act_norm = building_meta_data.get("action_normalization_metadata", {})
        self.sat_min, self.sat_max = self._action_bounds(act_norm, "supply_air_temperature_setpoint", 285.0, 305.0)
        self.sp_min, self.sp_max = self._action_bounds(act_norm, "supply_air_static_pressure_setpoint", 0.0, 2000.0)
        self.swt_min, self.swt_max = self._action_bounds(act_norm, "supply_water_temperature_setpoint", 310.0, 350.0)
        self.dp_min, self.dp_max = self._action_bounds(act_norm, "differential_pressure_setpoint", 0.0, 20.0)

        # Global observation indices
        self.hod_sin_idx = self.field_to_idx["hod_sin_000"]
        self.hod_cos_idx = self.field_to_idx["hod_cos_000"]
        self.dow_sin_idx = self.field_to_idx["dow_sin_000"]
        self.dow_cos_idx = self.field_to_idx["dow_cos_000"]
        self.comfort_now_idx = self.field_to_idx.get("comfort_mode_now")
        self.comfort_soon_idx = self.field_to_idx.get("comfort_mode_soon")
        self.num_occ_idx = self.field_to_idx.get("num_occupants")
        self.hws_temp_idx = self.field_to_idx.get("hws_supply_water_temperature_sensor")
        # Check if hws_supply_water_temperature_sensor is normalized or raw
        # (In config.gin, measurement_name is 'supply_water_temperature_sensor', not in map -> raw K)

        # Water action indices
        self.n_ahu = len(self.temp_indices)
        self.water_temp_act_idx = self.water_indices[0] if self.water_indices else None
        self.water_dp_act_idx = self.pressure_indices[-1] if len(self.pressure_indices) > self.n_ahu else None
        self.water_discrete_idx = self.n_discrete - 1

        # Compute approximate zone floor areas (m^2) from zone_map if present
        zone_areas = self._compute_zone_areas(building_meta_data.get("zone_map"))

        # Build AHU -> zone structures
        ahu_assign = building_meta_data["ahu_zone_assignments"]
        ahu_ids = sorted(ahu_assign.keys(), key=self._num_suffix)[: self.n_ahu]
        self.ahus: list[dict[str, Any]] = []
        self.all_zone_temp_idxs: list[int] = []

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
                area_m2 = zone_areas.get(room, 40.0)
                zones.append({
                    "room": room,
                    "vav_id": vav_id,
                    "t_idx": t_idx,
                    "lo_idx": lo_idx,
                    "hi_idx": hi_idx,
                    "flow_idx": flow_idx,
                    "damper_idx": acts.get("supply_air_damper_percentage_command"),
                    "reheat_idx": acts.get("reheat_valve_percentage_command"),
                    "area_m2": area_m2,
                })
                self.all_zone_temp_idxs.append(t_idx)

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
                "t_idxs": np.array([z["t_idx"] for z in zones], dtype=np.int32),
                "areas": np.array([z["area_m2"] for z in zones], dtype=np.float32),
            })

        # Online state
        self._prev_temps: dict[int, float] = {}
        self._ahu_mode: list[int] = [0] * self.n_ahu  # 0=OFF, 1=HEAT, -1=COOL, 2=MIXED
        self._cur_day: int = -1
        self._max_occ_today: float = 0.0
        self._min_occ_seen: float | None = None
        self._step: int = 0
        self._ewma_oat: float | None = None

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

    @staticmethod
    def _compute_zone_areas(zone_map: np.ndarray | None) -> dict[str, float]:
        if zone_map is None:
            return {}
        # Each CV is 20cm x 20cm = 0.04 m^2
        vals, counts = np.unique(zone_map, return_counts=True)
        areas: dict[str, float] = {}
        for v, c in zip(vals, counts):
            s = str(v)
            if s.startswith("room_"):
                areas[s] = max(15.0, float(c) * 0.04)
            elif isinstance(v, (int, np.integer)) and int(v) > 0:
                areas[f"room_{int(v)}"] = max(15.0, float(c) * 0.04)
        return areas

    def _to_norm(self, val: float, vmin: float, vmax: float) -> float:
        if vmax <= vmin:
            return -1.0
        return float(np.clip(2.0 * (val - vmin) / (vmax - vmin) - 1.0, -1.0, 1.0))

    def _decode_time(self, obs: np.ndarray) -> tuple[float, int]:
        ang_h = math.atan2(float(obs[self.hod_sin_idx]), float(obs[self.hod_cos_idx]))
        if ang_h < 0.0:
            ang_h += 2.0 * math.pi
        hour_f = 24.0 * ang_h / (2.0 * math.pi)

        ang_d = math.atan2(float(obs[self.dow_sin_idx]), float(obs[self.dow_cos_idx]))
        if ang_d < 0.0:
            ang_d += 2.0 * math.pi
        day_i = int(math.floor(7.0 * ang_d / (2.0 * math.pi))) % 7
        return hour_f, day_i

    def _decode_occupancy(self, obs: np.ndarray) -> float:
        if self.num_occ_idx is None:
            return 1.0
        raw = float(obs[self.num_occ_idx])
        # Track minimum observed value (corresponds to 0 occupants, works regardless of normalization constant!)
        if self._min_occ_seen is None or raw < self._min_occ_seen:
            self._min_occ_seen = raw
        # When occupancy_normalization_constant == 0.0, raw IS exact occupant count (0.0 when empty).
        # Even if normalized with c > 0, (0 - c)/(c+1) == min_occ_seen and 1 occupant adds 1/(c+1) >= 0.005.
        if abs(raw) < 1e-4:
            return 0.0
        if self._min_occ_seen is not None and (raw - self._min_occ_seen) < 1e-4 and raw <= 0.0:
            return 0.0
        return max(0.0, raw - min(0.0, self._min_occ_seen))

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        self._step += 1
        hour_f, day_i = self._decode_time(obs)
        is_weekday = day_i < 5
        occ = self._decode_occupancy(obs)

        # Reset daily occupancy tracker at day change or early morning (before 05:30)
        if day_i != self._cur_day:
            self._cur_day = day_i
            self._max_occ_today = 0.0
        if hour_f < self.morning_start_hour - 0.1:
            self._max_occ_today = 0.0
        if occ > self._max_occ_today:
            self._max_occ_today = occ

        # Decode outdoor temperature (check if raw K vs normalized)
        oat = 290.0
        for ahu in self.ahus:
            if ahu["oat_idx"] is not None:
                v = float(obs[ahu["oat_idx"]])
                # Raw Kelvin is > 150; normalized is ~[-6, 6]
                oat = v if v > 150.0 else (v * 10.0 + 295.0)
                break
        if self._ewma_oat is None:
            self._ewma_oat = oat
        else:
            self._ewma_oat = 0.99 * self._ewma_oat + 0.01 * oat

        # Decode current boiler water temperature
        t_water_cur = self.water_temp_active_k
        if self.hws_temp_idx is not None:
            wv = float(obs[self.hws_temp_idx])
            t_water_cur = wv if wv > 200.0 else (wv * 20.0 + 330.0)

        # Decode all zone temperatures and 5-min derivatives
        temps_k: dict[int, float] = {}
        dtemps_k: dict[int, float] = {}
        for t_idx in self.all_zone_temp_idxs:
            tk = float(obs[t_idx]) * self.zt_std + self.zt_mean
            prev = self._prev_temps.get(t_idx, tk)
            dtk = float(np.clip(tk - prev, -2.5, 2.5))
            temps_k[t_idx] = tk
            dtemps_k[t_idx] = dtk
            self._prev_temps[t_idx] = tk

        # Determine operating regime:
        # 1) OCCUPIED_WINDOW: weekday, morning_start <= hour < evening_start,
        #    NOT detected holiday, NOT post-13:00 empty building
        # 2) PRECOND_WINDOW: weekday morning before morning_start (within max_precond_hr)
        # 3) SHUTDOWN: everything else (nights, weekends, holidays, empty evening)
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

        # Compute hours until next morning_start_hour on a weekday
        hrs_to_open: float | None = None
        if is_weekday and hour_f < self.morning_start_hour:
            hrs_to_open = self.morning_start_hour - hour_f
        elif day_i in (0, 1, 2, 3, 6) and hour_f >= self.evening_start_hour:
            # Next day is a weekday (Mon-Fri): Sunday night -> Monday morning, Mon-Thu night -> Tue-Fri morning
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

        # Initialize all-OFF action
        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        for r_idx in self.recirc_indices:
            continuous[r_idx] = 1.0  # default max recirc

        if not in_occupied_window and not in_precond_window:
            self._ahu_mode = [0] * self.n_ahu
            return {"continuous_action": continuous, "discrete_action": discrete}

        # Track per-zone reheat requirements across all AHUs for building-wide HWS optimization
        reheat_requests: list[tuple[int, float]] = []  # (reheat_act_idx, C_w_req W/K)
        any_heating_needed = False
        need_boiler_precharge = False

        # Compute pre-conditioning ramp offset if in precond window
        preheat_offset = 0.0
        precool_offset = 0.0
        if in_precond_window and hrs_to_open is not None:
            preheat_offset = max(0.0, (hrs_to_open - self.preheat_lead_pad_hr)) * self.preheat_ramp_k_per_hr
            precool_offset = max(0.0, (hrs_to_open - self.precool_lead_pad_hr)) * self.precool_ramp_k_per_hr

        for ahu in self.ahus:
            k = ahu["k"]
            zones = ahu["zones"]
            if not zones:
                continue

            # Gather zone temperatures, predicted temps, and active bands
            z_temps = np.array([temps_k[z["t_idx"]] for z in zones], dtype=np.float64)
            z_dtemps = np.array([dtemps_k[z["t_idx"]] for z in zones], dtype=np.float64)
            z_pred = z_temps + self.deriv_lookahead * z_dtemps
            z_areas = ahu["areas"].astype(np.float64)

            if in_occupied_window:
                # Read per-zone setpoint sensors (fallback to comfort_window)
                z_lo = np.empty(len(zones), dtype=np.float64)
                z_hi = np.empty(len(zones), dtype=np.float64)
                for j, z in enumerate(zones):
                    lo = float(obs[z["lo_idx"]]) if z["lo_idx"] is not None else self.comfort_lo
                    hi = float(obs[z["hi_idx"]]) if z["hi_idx"] is not None else self.comfort_hi
                    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo or lo < 250.0:
                        lo, hi = self.comfort_lo, self.comfort_hi
                    # If comfort_now is true (or occ > 0), always enforce comfort band
                    z_lo[j] = max(lo, self.comfort_lo) if occ > 0.0 else lo
                    z_hi[j] = min(hi, self.comfort_hi) if occ > 0.0 else hi
                tgt_lo = z_lo + self.margin_lo
                tgt_hi = z_hi - self.margin_hi
            else:
                # Pre-conditioning ramp target
                tgt_lo = np.full(len(zones), self.comfort_lo + self.margin_lo - preheat_offset, dtype=np.float64)
                tgt_hi = np.full(len(zones), self.comfort_hi - self.margin_hi + precool_offset, dtype=np.float64)
                # Check if boiler should pre-charge ahead of morning heating
                if hrs_to_open is not None and hrs_to_open <= self.boiler_precharge_hr:
                    if np.min(z_temps) < self.comfort_lo + 0.5:
                        need_boiler_precharge = True

            # Check heating and cooling deficits
            # Use max(actual deficit, predicted deficit) so we never miss a fast drift OR an already-cold zone
            heat_def = np.maximum(tgt_lo - z_temps, tgt_lo - z_pred)
            cool_def = np.maximum(z_temps - tgt_hi, z_pred - tgt_hi)

            max_heat_def = float(np.max(heat_def))
            max_cool_def = float(np.max(cool_def))

            prev_mode = self._ahu_mode[k]

            # Hysteresis logic (during occupied window; during precond no hysteresis needed)
            if in_occupied_window:
                h_heat = self.hyst_heat if prev_mode in (1, 2) else 0.0
                h_cool = self.hyst_cool if prev_mode in (-1, 2) else 0.0
            else:
                h_heat = 0.0
                h_cool = 0.0

            need_heat = (max_heat_def + h_heat) > 0.0
            need_cool = (max_cool_def + h_cool) > 0.0

            # If in hysteresis band only (actually inside tgt_lo..tgt_hi), avoid triggering opposite mode
            if need_heat and need_cool:
                if max_heat_def <= 0.0:
                    need_heat = False
                if max_cool_def <= 0.0:
                    need_cool = False

            if not need_heat and not need_cool:
                # AHU OFF! Zero fan, zero ventilation loss, zero chiller!
                self._ahu_mode[k] = 0
                discrete[ahu["run_idx"]] = 0
                continuous[ahu["temp_idx"]] = 1.0  # warm/no chill
                if ahu["pressure_idx"] is not None:
                    continuous[ahu["pressure_idx"]] = -1.0
                if ahu["recirc_idx"] is not None:
                    continuous[ahu["recirc_idx"]] = 1.0
                for z in zones:
                    if z["damper_idx"] is not None:
                        continuous[z["damper_idx"]] = -1.0
                    if z["reheat_idx"] is not None:
                        continuous[z["reheat_idx"]] = -1.0
                continue

            # AHU is ON!
            discrete[ahu["run_idx"]] = 1
            if need_heat and need_cool:
                self._ahu_mode[k] = 2
            elif need_heat:
                self._ahu_mode[k] = 1
            else:
                self._ahu_mode[k] = -1

            # Compute desired thermal power per zone (W): positive = heat, negative = cool
            # Target slightly deeper into band when hysteresis is active so pulse charges cleanly
            eff_tgt_lo = tgt_lo + (self.hyst_heat if (in_occupied_window and need_heat) else 0.0)
            eff_tgt_hi = tgt_hi - (self.hyst_cool if (in_occupied_window and need_cool) else 0.0)
            # Ensure eff_tgt_lo <= eff_tgt_hi
            mid = 0.5 * (tgt_lo + tgt_hi)
            eff_tgt_lo = np.minimum(eff_tgt_lo, mid)
            eff_tgt_hi = np.maximum(eff_tgt_hi, mid)

            q_req = np.zeros(len(zones), dtype=np.float64)
            for j in range(len(zones)):
                # Only actively heat/cool zones that need it (with smooth margin)
                e_heat = max(0.0, eff_tgt_lo[j] - z_temps[j], tgt_lo[j] - z_pred[j])
                e_cool = max(0.0, z_temps[j] - eff_tgt_hi[j], z_pred[j] - tgt_hi[j])
                if need_heat and e_heat > 0.0 and e_heat >= e_cool:
                    # Extra urgency if actually near or below comfort_lo
                    urg = 1.0 + 1.5 * max(0.0, (self.comfort_lo + 0.15) - z_temps[j])
                    q_req[j] = e_heat * self.heat_gain_w_per_m2_k * z_areas[j] * urg
                elif need_cool and e_cool > 0.0:
                    urg = 1.0 + 1.5 * max(0.0, z_temps[j] - (self.comfort_hi - 0.15))
                    q_req[j] = -e_cool * self.cool_gain_w_per_m2_k * z_areas[j] * urg

            # Estimate return air temp (approx average of zones weighted by demand)
            weights = np.abs(q_req) + 50.0
            t_ret = float(np.sum(weights * z_temps) / np.sum(weights))

            # Choose Supply Air Temperature & Recirculation
            if not need_cool:
                # Pure heating: NEVER run chiller, maximize recirculation (0.7)
                recirc = MAX_RECIRC
                t_mix = recirc * t_ret + (1.0 - recirc) * oat
                t_sup_sp = self.sat_max  # 305 K -> chiller off
                t_sup_actual = min(t_mix, t_sup_sp)
            else:
                # Cooling (or mixed): prefer coldest supply air (285 K) to minimize airflow & fan power!
                # Check if free cooling via economizer is available and economical.
                t_sup_sp = self.sat_min  # 285 K
                recirc = MAX_RECIRC

                # If any zone is close to heating setpoint and we're cooling mildly, raise T_sup slightly
                min_z_t = float(np.min(z_temps))
                if not need_heat and min_z_t < self.comfort_lo + 0.6 and max_cool_def < 0.8:
                    # Gentle supply air so satisfied cold zone at 10% damper isn't overcooled
                    t_sup_sp = min(self.sat_max, max(self.sat_min, min_z_t - 4.0))

                if self.use_economizer and oat < t_ret - 0.8:
                    # Estimate tentative pressure at 200 Pa (economizer breakeven is only ~0.64 K!)
                    # Can we achieve target or cooler air using outside air?
                    # If oat <= t_sup_sp: blend to land right on t_sup_sp (zero chiller!)
                    if oat <= t_sup_sp:
                        f_out = (t_ret - t_sup_sp) / max(t_ret - oat, 1e-3)
                        recirc = float(np.clip(1.0 - f_out, 0.0, MAX_RECIRC))
                    else:
                        # oat > t_sup_sp (e.g., oat=290 K, t_ret=296 K, t_sup_sp=285 K)
                        # Full outside air gives T_mix = oat (free cooling from t_ret down to oat!)
                        # Compare: 100% OA with NO chiller (T_sup = oat) vs 70% recirc with chiller!
                        # Actually if oat <= t_ret - 3.0, 100% OA gives >= 3K delta-T for ZERO chiller!
                        recirc = 0.0
                        if (t_ret - oat) >= 4.0 and max_cool_def < 1.0:
                            # Pure economizer without running chiller!
                            t_sup_sp = min(self.sat_max, oat)

                t_mix = recirc * t_ret + (1.0 - recirc) * oat
                t_sup_actual = min(t_mix, t_sup_sp)

            # Compute required airflow Q_i (m^3/s) per zone
            vav_qmax = np.array(
                [
                    float(obs[z["flow_idx"]]) if z["flow_idx"] is not None else 2.0
                    for z in zones
                ],
                dtype=np.float64,
            )
            vav_qmax = np.where(vav_qmax > 0.1, vav_qmax, 2.0)

            # Effective max discharge temp achievable by VAV reheat coil
            t_dis_cap = min(VAV_MAX_DISCHARGE_K, max(t_sup_actual, t_water_cur - 2.0))
            q_flow_req = np.zeros(len(zones), dtype=np.float64)
            for j in range(len(zones)):
                if q_req[j] > 0.0:
                    # Heating: deliver at maximum discharge temp to minimize airflow & fan & OA loss!
                    dt_avail = max(t_dis_cap - z_temps[j], 2.0)
                    q_flow_req[j] = q_req[j] / (AIR_RHO_CP * dt_avail)
                elif q_req[j] < 0.0:
                    # Cooling
                    dt_avail = max(z_temps[j] - t_sup_actual, 1.5)
                    q_flow_req[j] = (-q_req[j]) / (AIR_RHO_CP * dt_avail)

            # ASHRAE 36 Optimal Fan Law: max damper = 1.0 FIRST, minimum P_static >= 200 Pa!
            max_frac = float(np.max(q_flow_req / vav_qmax)) if len(zones) > 0 else 0.0
            p_static = float(
                np.clip(
                    MAX_STATIC_PRESSURE_PA * (max_frac ** 2),
                    MIN_STATIC_PRESSURE_PA,
                    MAX_STATIC_PRESSURE_PA,
                )
            )

            # Re-check economizer breakeven at actual p_static (if p_static is high, exhaust fan costs more)
            if self.use_economizer and need_cool and recirc < MAX_RECIRC:
                breakeven_k = p_static * ECON_K_PER_PA
                if (t_ret - oat) <= breakeven_k:
                    recirc = MAX_RECIRC
                    t_mix = recirc * t_ret + (1.0 - recirc) * oat
                    t_sup_actual = min(t_mix, t_sup_sp)

            # Actual VAV max flow at p_static and per-zone dampers
            sqrt_p = math.sqrt(p_static / MAX_STATIC_PRESSURE_PA)
            dampers = np.clip(q_flow_req / (vav_qmax * sqrt_p), 0.0, 1.0)
            actual_dampers = np.maximum(dampers, MIN_DAMPER)
            actual_flows = actual_dampers * vav_qmax * sqrt_p
            # Account for AHU max_air_flow_rate (~20 m^3/s) cap
            tot_flow = float(np.sum(actual_flows))
            if tot_flow > 20.0:
                actual_flows *= 20.0 / tot_flow

            # Write AHU commands
            continuous[ahu["temp_idx"]] = self._to_norm(t_sup_sp, self.sat_min, self.sat_max)
            if ahu["pressure_idx"] is not None:
                continuous[ahu["pressure_idx"]] = self._to_norm(p_static, self.sp_min, self.sp_max)
            if ahu["recirc_idx"] is not None:
                # Note: simulator clamps recirculation at 0.7; normalized 1.0 -> 1.0 -> clamped to 0.7
                # For recirc < 0.7, normalized = 2 * recirc - 1
                continuous[ahu["recirc_idx"]] = 1.0 if recirc >= MAX_RECIRC - 1e-4 else float(np.clip(2.0 * recirc - 1.0, -1.0, 1.0))

            # Write VAV dampers & compute exact required reheat coil capacity C_w_req (W/K)
            t_water_eff = max(t_water_cur, self.water_temp_active_k - 5.0)
            water_air_gap = max(t_water_eff - t_sup_actual, 5.0)
            for j, z in enumerate(zones):
                if z["damper_idx"] is not None:
                    continuous[z["damper_idx"]] = float(np.clip(2.0 * dampers[j] - 1.0, -1.0, 1.0))

                rh_idx = z["reheat_idx"]
                if rh_idx is None:
                    continue

                # Air-stream heat already delivered by supply air
                q_air = AIR_RHO_CP * actual_flows[j] * (t_sup_actual - z_temps[j])

                # Required coil heat:
                # 1) If zone wants heating (q_req > 0): deliver q_req - q_air
                # 2) If zone is satisfied (q_req == 0) BUT cold supply air would push it below tgt_lo:
                #    temper just enough to prevent dropping below comfort_lo + margin_lo!
                q_coil = 0.0
                if q_req[j] > 0.0:
                    q_coil = max(0.0, q_req[j] - q_air)
                elif q_req[j] == 0.0 and q_air < 0.0 and z_temps[j] < (tgt_lo[j] + 0.35):
                    # Zone is near lower comfort edge; offset cold ventilation air
                    blend = float(np.clip((tgt_lo[j] + 0.35 - z_temps[j]) / 0.35, 0.0, 1.0))
                    q_coil = (-q_air) * blend

                # Clamp coil heat to physical VAV discharge-temp limit
                max_coil_w = AIR_RHO_CP * actual_flows[j] * max(0.0, VAV_MAX_DISCHARGE_K - t_sup_actual)
                q_coil = min(q_coil, max_coil_w)

                if q_coil > 5.0:
                    any_heating_needed = True
                    c_w_req = q_coil / water_air_gap
                    reheat_requests.append((rh_idx, c_w_req))
                else:
                    continuous[rh_idx] = -1.0

        # Optimal Building-Wide Hot Water System Control (Pump dP Reset + Boiler Temp)
        if any_heating_needed and reheat_requests:
            max_cw = max(cw for _, cw in reheat_requests)
            # Open largest reheat valve to 1.0 first, set minimum dP needed!
            dp_bar = float(
                np.clip(
                    (max_cw / WATER_CAP_PER_SQRT_BAR) ** 2,
                    self.min_dp_bar,
                    self.dp_max,
                )
            )
            cw_full = WATER_CAP_PER_SQRT_BAR * math.sqrt(dp_bar)
            for rh_idx, c_w_req in reheat_requests:
                valve = float(np.clip(c_w_req / max(cw_full, 1e-6), 0.0, 1.0))
                continuous[rh_idx] = float(np.clip(2.0 * valve - 1.0, -1.0, 1.0))

            discrete[self.water_discrete_idx] = 1
            if self.water_temp_act_idx is not None:
                continuous[self.water_temp_act_idx] = self._to_norm(
                    self.water_temp_active_k, self.swt_min, self.swt_max
                )
            if self.water_dp_act_idx is not None:
                continuous[self.water_dp_act_idx] = self._to_norm(dp_bar, self.dp_min, self.dp_max)
        elif need_boiler_precharge:
            # Pre-heat boiler tank BEFORE opening valves (pump OFF -> 0 pump power!)
            discrete[self.water_discrete_idx] = 0
            if self.water_temp_act_idx is not None:
                continuous[self.water_temp_act_idx] = self._to_norm(
                    self.water_temp_active_k, self.swt_min, self.swt_max
                )
            if self.water_dp_act_idx is not None:
                continuous[self.water_dp_act_idx] = -1.0
        else:
            # No heating needed -> HWS OFF, water setpoint min (no burner firing)
            discrete[self.water_discrete_idx] = 0
            if self.water_temp_act_idx is not None:
                continuous[self.water_temp_act_idx] = -1.0
            if self.water_dp_act_idx is not None:
                continuous[self.water_dp_act_idx] = -1.0

        return {
            "continuous_action": continuous,
            "discrete_action": discrete,
        }
