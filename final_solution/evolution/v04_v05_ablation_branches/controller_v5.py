"""Physics-optimal HVAC controller v5:
Built directly on v3's rock-solid delay-aligned drift + Smith Predictor + Coil-Knee architecture,
adding clean, decoupled, non-oscillatory upgrades:
1. Bounded per-zone comfort-violation integrator I_viol (eliminates steady-state droop on huge
   corner rooms like room_25 in Fairbanks/Phoenix while decaying smoothly in-band -> zero oscillation!)
2. End-of-day coasting (taper hysteresis/margin in final 75 min before 19:00) + free boiler tank discharge
3. Expanded pure economizer free cooling (free_cool_min_dt = 1.2 K)
4. Smarter pre-conditioning ramp + morning 06:00 arrival buffer for 5x internal gain jump
5. Tighter optimal band-edge riding + faster holiday detection (06:25)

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
MAX_WATER_CAP_PER_VAV = WATER_CAP_PER_SQRT_BAR * math.sqrt(20.0)   # 560.8 W/K at dP=20 bar


class PhysicsOptimalPolicyV5:
    """Rock-solid Smith-Predictor + Coil-Knee + Violation-Integrator Optimal HVAC Controller (v5)."""

    name = "physics_opt_v5"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        # Comfort safety margins inside [294, 297] (K)
        margin_lo: float = 0.12,
        margin_hi: float = 0.10,
        # Hysteresis / deadband thermal storage charge band (K) when AHU is ON
        hyst_heat: float = 0.30,
        hyst_cool: float = 0.25,
        # Backward-Euler step damping (0 < alpha <= 1)
        step_damping: float = 0.78,
        # Online G_eff initialization & safe bounds (W/K)
        init_g_eff: float = 2000.0,
        min_g_eff: float = 650.0,
        max_g_eff: float = 8500.0,
        # Free-drift lookahead weight
        drift_weight: float = 1.0,
        # Bounded comfort-violation integrator (fixes steady-state droop on huge corner rooms!)
        ki_viol_heat: float = 0.65,
        ki_viol_cool: float = 0.45,
        viol_int_max: float = 8.0,
        viol_decay_inband: float = 0.88,
        # Pre-conditioning ramp rates (K/hour) before morning_start_hour
        preheat_ramp_k_per_hr: float = 4.6,
        precool_ramp_k_per_hr: float = 4.5,
        preheat_lead_pad_hr: float = 0.25,
        precool_lead_pad_hr: float = 0.25,
        max_precond_hr: float = 3.5,
        # Morning arrival buffer right before 06:00 (absorbs 5x internal gain jump at 06:00:00)
        precond_heat_extra_k: float = 0.15,
        precond_cool_extra_k: float = 0.32,
        # Boiler pre-charge lead before morning_start_hour (hours)
        boiler_precharge_hr: float = 1.35,
        # End-of-day coasting & free boiler tank discharge
        eod_coast_hr: float = 1.25,
        boiler_discharge_hr: float = 0.75,
        boiler_discharge_floor_k: float = 330.0,
        # Holiday detection & early evening shutdown
        holiday_detect_hour: float = 6.42,
        early_evening_shutdown: bool = True,
        # Active boiler water temperature setpoint (K)
        water_temp_active_k: float = 350.0,
        min_dp_bar: float = 0.05,
        # Coil-knee airflow safety factor
        coil_knee_frac: float = 0.97,
        # Economizer
        use_economizer: bool = True,
        free_cool_min_dt: float = 1.2,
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
        self.drift_weight = float(drift_weight)
        self.ki_viol_heat = float(ki_viol_heat)
        self.ki_viol_cool = float(ki_viol_cool)
        self.viol_int_max = float(viol_int_max)
        self.viol_decay_inband = float(viol_decay_inband)
        self.preheat_ramp_k_per_hr = float(preheat_ramp_k_per_hr)
        self.precool_ramp_k_per_hr = float(precool_ramp_k_per_hr)
        self.preheat_lead_pad_hr = float(preheat_lead_pad_hr)
        self.precool_lead_pad_hr = float(precool_lead_pad_hr)
        self.max_precond_hr = float(max_precond_hr)
        self.precond_heat_extra_k = float(precond_heat_extra_k)
        self.precond_cool_extra_k = float(precond_cool_extra_k)
        self.boiler_precharge_hr = float(boiler_precharge_hr)
        self.eod_coast_hr = float(eod_coast_hr)
        self.boiler_discharge_hr = float(boiler_discharge_hr)
        self.boiler_discharge_floor_k = float(boiler_discharge_floor_k)
        self.holiday_detect_hour = float(holiday_detect_hour)
        self.early_evening_shutdown = bool(early_evening_shutdown)
        self.water_temp_active_k = float(water_temp_active_k)
        self.min_dp_bar = float(min_dp_bar)
        self.coil_knee_frac = float(coil_knee_frac)
        self.use_economizer = bool(use_economizer)
        self.free_cool_min_dt = float(free_cool_min_dt)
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

        # v3's rock-solid online model: G_eff (W/K) + free-drift dT_free (K/step)
        self._g_eff: dict[int, float] = {t: self.init_g_eff for t in self.all_zone_t_idxs}
        self._drift: dict[int, float] = {t: 0.0 for t in self.all_zone_t_idxs}
        # Clean bounded comfort-violation integrator per zone (+ = needs more heat, - = needs more cool)
        self._viol_int: dict[int, float] = {t: 0.0 for t in self.all_zone_t_idxs}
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

    def _update_online_model_and_predict(self, obs_temps: dict[int, float]) -> dict[int, float]:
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

        obs_temps: dict[int, float] = {
            t_idx: float(obs[t_idx]) * self.zt_std + self.zt_mean
            for t_idx in self.all_zone_t_idxs
        }
        temps_now = self._update_online_model_and_predict(obs_temps)
        self._hvac_lag2 = dict(self._hvac_lag1)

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

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        for r_idx in self.recirc_indices:
            continuous[r_idx] = 1.0

        if not in_occupied_window and not in_precond_window:
            self._ahu_mode = [0] * self.n_ahu
            for t_idx in self.all_zone_t_idxs:
                self._hvac_lag1[t_idx] = (False, 0.0, 295.0, 0.0)
                self._viol_int[t_idx] = 0.0
            return {"continuous_action": continuous, "discrete_action": discrete}

        # End-of-day coasting taper
        hrs_to_close = max(0.0, self.evening_start_hour - hour_f) if in_occupied_window else 99.0
        eod_hyst_scale = float(np.clip(hrs_to_close / max(self.eod_coast_hr, 0.1), 0.0, 1.0))
        eod_margin_scale = float(np.clip(hrs_to_close / 0.35, 0.45, 1.0))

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

        # Free boiler tank discharge in final minutes before 19:00
        allow_boiler_discharge = (
            in_occupied_window
            and hrs_to_close <= self.boiler_discharge_hr
            and t_water_cur > self.boiler_discharge_floor_k
        )
        t_water_cmd = self.swt_min if allow_boiler_discharge else self.water_temp_active_k
        t_water_eff = max(t_water_cur, (self.water_temp_active_k - 4.0) if not allow_boiler_discharge else t_water_cur)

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
            else:
                z_lo = np.full(n_z, self.comfort_lo, dtype=np.float64)
                z_hi = np.full(n_z, self.comfort_hi, dtype=np.float64)
                tgt_lo = np.full(
                    n_z,
                    self.comfort_lo + self.margin_lo + self.precond_heat_extra_k - preheat_offset,
                    dtype=np.float64,
                )
                tgt_hi = np.full(
                    n_z,
                    self.comfort_hi - self.margin_hi - self.precond_cool_extra_k + precool_offset,
                    dtype=np.float64,
                )
                if hrs_to_open is not None and hrs_to_open <= self.boiler_precharge_hr:
                    if float(np.min(z_temps)) < self.comfort_lo + 0.5:
                        need_boiler_precharge = True

            # Update clean per-zone comfort-violation integrator (uses actual observed temps!)
            for j, z in enumerate(zones):
                tid = z["t_idx"]
                t_real = obs_temps[tid]
                if in_occupied_window:
                    if t_real < z_lo[j] + 0.05:
                        self._viol_int[tid] = min(
                            self.viol_int_max,
                            max(0.0, self._viol_int[tid]) + self.ki_viol_heat * (z_lo[j] + 0.05 - t_real),
                        )
                    elif t_real > z_hi[j] - 0.05:
                        self._viol_int[tid] = max(
                            -self.viol_int_max,
                            min(0.0, self._viol_int[tid]) - self.ki_viol_cool * (t_real - (z_hi[j] - 0.05)),
                        )
                    else:
                        self._viol_int[tid] *= self.viol_decay_inband
                else:
                    # During precond, clear opposite-sign integrator and keep gentle
                    self._viol_int[tid] *= 0.80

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

            t_ret = float(np.mean(z_temps))
            t_mix_70 = MAX_RECIRC * t_ret + (1.0 - MAX_RECIRC) * oat

            # Supply Air Temp & Expanded Pure Economizer
            recirc = MAX_RECIRC
            if not need_cool:
                t_sup_sp = self.sat_max
            else:
                hot_zones_t = z_temps[z_action_type == -1]
                min_hot_t = float(np.min(hot_zones_t)) if len(hot_zones_t) > 0 else float(np.max(z_temps))
                if t_mix_70 <= min_hot_t - self.free_cool_min_dt:
                    recirc = MAX_RECIRC
                    t_sup_sp = self.sat_max  # free cooling at 70% recirc -> zero chiller!
                elif self.use_economizer and oat < t_ret - 0.8:
                    if oat <= min_hot_t - self.free_cool_min_dt and max_cool_def < 1.2:
                        desired_mix = max(oat, self.sat_min, min_hot_t - 5.5)
                        f_oa = (t_ret - desired_mix) / max(t_ret - oat, 1e-3)
                        recirc = float(np.clip(1.0 - f_oa, 0.0, MAX_RECIRC))
                        t_sup_sp = self.sat_max  # pure economizer -> zero chiller!
                    else:
                        recirc = 0.0
                        t_sup_sp = self.sat_min
                else:
                    recirc = MAX_RECIRC
                    t_sup_sp = self.sat_min

                if need_heat and t_sup_sp < self.sat_max and t_mix_70 <= min_hot_t - 1.2:
                    t_sup_sp = self.sat_max

            t_mix = recirc * t_ret + (1.0 - recirc) * oat
            t_sup_actual = min(t_mix, t_sup_sp)

            # Exact VAV Coil-Saturation Knee for heating
            if t_sup_actual < VAV_MAX_DISCHARGE_K - 1.0 and t_water_eff > t_sup_actual + 1.0:
                c_air_knee = MAX_WATER_CAP_PER_VAV * (t_water_eff - t_sup_actual) / (VAV_MAX_DISCHARGE_K - t_sup_actual)
                q_air_knee = self.coil_knee_frac * (c_air_knee / AIR_RHO_CP)
            else:
                q_air_knee = 2.0

            vav_qmax = np.array(
                [float(obs[z["flow_idx"]]) if z["flow_idx"] is not None else 2.0 for z in zones],
                dtype=np.float64,
            )
            vav_qmax = np.where(vav_qmax > 0.1, vav_qmax, 2.0)

            t_dis_cap = min(VAV_MAX_DISCHARGE_K, max(t_sup_actual, t_water_cur - 1.0))
            q_flow_req = np.zeros(n_z, dtype=np.float64)
            q_heat_targets = np.zeros(n_z, dtype=np.float64)

            for j, z in enumerate(zones):
                vi = self._viol_int[z["t_idx"]]
                if z_action_type[j] == -1:
                    t_next_des = z_free[j] - self.step_damping * max(0.0, z_free[j] - z_target[j])
                    if z_temps[j] > z_hi[j]:
                        t_next_des = min(t_next_des, z_hi[j] - eff_margin_hi)
                    t_next_des = max(t_next_des, self.comfort_lo + 0.8)
                    # Add bounded negative violation integral for persistent hot corner rooms
                    eff_dt = max(0.0, z_free[j] - t_next_des) + max(0.0, -vi)
                    denom = max(t_next_des - t_sup_actual, 1.0)
                    g_air_req = z_geffs[j] * eff_dt / denom
                    q_flow_req[j] = min(vav_qmax[j], g_air_req / AIR_RHO_CP)
                elif z_action_type[j] == 1:
                    t_next_des = z_free[j] + self.step_damping * max(0.0, z_target[j] - z_free[j])
                    if z_temps[j] < z_lo[j]:
                        t_next_des = max(t_next_des, z_lo[j] + eff_margin_lo)
                    t_next_des = min(t_next_des, self.comfort_hi - 0.8)
                    # Add bounded positive violation integral for persistent cold corner rooms (room_25!)
                    eff_dt = max(0.0, t_next_des - z_free[j]) + max(0.0, vi)
                    q_net = z_geffs[j] * eff_dt
                    q_heat_targets[j] = q_net
                    dt_heat = max(t_dis_cap - t_next_des, 2.0)
                    q_need = q_net / (AIR_RHO_CP * dt_heat)
                    # Strictly cap heating airflow at the Coil-Saturation Knee!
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

            continuous[ahu["temp_idx"]] = self._to_norm(t_sup_sp, self.sat_min, self.sat_max)
            if ahu["pressure_idx"] is not None:
                continuous[ahu["pressure_idx"]] = self._to_norm(p_static, self.sp_min, self.sp_max)
            if ahu["recirc_idx"] is not None:
                continuous[ahu["recirc_idx"]] = (
                    1.0 if recirc >= MAX_RECIRC - 1e-4 else float(np.clip(2.0 * recirc - 1.0, -1.0, 1.0))
                )

            water_air_gap = max(t_water_eff - t_sup_actual, 5.0)
            for j, z in enumerate(zones):
                if z["damper_idx"] is not None:
                    continuous[z["damper_idx"]] = float(np.clip(2.0 * dampers[j] - 1.0, -1.0, 1.0))

                g_air_j = AIR_RHO_CP * actual_flows[j]
                rh_idx = z["reheat_idx"]

                q_coil = 0.0
                if z_action_type[j] == 1:
                    t_next_des = z_free[j] + self.step_damping * max(0.0, z_target[j] - z_free[j])
                    if z_temps[j] < z_lo[j]:
                        t_next_des = max(t_next_des, z_lo[j] + eff_margin_lo)
                    t_next_des = min(t_next_des, self.comfort_hi - 0.8)
                    q_coil = max(0.0, q_heat_targets[j] + g_air_j * (t_next_des - t_sup_actual))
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
                continuous[self.water_temp_act_idx] = self._to_norm(t_water_cmd, self.swt_min, self.swt_max)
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
