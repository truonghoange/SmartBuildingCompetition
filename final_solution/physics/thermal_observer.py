"""Bộ quan sát nhiệt 2 nút (Không khí + Tường/Sàn chậm) & Cảm biến hiện diện Bayesian (PHẦN 1 — CHIẾN).

Đây là đột phá lớn nhất của v10 (`0.00974 -> 0.00922` Public LB):
  1. `_replay_exact_hvac_air_reheat`: Tái dựng chính xác công suất nhiệt HVAC đã tác động
     lên từng phòng (gồm cả giới hạn gió xả VAV `308.15 K = 35°C`).
  2. `_observe_and_predict_2node`: Tách nhiệt dung không khí (12.06 W/K/m²) khỏi khối nhiệt
     chậm `T_mass`, từ đó thu hồi độ biến thiên tải nội sinh `delta_Q` (Watt) với SNR cao.
  3. `_update_thermal_occupancy`: Khớp xung ±70 W/người từ `delta_Q` để suy luận xác suất phòng
     trống (`_occ_released`) hoàn toàn hợp lệ từ cảm biến quan sát, giúp tắt HVAC ở phòng trống.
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


class ThermalObserverMixin:
    """Mixin quan sát nhiệt 2 nút và suy luận hiện diện nhiệt Bayesian."""

    # ------------------------------------------------------------------
    # Module A: Exact Simulator Q_hvac Replay & 2-Node Thermal Observer
    # ------------------------------------------------------------------
    def _replay_exact_hvac_air_reheat(
        self,
        rec: dict[str, Any],
        t_start: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact simulator air conductance g_air [W/K], supply temp t_sup [K], reheat power q_rh [W]
        for every zone given action record `rec` and start-of-step zone temps `t_start`.
        Matches simulator_flexible_floor_plan.py + vav.py + hot_water_system.py to < 0.01 W!
        """
        n_z = self.n_zones_total
        g_air_all = np.zeros(n_z, dtype=np.float64)
        t_sup_all = t_start.copy()
        q_rh_all = np.zeros(n_z, dtype=np.float64)

        oat = rec["oat"]
        vav_qmax = rec["vav_qmax"]
        dampers_cmd = rec["dampers"]
        valves_cmd = rec["valves"]
        hws_on = rec["hws_on"]
        dp_bar = rec["dp_bar"] if hws_on else 0.0
        tw_eff = rec["tw_sp"] if self._is_ashp else rec["tw_obs"]

        # Total hot-water flow across entire building (exact hot_water_system.py)
        ff = np.clip(valves_cmd, 0.0, 1.0) * DEFAULT_VAV_KV
        ff_sum = float(np.sum(ff))
        if hws_on and dp_bar > 0.0 and ff_sum > 0.0:
            cw_per_vav = WATER_CAP_PER_SQRT_BAR * math.sqrt(dp_bar) * np.clip(valves_cmd, 0.0, 1.0)
        else:
            cw_per_vav = np.zeros(n_z, dtype=np.float64)

        for ahu in self.ahus:
            k = ahu["k"]
            zidx = ahu["zpos_arr"]
            if zidx.size == 0:
                continue
            ahu_on = rec["ahu_on"][k]
            p_eff = max(rec["p_static"][k], MIN_STATIC_PRESSURE_PA) if ahu_on else 0.0
            recirc = min(max(rec["recirc"][k], 0.0), MAX_RECIRC)
            sat_sp = rec["sat_sp"][k]
            ahu_max_flow = rec["ahu_max_flow"][k]

            d_act = np.maximum(np.clip(dampers_cmd[zidx], 0.0, 1.0), MIN_DAMPER)
            u_flow = np.maximum(d_act * vav_qmax[zidx] * math.sqrt(p_eff / MAX_STATIC_PRESSURE_PA), 1e-5)
            dem = float(np.sum(u_flow))
            ratio = min(1.0, ahu_max_flow / dem) if dem > 0.0 else 1.0
            flows = u_flow * ratio

            t_ret = float(np.dot(u_flow, t_start[zidx]) / max(dem, 1e-9))
            t_mix = recirc * t_ret + (1.0 - recirc) * oat
            t_sup = min(t_mix, sat_sp) if ahu_on else t_mix

            g_air = flows * AIR_RHO_CP
            g_air_all[zidx] = g_air
            t_sup_all[zidx] = t_sup

            # Exact VAV reheat effectiveness (vav.py lines 346-374)
            gap = tw_eff - t_sup
            if gap > 0.0:
                eff = np.minimum(1.0, cw_per_vav[zidx] / np.maximum(g_air, 1e-9))
                headroom = VAV_MAX_DISCHARGE_K - t_sup
                if headroom <= 0.0:
                    eff[:] = 0.0
                else:
                    eff = np.minimum(eff, headroom / gap)
                q_rh_all[zidx] = eff * g_air * gap
            elif gap < 0.0:
                eff = np.minimum(1.0, cw_per_vav[zidx] / np.maximum(g_air, 1e-9))
                q_rh_all[zidx] = eff * g_air * gap

        return g_air_all, t_sup_all, q_rh_all

    def _observe_and_predict_2node(
        self,
        obs_temps: dict[int, float],
        hour_f: float,
        day_i: int,
        cm_now: bool,
        occ_cur: float,
    ) -> dict[int, float]:
        """Exact 3-node (air + slab + wall perimeter) thermal observer + zero-echo thermal occupancy sensor."""
        t_vec = np.array([obs_temps[ti] for ti in self.all_zone_t_idxs], dtype=np.float64)

        if self._step == 1 or self._obs_t_prev is None:
            self._t_mass[:] = t_vec
            self._t_wall[:] = t_vec
            self._obs_t_prev = t_vec.copy()
            self._obs_pred_hat = t_vec.copy()
            self._last_delta_q[:] = 0.0
            self._q_smooth_inited = False
            self._prev_q_hvac2[:] = 0.0
            self._cm_lag3 = self._cm_lag2
            self._cm_lag2 = self._cm_lag1
            self._cm_lag1 = cm_now
            self._occ_lag2 = self._occ_lag1
            self._occ_lag1 = occ_cur
            for pos, ti in enumerate(self.all_zone_t_idxs):
                self._g_cap[ti] = float(self._g_2node[pos])
                self._prev_obs_temps[ti] = float(t_vec[pos])
                self._prev_raw_hat[ti] = float(t_vec[pos])
            return dict(obs_temps)

        # Update prediction error stats on the 1-step-lagged prediction from 2 steps ago
        if self._obs_pred_hat is not None and self._step > 2:
            e_vec = np.clip(t_vec - self._obs_pred_hat, -self.bias_max_k, self.bias_max_k)
            self._obs_bias_2n = np.clip(
                (1.0 - self.obs_pred_bias_alpha) * self._obs_bias_2n + self.obs_pred_bias_alpha * e_vec,
                -1.5, 1.5,
            )
            res_abs = np.abs(t_vec - (self._obs_pred_hat + self._obs_bias_2n))
            for pos, ti in enumerate(self.all_zone_t_idxs):
                self._pred_err_ema[ti] = 0.88 * self._pred_err_ema[ti] + 0.12 * min(float(res_abs[pos]), 1.0)
                self._pred_bias[ti] = float(self._obs_bias_2n[pos])

        # Exact Q_load_obs [W] for the transition self._obs_t_prev -> t_vec driven by self._rec_lag2
        if self._rec_lag2 is not None:
            g_air2, t_sup2, q_rh2 = self._replay_exact_hvac_air_reheat(self._rec_lag2, self._obs_t_prev)
            q_hvac2 = g_air2 * (t_sup2 - t_vec) + q_rh2
            q_load_obs = (
                self._c_air_rate * (t_vec - self._obs_t_prev)
                + self._g_mass * (t_vec - self._t_mass)
                + self._g_wall * (t_vec - self._t_wall)
                - q_hvac2
            )

            cm2 = bool(self._rec_lag2["cm_now"])
            cm3 = self._cm_lag3
            gain_flip = (cm2 != cm3) and (self._step > 3)
            q_gain_cur = self._q_gain if cm2 else np.zeros_like(self._q_gain)

            dt_raw = t_vec - self._obs_t_prev
            dt_abs = np.abs(dt_raw)
            dt_rel_abs = np.abs(dt_raw - float(np.median(dt_raw)))
            dqh_abs = np.abs(q_hvac2 - self._prev_q_hvac2)
            # Allow uniform building-wide internal-gain step at 06:00 while still catching per-zone AHU transients
            quiet_mask = ((dt_abs < self.occ_quiet_dt_max) | ((dt_rel_abs < 0.16) & (dt_abs < 0.65))) & (
                dqh_abs < self.occ_quiet_dqh_max
            )

            # Initialize zero-echo smooth-trend channel on first observed step
            if not self._q_smooth_inited:
                self._q_smooth = q_load_obs - q_gain_cur - self._q_occ
                self._dq_smooth[:] = 0.0
                self._q_base = self._q_smooth + self._q_occ
                self._q_smooth_inited = True

            # Sharp zero-echo innovation for thermal occupancy sensing vs damped EMA for control
            if self.obs_use_smooth_trend:
                q_pred_occ = self._q_smooth + self._dq_smooth + self._q_occ + q_gain_cur
                delta_q_occ = q_load_obs - q_pred_occ
            else:
                q_pred_occ = self._q_base + q_gain_cur
                delta_q_occ = q_load_obs - q_pred_occ
            self._last_delta_q = delta_q_occ.copy()

            d_n = self._occ_lag1 - self._occ_lag2
            k_chg = int(round(abs(d_n)))
            m_attributed = np.zeros(self.n_zones_total, dtype=np.int32)

            # Module B: Attribute occupancy headcount change dN_exact = occ_lag1 - occ_lag2 BEFORE updating baselines!
            if self.use_thermal_occ_sensing:
                if gain_flip:
                    # Never silently drop morning arrivals that land on the 06:00 internal-gain step!
                    if d_n > 0.5 and self.occ_track_morning and not self._occ_leaving:
                        cap = max(self._estimate_zone_capacity(), 2 if not self._occ_cap_seen_peak else 1)
                        if self._step < 350:
                            # Day 1 morning: _q_gain not yet calibrated -> conservatively bump all rooms
                            self._occ_arr_upper = np.minimum(cap, self._occ_arr_upper + k_chg)
                        else:
                            # Days 2+: _q_gain already learned -> attempt high-SNR attribution (safe fallback inside)
                            m_attributed = self._update_thermal_occupancy(
                                delta_q_occ, d_n, hour_f, day_i, occ_cur, quiet_mask, dt_abs
                            )
                else:
                    m_attributed = self._update_thermal_occupancy(
                        delta_q_occ, d_n, hour_f, day_i, occ_cur, quiet_mask, dt_abs
                    )
                if np.any(m_attributed != 0):
                    w_shift = m_attributed.astype(np.float64) * max(self._occ_w_person, 20.0)
                    self._q_occ += w_shift
                    self._q_base += w_shift

            if gain_flip:
                # Comfort-mode 06:00 / 19:00 internal-gain step: spatially uniform W/m^2 across all rooms!
                ref_base = (self._q_smooth + self._dq_smooth + self._q_occ) if self.obs_use_smooth_trend else self._q_base
                if cm2 and not cm3:
                    g_per_m2 = (q_load_obs - ref_base) / np.maximum(self._areas_arr, 1.0)
                else:
                    g_per_m2 = (ref_base + self._q_gain - q_load_obs) / np.maximum(self._areas_arr, 1.0)
                # Update only from building-wide median over steady rooms (avoids 19:00 AHU-off corruption!)
                g_med = float(np.clip(np.median(g_per_m2), 1.0, 20.0))
                if cm2 and not cm3:
                    # 06:00 turn-on is cleaner than 19:00 AHU-off shutdown
                    cur_w_m2 = float(np.median(self._q_gain / np.maximum(self._areas_arr, 1.0)))
                    new_w_m2 = (1.0 - self.obs_gain_alpha) * cur_w_m2 + self.obs_gain_alpha * g_med
                    self._q_gain = new_w_m2 * self._areas_arr
                elif float(np.median(dt_abs)) < 0.30:
                    cur_w_m2 = float(np.median(self._q_gain / np.maximum(self._areas_arr, 1.0)))
                    new_w_m2 = (1.0 - 0.20) * cur_w_m2 + 0.20 * g_med
                    self._q_gain = new_w_m2 * self._areas_arr
                q_gain_new = self._q_gain if cm2 else np.zeros_like(self._q_gain)
                self._q_smooth = q_load_obs - q_gain_new - self._q_occ
                self._dq_smooth *= 0.5
            else:
                # Damped control channel update
                delta_q_ctrl = q_load_obs - (self._q_base + q_gain_cur)
                self._q_base = self._q_base + self.obs_load_alpha * delta_q_ctrl

                # Zero-echo occupancy channel update: exact continuity; update _dq_smooth on ALL quiet rooms
                # that had no unattributed occupancy jump (prevents 06:05-07:30 morning trend freeze!).
                prev_q_smooth = self._q_smooth
                new_q_smooth = q_load_obs - q_gain_cur - self._q_occ
                raw_dq_s = new_q_smooth - prev_q_smooth
                a_tr = self.obs_trend_alpha
                if k_chg == 0:
                    upd_m = quiet_mask
                else:
                    dq_c = delta_q_occ - float(np.median(delta_q_occ))
                    upd_m = quiet_mask & ((m_attributed != 0) | (np.abs(dq_c) < 32.0))
                self._dq_smooth = np.where(
                    upd_m,
                    (1.0 - a_tr) * self._dq_smooth + a_tr * np.clip(raw_dq_s, -120.0, 120.0),
                    0.90 * self._dq_smooth,
                )
                self._q_smooth = new_q_smooth

            # Advance slow thermal mass (slab) & wall nodes
            self._t_mass = (1.0 - self.obs_mass_rate) * self._t_mass + self.obs_mass_rate * t_vec
            self._t_wall = (1.0 - self.obs_wall_rate) * self._t_wall + self.obs_wall_rate * t_vec
            self._prev_q_hvac2 = q_hvac2.copy()

        # Exact 1-step forward prediction bridging the 1-step sensor lag using self._rec_lag1
        if self._rec_lag1 is not None and self._step > 1:
            g_air1, t_sup1, q_rh1 = self._replay_exact_hvac_air_reheat(self._rec_lag1, t_vec)
            cm1 = bool(self._rec_lag1["cm_now"])
            q_gain1 = self._q_gain if cm1 else np.zeros_like(self._q_gain)
            # Cold-wall-safe ramp during first ~21 min after 06:00 on cold rooms
            hrs_m = hour_f - self.morning_start_hour
            if cm1 and 0.0 <= hrs_m < self.gain_heat_ramp_hr:
                ramp_m = hrs_m / max(self.gain_heat_ramp_hr, 0.05)
                cold_m = t_vec < (self.comfort_lo + 1.2)
                scale_m = self.gain_heat_start_frac + (1.0 - self.gain_heat_start_frac) * ramp_m
                q_gain1 = np.where(cold_m, q_gain1 * scale_m, q_gain1)

            t_raw = (
                self._c_air_rate * t_vec
                + self._g_mass * self._t_mass
                + self._g_wall * self._t_wall
                + g_air1 * t_sup1
                + q_rh1
                + self._q_base
                + q_gain1
            ) / (self._g_2node + g_air1)
            self._obs_pred_hat = t_raw.copy()
            t_now = np.clip(t_raw + self._obs_bias_2n, t_vec - 8.0, t_vec + 8.0)
            t_mass_now = (1.0 - self.obs_mass_rate) * self._t_mass + self.obs_mass_rate * t_now
            t_wall_now = (1.0 - self.obs_wall_rate) * self._t_wall + self.obs_wall_rate * t_now
        else:
            t_now = t_vec.copy()
            self._obs_pred_hat = t_vec.copy()
            t_mass_now = self._t_mass.copy()
            t_wall_now = self._t_wall.copy()

        # Populate downstream v9-compatible per-zone arrays (exact 3-node linearization!)
        pred_now: dict[int, float] = {}
        drift_base_vec = (
            self._g_mass * (t_mass_now - t_now)
            + self._g_wall * (t_wall_now - t_now)
            + self._q_base
        ) / self._g_2node
        gain_step_vec = self._q_gain / self._g_2node
        for pos, ti in enumerate(self.all_zone_t_idxs):
            self._g_cap[ti] = float(self._g_2node[pos])
            self._drift[ti] = float(np.clip(drift_base_vec[pos], -10.0, 10.0))
            self._gain_step[ti] = float(np.clip(gain_step_vec[pos], 0.05, 1.20))
            self._prev_obs_temps[ti] = float(t_vec[pos])
            self._prev_raw_hat[ti] = float(self._obs_pred_hat[pos])
            pred_now[ti] = float(t_now[pos])

        self._obs_t_prev = t_vec.copy()
        self._cm_lag3 = self._cm_lag2
        self._cm_lag2 = self._cm_lag1
        self._cm_lag1 = cm_now
        self._occ_lag2 = self._occ_lag1
        self._occ_lag1 = occ_cur
        return pred_now

    # ------------------------------------------------------------------
    # Module B: Full-Day Bayesian Thermal Occupancy Sensing
    # ------------------------------------------------------------------
    def _reset_daily_occ_state(self) -> None:
        self._occ_leaving = False
        self._occ_arr_min[:] = 0
        self._occ_arr_upper[:] = 0
        self._occ_dep_conf[:] = 0
        self._occ_u_init = 999
        self._occ_released[:] = False
        self._occ_pending_gray = None
        self._occ_day_seen_occ = False
        # Fold any residual _q_occ smoothly into _q_smooth to prevent midnight discontinuity
        self._q_smooth += self._q_occ
        self._q_occ[:] = 0.0

    def _estimate_zone_capacity(self) -> int:
        """Infer occupants-per-zone (zone_assignment) strictly from observed max_occ_ever."""
        n_z = self.n_zones_total
        if self._max_occ_ever <= 0.0:
            return 2
        lb = max(1, int(math.ceil(self._max_occ_ever / float(n_z))))
        if self._occ_cap_seen_peak:
            est = max(lb, int(round(self._max_occ_ever / (0.906 * float(n_z)))))
            return est
        return max(lb, 1)

    def _update_thermal_occupancy(
        self,
        delta_q: np.ndarray,
        d_n: float,
        hour_f: float,
        day_i: int,
        occ_cur: float,
        quiet_mask: np.ndarray,
        dt_abs: np.ndarray | None = None,
    ) -> np.ndarray:
        """Attribute +/-70 W thermal steps to zones using exact dN = occ_lag1 - occ_lag2.
        Returns signed integer array m_signed (+arrivals / -departures) for zero-echo baseline update."""
        n_z = self.n_zones_total
        zero_ret = np.zeros(n_z, dtype=np.int32)
        if self._occ_sense_dead:
            self._occ_released[:] = False
            return zero_ret
        if dt_abs is None:
            dt_abs = np.zeros(n_z, dtype=np.float64)

        depart_start_hr = max(self.morning_start_hour + 1.0, self.evening_start_hour - 6.0)
        if occ_cur > 0.0:
            self._occ_day_seen_occ = True

        if day_i >= 5 or hour_f < self.morning_start_hour - 0.05 or hour_f >= self.evening_start_hour + 0.05:
            self._occ_released[:] = False
            return zero_ret

        if hour_f >= depart_start_hr - 0.05 and self._max_occ_today > 0.0:
            self._occ_cap_seen_peak = True
            self._occ_cap_est = self._estimate_zone_capacity()

        # Enter leaving phase strictly after depart_start_hr when departures begin (or arrival window ended)
        if not self._occ_leaving:
            if (d_n < -0.5 and hour_f >= depart_start_hr - 0.1) or (
                hour_f >= depart_start_hr + 0.15 and self._occ_day_seen_occ
            ):
                self._occ_leaving = True
                cap = self._estimate_zone_capacity()
                self._occ_cap_est = cap
                self._occ_arr_min = np.minimum(self._occ_arr_min, cap)
                if not self.occ_track_morning:
                    self._occ_arr_upper[:] = cap
                    self._occ_u_init = 999
                else:
                    self._occ_arr_upper = np.clip(self._occ_arr_upper, self._occ_arr_min, cap)
                    n_peak_i = int(round(max(self._max_occ_today, occ_cur)))
                    self._occ_u_init = max(0, n_peak_i - int(np.sum(self._occ_arr_min)))
        else:
            if d_n > 0.5:
                self._occ_leaving = False
                self._occ_released[:] = False
                cap = self._estimate_zone_capacity()
                self._occ_arr_upper[:] = cap
                self._occ_u_init = 999
                return zero_ret

        k_change = int(round(abs(d_n)))
        if k_change == 0:
            if self._occ_leaving and occ_cur > 0.0 and len(self._occ_w_samples) >= self.occ_min_samples:
                self._refresh_released_mask(occ_cur)
            return zero_ret

        # CRITICAL: Exclude already-released free-floating rooms from common-mode median & background spread!
        active_mask = (~self._occ_released) if self._occ_leaving else np.ones(n_z, dtype=bool)
        active_quiet = quiet_mask & active_mask
        n_aq = int(np.sum(active_quiet))
        if n_aq >= max(5, 2 * k_change + 1):
            cm_med = float(np.median(delta_q[active_quiet]))
        else:
            # Too few active rooms left (late afternoon): do not subtract median (would cancel signal!)
            cm_med = 0.0
        dq_centered = delta_q - cm_med
        signed_q = dq_centered if d_n > 0.0 else (-dq_centered)

        # Online 1-person thermal signature calibration from clean |dN| == 1 active quiet events
        if k_change == 1:
            q_idx = np.where(active_quiet)[0] if n_aq >= 4 else np.where(active_mask)[0]
            if len(q_idx) >= 3:
                sq_q = signed_q[q_idx]
                order = np.argsort(sq_q)
                top1 = float(sq_q[order[-1]])
                top2 = float(sq_q[order[-2]]) if len(order) >= 2 else 0.0
                bg_q_mad = 1.4826 * float(np.median(np.abs(sq_q[order[:-1]])))
                if top1 > max(2.4 * max(top2, 1.0), 4.0 * max(bg_q_mad, 1.0)) and bg_q_mad < 18.0:
                    if self.occ_sig_min_w <= top1 <= self.occ_sig_max_w:
                        self._occ_w_samples.append(top1)
                        if len(self._occ_w_samples) > 80:
                            self._occ_w_samples = self._occ_w_samples[-80:]
                        self._occ_w_person = float(np.median(self._occ_w_samples))
                    elif top1 < 15.0 and len(self._occ_w_samples) == 0 and self._step > 600:
                        self._occ_sense_dead = True
                        self._occ_released[:] = False
                        return zero_ret

        w_p = max(self._occ_w_person, 20.0)
        scores = signed_q / w_p

        # Background spread strictly over ACTIVE quiet non-top-k rooms
        if n_aq > k_change + 2:
            bg_scores = np.sort(scores[active_quiet])[:-k_change]
            bg_mad = 1.4826 * float(np.median(np.abs(bg_scores)))
        elif n_aq > k_change:
            bg_scores = np.sort(scores[active_quiet])[:-k_change]
            bg_mad = float(np.max(np.abs(bg_scores)))
        elif n_aq == k_change and k_change >= 1:
            # Every single active quiet room is leaving on this step!
            bg_mad = 0.05
        else:
            bg_mad = 0.20

        # ---------------- MORNING ARRIVALS (dN > 0) ----------------
        if d_n > 0.5 and self.occ_track_morning and not self._occ_leaving:
            self._occ_stats["arr_events"] += 1
            cap = max(self._estimate_zone_capacity(), 2 if not self._occ_cap_seen_peak else 1)
            if bg_mad > self.occ_max_spread:
                if n_aq >= n_z // 2 and bg_mad < self.occ_morn_local_bg_max:
                    plaus = (~quiet_mask) | (scores > max(0.20, 3.0 * bg_mad))
                    self._occ_arr_upper[plaus] = np.minimum(cap, self._occ_arr_upper[plaus] + k_change)
                else:
                    self._occ_arr_upper = np.minimum(cap, self._occ_arr_upper + k_change)
                return zero_ret

            cand_m = np.zeros(n_z, dtype=np.int32)
            gray_idxs: list[int] = []
            for j in range(n_z):
                if not quiet_mask[j]:
                    gray_idxs.append(j)
                    continue
                v = float(scores[j])
                if v >= self.occ_one_lo:
                    if v <= self.occ_one_hi:
                        cand_m[j] = 1
                    elif abs(v - round(v)) <= self.occ_multi_tol:
                        cand_m[j] = max(1, int(round(v)))
                    else:
                        gray_idxs.append(j)
                elif v > max(self.occ_morning_gray, 5.0 * bg_mad):
                    gray_idxs.append(j)

            matched = int(np.sum(cand_m))
            # Strict zero-overcount guard for arr_min: required for exact U_rem conservation closure!
            if (not gray_idxs) and matched == k_change and bg_mad < 0.08:
                cand_ok = True
                for j in np.where(cand_m > 0)[0]:
                    v = float(scores[j])
                    m_j = int(cand_m[j])
                    if (self._occ_arr_min[j] + m_j > cap) or (dt_abs[j] >= 0.14):
                        cand_ok = False
                        break
                    if m_j == 1 and not (0.72 <= v <= 1.32):
                        cand_ok = False
                        break
                    if m_j >= 2 and abs(v - m_j) > 0.25:
                        cand_ok = False
                        break
                if cand_ok:
                    self._occ_stats["arr_clean"] += 1
                    self._occ_arr_min += cand_m
                    self._occ_arr_upper = np.minimum(cap, self._occ_arr_upper + cand_m)
                    return cand_m

            credited_m = np.zeros(n_z, dtype=np.int32)
            if self.occ_allow_partial_assign and bg_mad < 0.045 and matched > 0:
                hi_conf_1 = (
                    quiet_mask & (dt_abs < 0.08) & (cand_m == 1)
                    & (scores >= max(0.82, 7.0 * bg_mad)) & (scores <= 1.20)
                    & (self._occ_arr_min < cap)
                )
                hi_conf_2 = (
                    quiet_mask & (dt_abs < 0.08) & (cand_m == 2)
                    & (scores >= 1.80) & (scores <= 2.22)
                    & (self._occ_arr_min + 2 <= cap)
                )
                credited_m = np.where(hi_conf_2, 2, np.where(hi_conf_1, 1, 0)).astype(np.int32)
                if int(np.sum(credited_m)) > k_change:
                    credited_m[:] = 0
                elif np.any(credited_m > 0):
                    self._occ_arr_min += credited_m
                    self._occ_arr_upper = np.minimum(cap, self._occ_arr_upper + credited_m)

            k_rem = k_change - int(np.sum(credited_m))
            if k_rem > 0:
                # Localized morning upper bound: exclude quiet rooms clearly showing ~0 W (score < max(0.18, 3.2*bg_mad))
                if bg_mad < self.occ_morn_local_bg_max and n_aq >= n_z // 2:
                    plaus = (~quiet_mask) | ((credited_m == 0) & (scores > max(0.18, 3.2 * bg_mad)))
                else:
                    plaus = np.ones(n_z, dtype=bool)
                if int(np.sum(plaus)) >= k_rem:
                    self._occ_arr_upper[plaus] = np.minimum(cap, self._occ_arr_upper[plaus] + k_rem)
                else:
                    self._occ_arr_upper = np.minimum(cap, self._occ_arr_upper + k_rem)
            return credited_m

        # ---------------- AFTERNOON DEPARTURES (dN < 0) ----------------
        if d_n < -0.5 and self._occ_leaving:
            self._occ_stats["dep_events"] += 1
            if len(self._occ_w_samples) < self.occ_min_samples:
                return zero_ret
            if bg_mad > self.occ_max_spread:
                return zero_ret

            cap = max(1, self._estimate_zone_capacity())
            rem_upper = np.maximum(0, self._occ_arr_upper - self._occ_dep_conf)

            # Safe phantom check ONLY for rooms released early by morning tracking (dep_conf < cap)
            # that are STILL thermally steady (NOT free-floating after release!), and never abort the step!
            phantom_mask = (
                (self._occ_released)
                & (self._occ_dep_conf < cap)
                & quiet_mask
                & (dt_abs < 0.04)
                & (scores >= 0.78)
                & (scores <= 1.25)
            )
            if np.any(phantom_mask):
                bad = np.where(phantom_mask)[0]
                self._occ_arr_upper[bad] = cap
                self._occ_released[bad] = False
                self._occ_u_init += len(bad)
                rem_upper = np.maximum(0, self._occ_arr_upper - self._occ_dep_conf)

            cand_m = np.zeros(n_z, dtype=np.int32)
            gray_found = False

            gray_thr = max(self.occ_gray, 5.0 * bg_mad)
            for j in range(n_z):
                if rem_upper[j] <= 0 or self._occ_released[j]:
                    continue
                if not quiet_mask[j]:
                    gray_found = True
                    continue
                v = float(scores[j])
                if v >= self.occ_one_lo:
                    if v <= self.occ_one_hi:
                        cand_m[j] = 1
                    elif abs(v - round(v)) <= self.occ_multi_tol:
                        m_j = int(round(v))
                        if m_j <= rem_upper[j]:
                            cand_m[j] = m_j
                        else:
                            gray_found = True
                    else:
                        gray_found = True
                elif v > gray_thr:
                    gray_found = True

            matched = int(np.sum(cand_m))
            credited_dep = np.zeros(n_z, dtype=np.int32)
            if (not gray_found) and matched == k_change:
                self._occ_stats["dep_clean"] += 1
                credited_dep = cand_m
            elif self.occ_allow_partial_assign and bg_mad < 0.14 and matched > 0:
                lo_1 = max(0.72, 6.5 * bg_mad)
                strong_1 = quiet_mask & (cand_m == 1) & (scores >= lo_1) & (scores <= 1.30) & (rem_upper >= 1)
                strong_2 = (
                    quiet_mask & (cand_m == 2) & (scores >= 1.72) & (scores <= 2.30)
                    & (rem_upper >= 2) & (k_change >= 2)
                )
                credited_dep = np.where(strong_2, 2, np.where(strong_1, 1, 0)).astype(np.int32)
                if int(np.sum(credited_dep)) > k_change:
                    credited_dep[:] = 0

            if np.any(credited_dep > 0):
                self._occ_stats["dep_credited"] += int(np.sum(credited_dep))
                self._occ_dep_conf += credited_dep

            if occ_cur > 0.0:
                self._refresh_released_mask(occ_cur)
            return -credited_dep

        return zero_ret

    def _refresh_released_mask(self, occ_cur: float) -> None:
        if not self._occ_leaving or self._occ_sense_dead or occ_cur <= 0.0:
            self._occ_released[:] = False
            return
        cap = max(1, self._occ_cap_est)
        arr_up_eff = np.minimum(cap, self._occ_arr_upper)

        # Exact Conservation Closure (U_rem):
        # U_init = N_peak - sum(arr_min). Each excess departure (dep_conf > arr_min) proves an unattributed
        # morning arrival was in that room and left -> U_rem decreases by 1.
        # When U_rem == 0, every room's morning arrival count is provably arr_min[j], unlocking ALL
        # half-full (~17% at cap=2) and never-arrived (~9.4% at cap=1) rooms with ZERO false positives!
        if self.occ_track_morning and self.occ_use_urem_closure and self._occ_u_init < 500:
            excess = np.maximum(0, self._occ_dep_conf - self._occ_arr_min)
            u_rem = max(0, self._occ_u_init - int(np.sum(excess)))
            if u_rem == 0:
                self._occ_stats["urem_zero_steps"] = self._occ_stats.get("urem_zero_steps", 0) + 1
            arr_up_u = np.minimum(cap, np.maximum(self._occ_arr_min, self._occ_dep_conf) + u_rem)
            arr_up_eff = np.minimum(arr_up_eff, arr_up_u)

        cand_rel = (self._occ_dep_conf >= cap) | (self._occ_dep_conf >= arr_up_eff)
        # Never release ALL zones while occupants are still reported in the building!
        if np.all(cand_rel):
            self._occ_released[:] = False
            return
        # Conservation guard: active zones must be able to hold occ_cur people
        n_active = int(np.sum(~cand_rel))
        if n_active * cap < int(round(occ_cur)):
            # Too many released -> keep only zones with confirmed departures >= cap
            cand_rel = self._occ_dep_conf >= cap
            if np.all(cand_rel):
                cand_rel[:] = False
        self._occ_released = cand_rel

    # ------------------------------------------------------------------
    # Legacy v9 1-Node Observer (kept intact for bitwise parity when use_two_node_observer=False)
    # ------------------------------------------------------------------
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
