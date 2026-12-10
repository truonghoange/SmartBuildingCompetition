"""Bộ giải tối ưu AHU/VAV giải tích, MPC 3 bước, Pontryagin cuối ngày & đồng bộ 2 nút (PHẦN 1 — CHIẾN).

Chịu trách nhiệm:
  - `_eval_ahu_candidate` & `_choose_sat_and_recirc_exact`: Quét lưới `(SAT, recirc)` theo
    chi phí tổng hợp thực (tiền điện quạt + chiller + gas + phạt tiện nghi).
  - `_simulate_ahu_horizon_cost`: Mô phỏng MPC 3 bước so sánh *bật AHU ngay* vs *chờ*.
  - `_eod_should_shut_ahu`: Chiến lược Pontryagin thả trôi / xả nhiệt bồn nước nóng cuối ngày.
  - `_record_action_for_2node`: Ghi lại lệnh thực tế đã chọn để bước sau tái dựng `Q_hvac` chuẩn.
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


class AHUVAVOptimizerMixin:
    """Mixin giải tích lưới AHU, MPC đường chân trời ngắn và lưu vết 2 nút."""

    # ------------------------------------------------------------------
    # Exact 1-step AHU + VAV + Reheat Evaluator
    # ------------------------------------------------------------------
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
        z_lo_eval: float | np.ndarray | None = None,
        z_hi_eval: float | np.ndarray | None = None,
        z_weights: np.ndarray | None = None,
    ) -> tuple[float, float, float, float, float, np.ndarray, np.ndarray, np.ndarray]:
        n_z = len(z_temps)
        lo_ev = self.comfort_lo if z_lo_eval is None else z_lo_eval
        hi_ev = self.comfort_hi if z_hi_eval is None else z_hi_eval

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
            lo_idle = lo_ev[idle_mask] if isinstance(lo_ev, np.ndarray) else lo_ev
            need_rh_idle = (t_no_rh < tgt_lo[idle_mask]) & ((oat <= self.hot_no_reheat_oat_k) | (t_no_rh < lo_idle))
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
            comf_cost = self._comfort_loss_vec(t_next, lo_ev, hi_ev, z_weights)
            margin_breach_hi = np.maximum(0.0, t_next - tgt_hi)
            margin_breach_lo = np.maximum(0.0, tgt_lo - t_next)
            if z_weights is not None:
                soft_margin_pen = 0.015 * float(np.dot(margin_breach_hi + margin_breach_lo, z_weights))
            else:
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
        z_lo_eval: float | np.ndarray | None = None,
        z_hi_eval: float | np.ndarray | None = None,
        z_weights: np.ndarray | None = None,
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
                z_lo_eval=z_lo_eval, z_hi_eval=z_hi_eval, z_weights=z_weights,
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
        z_lo_eval: float | np.ndarray | None = None,
        z_hi_eval: float | np.ndarray | None = None,
        z_weights: np.ndarray | None = None,
    ) -> float:
        H = self.mpc_horizon
        lo_ev = self.comfort_lo if z_lo_eval is None else z_lo_eval
        hi_ev = self.comfort_hi if z_hi_eval is None else z_hi_eval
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
                c_lo = self._comfort_loss_vec(t_next - z_unc, lo_ev, hi_ev, z_weights)
                c_hi = self._comfort_loss_vec(t_next + z_unc, lo_ev, hi_ev, z_weights)
                tot_cost += max(c_lo, c_hi)
                t_cur = t_next
                continue

            if s > 0:
                need_h_s = bool(np.any((z_free_h - z_unc) < lo_ev)) and (
                    oat <= self.hot_no_reheat_oat_k or bool(np.any(z_free_h < lo_ev))
                )
                need_c_s = bool(np.any((z_free_c + z_unc) > hi_ev))
                if not need_h_s and not need_c_s:
                    t_cur = np.where(z_drifts_cool >= 0.0, z_free_c, z_free_h)
                    continue
            else:
                need_h_s = bool(np.any(np.maximum(tgt_lo - t_cur, tgt_lo - z_free_h) > 0.0)) and (
                    oat <= self.hot_no_reheat_oat_k or bool(np.any(np.minimum(t_cur, z_free_h) < lo_ev))
                )
                need_c_s = bool(np.any(np.maximum(t_cur - tgt_hi, z_free_c - tgt_hi) > 0.0))

            z_act = np.zeros(n_z, dtype=np.int32)
            t_nd = z_free_h.copy()
            q_cool = np.zeros(n_z, dtype=np.float64)
            lo_arr = lo_ev if isinstance(lo_ev, np.ndarray) else np.full(n_z, lo_ev)
            hi_arr = hi_ev if isinstance(hi_ev, np.ndarray) else np.full(n_z, hi_ev)
            for j in range(n_z):
                if need_h_s and (z_free_h[j] < tgt_lo[j] or t_cur[j] < tgt_lo[j]):
                    if t_cur[j] < mid[j] + 0.25:
                        z_act[j] = 1
                        t_nd[j] = min(
                            hi_arr[j] - 0.5,
                            z_free_h[j] + self.step_damping * max(0.0, tgt_lo[j] - z_free_h[j]),
                        )
                        if z_free_h[j] < lo_arr[j]:
                            t_nd[j] = max(t_nd[j], tgt_lo[j])
                elif need_c_s and (z_free_c[j] > tgt_hi[j] or t_cur[j] > tgt_hi[j]):
                    if t_cur[j] > mid[j] - 0.25:
                        z_act[j] = -1
                        t_nd[j] = max(
                            lo_arr[j] + 0.30,
                            z_free_c[j] - self.step_damping * max(0.0, z_free_c[j] - tgt_hi[j]),
                        )
                        if z_free_c[j] > hi_arr[j]:
                            t_nd[j] = min(t_nd[j], tgt_hi[j])
                        q_cool[j] = z_gcaps[j] * max(0.0, z_free_c[j] - t_nd[j])

            r_use = recirc_on if need_c_s else MAX_RECIRC
            sp_use = t_sup_sp_on if need_c_s else self.sat_max
            step_cost, _, _, _, _, _, _, t_next = self._eval_ahu_candidate(
                r_use, sp_use, t_cur, z_free_h, z_free_c, z_gcaps, z_act,
                t_nd, q_cool, tgt_lo, tgt_hi, vav_qmax, ahu_max_flow,
                oat, t_water_cur, w_elec, w_gas, True,
                z_lo_eval=lo_ev, z_hi_eval=hi_ev, z_weights=z_weights,
            )
            tot_cost += step_cost
            t_cur = t_next

        t_ret_end = float(np.mean(t_cur))
        t_mix_end = MAX_RECIRC * t_ret_end + (1.0 - MAX_RECIRC) * oat
        heat_mult = 1.0 + max(0.0, self.comfort_lo - t_mix_end) / max(VAV_MAX_DISCHARGE_K - self.comfort_lo, 5.0)
        cool_mult = (1.0 + max(0.0, t_mix_end - self.comfort_hi) / max(self.comfort_hi - self.sat_min, 5.0)) / CHILLER_COP

        active_mask = (z_weights > 0.0) if z_weights is not None else np.ones(n_z, dtype=bool)
        h_mask = active_mask & (z_drifts_heat < -0.01) & (t_cur < lo_ev + 0.40)
        c_mask = active_mask & (z_drifts_cool > 0.01) & (t_cur > hi_ev - 0.40)
        if np.any(h_mask):
            d_h = np.maximum(0.0, ((lo_ev[h_mask] if isinstance(lo_ev, np.ndarray) else lo_ev) + 0.40) - t_cur[h_mask])
            tot_cost += self.mpc_term_discount * w_gas * heat_mult * float(np.sum(z_gcaps[h_mask] * d_h))
        if np.any(c_mask):
            d_c = np.maximum(0.0, t_cur[c_mask] - ((hi_ev[c_mask] if isinstance(hi_ev, np.ndarray) else hi_ev) - 0.40))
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
        z_lo_eval: float | np.ndarray | None = None,
        z_hi_eval: float | np.ndarray | None = None,
        z_weights: np.ndarray | None = None,
    ) -> bool:
        if k_rem < 1 or k_rem > 8:
            return False

        lo_ev = self.comfort_lo if z_lo_eval is None else z_lo_eval
        hi_ev = self.comfort_hi if z_hi_eval is None else z_hi_eval
        active_mask = (z_weights > 0.0) if z_weights is not None else np.ones(len(z_temps), dtype=bool)
        if not np.any(active_mask):
            return True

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
            dev_s = np.maximum(0.0, np.maximum((t_off + pad_s) - hi_ev, lo_ev - (t_off - pad_s)))
            max_dev_pred = max(max_dev_pred, float(np.max(dev_s[active_mask])))
            if max_dev_pred > self.eod_max_dev_k:
                return False
            c_lo = self._comfort_loss_vec(t_off - pad_s, lo_ev, hi_ev, z_weights)
            c_hi = self._comfort_loss_vec(t_off + pad_s, lo_ev, hi_ev, z_weights)
            j_off_perm += surv(s) * max(c_lo, c_hi)

        _, fan_w, chill_w, gas_w, _, _, _, t_after_on = self._eval_ahu_candidate(
            recirc, t_sup_sp, z_temps, z_temps + step_d, z_temps + step_d, z_gcaps, z_action_type,
            t_next_des_arr, q_cool_zones, tgt_lo, tgt_hi, vav_qmax, ahu_max_flow,
            oat, t_water_cur, w_elec, w_gas, True,
            z_lo_eval=lo_ev, z_hi_eval=hi_ev, z_weights=z_weights,
        )
        e_on_0 = w_elec * (fan_w + chill_w) + w_gas * gas_w
        c_on_0 = surv(1) * self._comfort_loss_vec(t_after_on, lo_ev, hi_ev, z_weights)

        j_cont = 0.0
        if k_rem > 1:
            t_c = t_after_on.copy()
            j_cont_off = 0.0
            for s in range(2, k_rem + 1):
                t_c = t_c + step_d
                pad_s = unc_pad * math.sqrt(float(s - 1))
                c_lo = self._comfort_loss_vec(t_c - pad_s, lo_ev, hi_ev, z_weights)
                c_hi = self._comfort_loss_vec(t_c + pad_s, lo_ev, hi_ev, z_weights)
                j_cont_off += surv(s) * max(c_lo, c_hi)
            j_cont_on = (k_rem - 1) * e_on_0
            j_cont = min(j_cont_off, j_cont_on)

        j_on_total = e_on_0 + c_on_0 + j_cont
        return (self.eod_off_bias * j_off_perm) < j_on_total

    # ------------------------------------------------------------------
    # Module C: Sparse-Occupancy AHU Pulse-and-Sleep
    # ------------------------------------------------------------------
    def _try_sparse_pulse_sleep(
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
        z_lo: np.ndarray,
        z_hi: np.ndarray,
        z_active: np.ndarray,
        z_weights: np.ndarray,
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
        k_rem_eod: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """When an AHU has many released empty zones and only a few active occupied zones,
        pulsing the active zones deeper into the deadband at high active damper lets the
        entire AHU sleep OFF for K steps, avoiding wasted flow/chiller/OA on empty zones!
        """
        n_z = len(z_temps)
        n_act = int(np.sum(z_active))
        if n_act == 0 or n_act > self.sparse_max_active_zones:
            return z_action_type, t_next_des_arr, q_cool_zones, False
        empty_frac = float(n_z - n_act) / float(max(n_z, 1))
        if empty_frac < self.sparse_min_empty_frac:
            return z_action_type, t_next_des_arr, q_cool_zones, False
        if need_heat and need_cool:
            return z_action_type, t_next_des_arr, q_cool_zones, False
        if need_heat and not self.sparse_allow_heat:
            return z_action_type, t_next_des_arr, q_cool_zones, False
        if need_cool and not self.sparse_allow_cool:
            return z_action_type, t_next_des_arr, q_cool_zones, False

        _, fan_1, chill_1, gas_1, p_1, _, _, _ = self._eval_ahu_candidate(
            recirc, t_sup_sp, z_temps, z_free_heat, z_free_cool, z_gcaps, z_action_type,
            t_next_des_arr, q_cool_zones, tgt_lo, tgt_hi, vav_qmax, ahu_max_flow,
            oat, t_water_cur, w_elec, w_gas, True,
            z_lo_eval=z_lo, z_hi_eval=z_hi, z_weights=z_weights,
        )
        e_1 = w_elec * (fan_1 + chill_1) + w_gas * gas_1
        if e_1 <= 1e-9:
            return z_action_type, t_next_des_arr, q_cool_zones, False

        step_d = z_eff_drifts + z_bias_term
        max_k = min(self.sparse_max_horizon, max(2, k_rem_eod - 1))
        best_j_bar = e_1
        best_tuple = (z_action_type, t_next_des_arr, q_cool_zones)
        pulsed = False

        for K in range(2, max_k + 1):
            sleep_steps = K - 1
            act_k = z_action_type.copy()
            t_nd_k = t_next_des_arr.copy()
            q_c_k = q_cool_zones.copy()
            charge_deltas = []

            if need_heat:
                for j in range(n_z):
                    if not z_active[j]:
                        continue
                    d_j = step_d[j]
                    if d_j < -0.005:
                        need_t = tgt_lo[j] + min(self.sparse_max_charge_k, sleep_steps * (-d_j) + 0.05)
                        need_t = min(need_t, z_hi[j] - 0.25)
                        if z_free_heat[j] < need_t:
                            act_k[j] = 1
                            t_nd_k[j] = max(t_nd_k[j], need_t)
                            charge_deltas.append(max(0.0, t_nd_k[j] - tgt_lo[j]))
            else:
                for j in range(n_z):
                    if not z_active[j]:
                        continue
                    d_j = step_d[j]
                    if d_j > 0.005:
                        need_t = tgt_hi[j] - min(self.sparse_max_charge_k, sleep_steps * d_j + 0.05)
                        need_t = max(need_t, z_lo[j] + 0.25)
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
                z_lo_eval=z_lo, z_hi_eval=z_hi, z_weights=z_weights,
            )

            # Compute actual achievable sleep steps strictly over ACTIVE zones
            k_eff = sleep_steps
            for j in range(n_z):
                if not z_active[j]:
                    continue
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
            # Extra facade/slab loss penalty only on the active fraction of zones
            mean_shift = 0.5 * float(np.mean(charge_deltas))
            dt_env = max(6.0, abs(float(np.mean(z_temps[z_active])) - oat))
            active_share = float(n_act) / float(max(n_z, 1))
            facade_extra = 0.70 * e_1 * active_share * (mean_shift / dt_env)
            j_bar = (e_k / float(1 + k_eff)) + facade_extra

            if self.sparse_savings_bias * j_bar < best_j_bar:
                best_j_bar = j_bar
                best_tuple = (act_k, t_nd_k, q_c_k)
                pulsed = True

        return best_tuple[0], best_tuple[1], best_tuple[2], pulsed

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

    def _record_action_for_2node(
        self,
        obs: np.ndarray,
        continuous: np.ndarray,
        discrete: np.ndarray,
        oat: float,
        t_water_cur: float,
        tw_sp: float,
        cm_now: bool,
    ) -> None:
        """Store exact native commands of this step for 2-node observer exact Q_hvac replay."""
        ahu_on = [bool(discrete[ahu["run_idx"]] == 1) for ahu in self.ahus]
        p_static = []
        sat_sp = []
        recirc = []
        ahu_max_flow = []
        vav_qmax = np.full(self.n_zones_total, 2.0, dtype=np.float64)
        dampers = np.full(self.n_zones_total, MIN_DAMPER, dtype=np.float64)
        valves = np.zeros(self.n_zones_total, dtype=np.float64)

        for ahu in self.ahus:
            t_norm = float(continuous[ahu["temp_idx"]])
            sat_sp.append(0.5 * (t_norm + 1.0) * (self.sat_max - self.sat_min) + self.sat_min)
            if ahu["pressure_idx"] is not None:
                p_norm = float(continuous[ahu["pressure_idx"]])
                p_static.append(0.5 * (p_norm + 1.0) * (self.sp_max - self.sp_min) + self.sp_min)
            else:
                p_static.append(MAX_STATIC_PRESSURE_PA)
            if ahu["recirc_idx"] is not None:
                r_norm = float(continuous[ahu["recirc_idx"]])
                recirc.append(0.5 * (r_norm + 1.0))
            else:
                recirc.append(MAX_RECIRC)

            qsum = 0.0
            for z in ahu["zones"]:
                pos = z["zpos"]
                qm = float(obs[z["flow_idx"]]) if z["flow_idx"] is not None else 2.0
                qm = qm if qm > 0.1 else 2.0
                vav_qmax[pos] = qm
                qsum += qm
                if z["damper_idx"] is not None:
                    dampers[pos] = 0.5 * (float(continuous[z["damper_idx"]]) + 1.0)
                if z["reheat_idx"] is not None:
                    valves[pos] = 0.5 * (float(continuous[z["reheat_idx"]]) + 1.0)
            ahu_max_flow.append(max(20.0, qsum))

        hws_on = bool(discrete[self.water_discrete_idx] == 1)
        if self.water_dp_act_idx is not None:
            dp_norm = float(continuous[self.water_dp_act_idx])
            dp_bar = 0.5 * (dp_norm + 1.0) * (self.dp_max - self.dp_min) + self.dp_min
        else:
            dp_bar = 20.0

        self._rec_lag2 = self._rec_lag1
        self._rec_lag1 = {
            "ahu_on": ahu_on,
            "p_static": p_static,
            "sat_sp": sat_sp,
            "recirc": recirc,
            "ahu_max_flow": ahu_max_flow,
            "vav_qmax": vav_qmax,
            "dampers": dampers,
            "valves": valves,
            "hws_on": hws_on,
            "dp_bar": dp_bar,
            "tw_obs": t_water_cur,
            "tw_sp": tw_sp,
            "oat": oat,
            "cm_now": cm_now,
        }
