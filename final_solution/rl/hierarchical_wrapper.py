"""Giao tiếp RL–Physics Phân cấp 2 tầng (`HierarchicalRLPhysicsV10`) (PHẦN 2 — HOÀNG).

Kiến trúc thắng cuộc (Variant A — Hierarchical Context-AHU RL):
  - RL KHÔNG chỉnh trực tiếp độ mở van VAV hay SAT/áp suất (nhánh Variant B đã thất bại 0/20
    vì xung đột với bộ giải giải tích và MPC của v10.1).
  - Thay vào đó, mạng DeepSets đứng ở tầng chiến lược *trước* bộ giải giải tích:
      1. Đầu Zone (`N_z × 2`): dịch chuyển biên tiện nghi `d_mlo, d_mhi` (Kelvin, tối đa ±0.22 K).
      2. Đầu AHU  (`N_a × 2`):
         - Kênh 0 (giờ làm việc): thiên kiến chờ MPC `wait_bias` & ngưỡng lệch `wait_dev`.
         - Kênh 1 (pre-cond): dịch thời điểm bật sớm `precond lead` (±0.60 giờ).
         - Kênh 1 (giờ làm việc): co giãn hysteresis & thiên kiến thả trôi cuối ngày EOD.
  - Khi residual = 0, trùng khớp từng bit (`diff = 0.0`) với `PhysicsOptimalPolicyV10` (`LOCKED_V10_PARAMS`).
  - Sau khi giải xong, lệnh liên tục thực tế được đồng bộ lại vào Bộ quan sát 2 nút để
    cảm biến hiện diện nhiệt Bayesian luôn chính xác tuyệt đối.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

from final_solution.physics import (
    AIR_RHO_CP,
    BOILER_TANK_CAP_J_PER_K,
    LOCKED_V10_PARAMS,
    MAX_RECIRC,
    MAX_STATIC_PRESSURE_PA,
    MAX_WATER_CAP_PER_VAV,
    MIN_DAMPER,
    MIN_STATIC_PRESSURE_PA,
    PUMP_EFF,
    STEP_HR,
    VAV_MAX_DISCHARGE_K,
    WATER_CAP_PER_SQRT_BAR,
    WATER_RHO_CP,
    PhysicsOptimalPolicyV10,
)

FEATURE_DIM = 12
PACKED_DIM = FEATURE_DIM + 2  # [12 đặc trưng chuẩn hóa, ahu_group_id, is_ahu]


class HierarchicalRLPhysicsV10(PhysicsOptimalPolicyV10):
    """PhysicsOptimalPolicyV10 gắn móc điều khiển phân cấp 2 tầng (bản sạch, giữ nguyên 100% số học)."""

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: dict[str, Any],
        *,
        mode: str = "hierarchical",
        zone_margin_scale_k: float = 0.22,
        ahu_wait_bias_scale: float = 0.16,
        ahu_wait_dev_scale_k: float = 0.12,
        ahu_lead_scale_hr: float = 0.60,
        ahu_hyst_log_scale: float = 0.35,
        ahu_eod_bias_scale: float = 0.08,
        actuator_vav_scale: float = 0.12,
        actuator_ahu_scale: float = 0.08,
        **v10_kwargs: Any,
    ):
        if mode != "hierarchical":
            raise ValueError(f"final_solution chỉ hỗ trợ mode='hierarchical', nhận được: {mode}")
        params = dict(LOCKED_V10_PARAMS)
        params.update(v10_kwargs)
        self._init_meta = building_meta_data
        self._init_spec = action_spec
        self._init_cfg = {
            "mode": mode,
            "zone_margin_scale_k": float(zone_margin_scale_k),
            "ahu_wait_bias_scale": float(ahu_wait_bias_scale),
            "ahu_wait_dev_scale_k": float(ahu_wait_dev_scale_k),
            "ahu_lead_scale_hr": float(ahu_lead_scale_hr),
            "ahu_hyst_log_scale": float(ahu_hyst_log_scale),
            "ahu_eod_bias_scale": float(ahu_eod_bias_scale),
            "actuator_vav_scale": float(actuator_vav_scale),
            "actuator_ahu_scale": float(actuator_ahu_scale),
            "v10_kwargs": dict(v10_kwargs),
        }
        self.mode = mode
        self.zone_margin_scale_k = float(zone_margin_scale_k)
        self.ahu_wait_bias_scale = float(ahu_wait_bias_scale)
        self.ahu_wait_dev_scale_k = float(ahu_wait_dev_scale_k)
        self.ahu_lead_scale_hr = float(ahu_lead_scale_hr)
        self.ahu_hyst_log_scale = float(ahu_hyst_log_scale)
        self.ahu_eod_bias_scale = float(ahu_eod_bias_scale)
        self.actuator_vav_scale = float(actuator_vav_scale)
        self.actuator_ahu_scale = float(actuator_ahu_scale)

        super().__init__(building_meta_data, action_spec, **params)
        self._build_rl_layout()
        self._pending: dict[str, Any] | None = None
        self.last_step_diagnostics: dict[str, float | int] = {}

    def reset(self) -> None:
        """Reset all stateful observer/control buffers cleanly for a new episode."""
        params = dict(LOCKED_V10_PARAMS)
        params.update(self._init_cfg["v10_kwargs"])
        super().__init__(self._init_meta, self._init_spec, **params)
        self._build_rl_layout()
        self._pending = None
        self.last_step_diagnostics = {}

    def _build_rl_layout(self) -> None:
        self.n_rl_rows = self.n_zones_total + self.n_ahu
        self._row_groups = np.zeros(self.n_rl_rows, dtype=np.int32)
        self._row_is_ahu = np.zeros(self.n_rl_rows, dtype=np.float32)
        self._row_is_ahu[self.n_zones_total:] = 1.0
        self._act_indices = np.full((self.n_rl_rows, 2), -1, dtype=np.intp)
        for ahu in self.ahus:
            k = ahu["k"]
            ahu_row = self.n_zones_total + k
            self._row_groups[ahu_row] = k
            if ahu["temp_idx"] is not None:
                self._act_indices[ahu_row, 0] = ahu["temp_idx"]
            if ahu["pressure_idx"] is not None:
                self._act_indices[ahu_row, 1] = ahu["pressure_idx"]
            for z in ahu["zones"]:
                pos = z["zpos"]
                self._row_groups[pos] = k
                if z["damper_idx"] is not None:
                    self._act_indices[pos, 0] = z["damper_idx"]
                if z["reheat_idx"] is not None:
                    self._act_indices[pos, 1] = z["reheat_idx"]

    def _build_features(
        self,
        obs: np.ndarray,
        temps_now: dict[int, float],
        hour_next: float,
        is_weekday_next: bool,
        in_occupied_window: bool,
        in_precond_window: bool,
        cm_now: bool,
        occ: float,
        oat: float,
        occ_release_active: bool,
        gain_heat_mult: float,
    ) -> np.ndarray:
        """Build dimensionless, permutation-equivariant (N_z + N_ahu, 14) features."""
        feats = np.zeros((self.n_rl_rows, PACKED_DIM), dtype=np.float32)
        feats[:, FEATURE_DIM] = self._row_groups.astype(np.float32)
        feats[:, FEATURE_DIM + 1] = self._row_is_ahu

        oat_rel = float(np.clip((oat - 295.0) / 20.0, -3.0, 2.0))
        ang_h = 2.0 * math.pi * (hour_next / 24.0)
        h_sin = math.sin(ang_h)
        h_cos = math.cos(ang_h)
        wk = 1.0 if is_weekday_next else 0.0
        in_occ_f = 1.0 if in_occupied_window else 0.0
        in_pre_f = 1.0 if in_precond_window else 0.0
        occ_frac = float(np.clip(occ / max(float(self.n_zones_total), 1.0), 0.0, 3.0))
        use_gain_vec = (self.use_gain_step_model or self.use_two_node_observer) and cm_now

        for ahu in self.ahus:
            for z in ahu["zones"]:
                pos = z["zpos"]
                ti = z["t_idx"]
                t_z = temps_now[ti]
                lo = self.comfort_lo
                hi = self.comfort_hi
                if (
                    self.use_universal_kaggle_guards
                    and in_occupied_window
                    and cm_now
                    and hour_next >= self.morning_start_hour + 0.10
                    and z["hsp_idx"] is not None
                    and z["csp_idx"] is not None
                ):
                    hsp = float(obs[z["hsp_idx"]])
                    csp = float(obs[z["csp_idx"]])
                    if 280.0 <= hsp < csp <= 310.0:
                        lo, hi = hsp, csp
                drift_z = self._drift[ti] + (gain_heat_mult * self._gain_step[ti] if use_gain_vec else 0.0)
                err_z = self._pred_err_ema[ti]
                rel_z = 1.0 if (occ_release_active and bool(self._occ_released[pos])) else 0.0

                feats[pos, 0] = float(np.clip((t_z - lo) / 5.0, -4.0, 4.0))
                feats[pos, 1] = float(np.clip((hi - t_z) / 5.0, -4.0, 4.0))
                feats[pos, 2] = float(np.clip(drift_z / 0.5, -3.0, 3.0))
                feats[pos, 3] = float(np.clip(err_z / 0.3, 0.0, 3.0))
                feats[pos, 4] = rel_z
                feats[pos, 5] = oat_rel
                feats[pos, 6] = h_sin
                feats[pos, 7] = h_cos
                feats[pos, 8] = wk
                feats[pos, 9] = in_occ_f
                feats[pos, 10] = in_pre_f
                feats[pos, 11] = occ_frac
        return feats

    def _run_observer_phase(self, obs: np.ndarray) -> dict[str, Any]:
        """Exact first half of PhysicsOptimalPolicyV10.get_action(obs)."""
        self._step += 1
        hour_f, day_i = self._decode_time(obs)
        hour_next = hour_f + STEP_HR
        day_next = day_i
        if hour_next >= 24.0 - 1e-6:
            hour_next -= 24.0
            day_next = (day_i + 1) % 7
        is_weekday_cur = day_i < 5
        is_weekday_next = day_next < 5

        if self.use_universal_kaggle_guards and self.cm_now_idx is not None:
            cm_now = float(obs[self.cm_now_idx]) > 0.5
        else:
            cm_now = self._is_comfort_schedule_at(hour_f, day_i)
        cm_soon = (
            (float(obs[self.cm_soon_idx]) > 0.5)
            if (self.use_universal_kaggle_guards and self.cm_soon_idx is not None)
            else None
        )

        occ = self._decode_occupancy(obs, hour_f, is_weekday_cur)

        if day_next != self._cur_day:
            self._cur_day = day_next
            self._max_occ_today = 0.0
            if self.use_thermal_occ_sensing:
                self._reset_daily_occ_state()
            self._precond_did_heat_today[:] = False
            self._precond_did_cool_today[:] = False
            self._precond_checked_today = False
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

        if (
            (self.use_opt_boiler_dp_eod or self.use_exact_boiler_ashp_v10)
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
            elif (
                self.use_exact_boiler_ashp_v10
                and not self._prev_coil_any
                and (self._prev_tw_obs - self._prev_tw_sp) > 6.0
            ):
                if abs(t_water_cur - self._prev_tw_sp) < 0.25 and (self._prev_tw_obs - t_water_cur) > 5.5:
                    self._is_ashp = True
                else:
                    self._proven_boiler = True
                    self._is_ashp = False
        self._prev_tw_obs = t_water_cur

        obs_temps: dict[int, float] = {
            t_idx: float(obs[t_idx]) * self.zt_std + self.zt_mean
            for t_idx in self.all_zone_t_idxs
        }

        if self.use_two_node_observer:
            if self.obs_use_for_control:
                temps_now = self._observe_and_predict_2node(obs_temps, hour_f, day_i, cm_now, occ)
            else:
                _ = self._observe_and_predict_2node(obs_temps, hour_f, day_i, cm_now, occ)
                temps_now = dict(obs_temps)
        else:
            temps_now = self._update_online_model_and_predict(obs_temps, hour_f, cm_now)
            self._hvac_lag2 = dict(self._hvac_lag1)

        if (
            self.use_adaptive_bang_precool
            and self.bang_self_tune_lead
            and not self._precond_checked_today
            and is_weekday_cur
            and (self.morning_start_hour + 0.05) <= hour_f <= (self.morning_start_hour + 0.20)
            and self._max_occ_today > 0.0
        ):
            self._precond_checked_today = True
            for pos, ti in enumerate(self.all_zone_t_idxs):
                t_arr = obs_temps[ti]
                if self.use_adaptive_bang_precond and self._precond_did_heat_today[pos]:
                    if t_arr < self.comfort_lo - 0.15:
                        miss_scale = min(3.0, (self.comfort_lo - t_arr) / 0.8)
                        self._zone_lead_adj_hr[pos] = min(
                            1.5, self._zone_lead_adj_hr[pos] + self.bang_lead_step_up_hr * miss_scale
                        )
                    elif t_arr > self.comfort_lo + 0.25:
                        self._zone_lead_adj_hr[pos] = max(
                            -0.4, self._zone_lead_adj_hr[pos] - self.bang_lead_step_dn_hr
                        )
                if self._precond_did_cool_today[pos]:
                    if t_arr > self.comfort_hi + 0.10:
                        miss_scale = min(3.0, (t_arr - self.comfort_hi) / 0.6)
                        self._zone_cool_lead_adj_hr[pos] = min(
                            1.0, self._zone_cool_lead_adj_hr[pos] + 0.08 * miss_scale
                        )
                    elif t_arr < self.comfort_hi - 0.30:
                        self._zone_cool_lead_adj_hr[pos] = max(
                            -0.20, self._zone_cool_lead_adj_hr[pos] - 0.03
                        )

        w_elec, w_gas = self._reward_weights_per_watt(hour_next, is_weekday_next, oat)

        comfort_next = (
            is_weekday_next
            and (self.morning_start_hour - 1e-4) <= hour_next < (self.evening_start_hour - 1e-4)
        )
        if hour_next >= self.evening_start_hour - 1e-4:
            comfort_next = False
        sched_holiday_soon = (
            self.use_universal_kaggle_guards
            and cm_soon is not None
            and is_weekday_next
            and (self.morning_start_hour - 1.0 - 1e-4) <= hour_f < (self.morning_start_hour - 1e-4)
            and (not cm_soon)
        )
        if sched_holiday_soon or (
            self.use_universal_kaggle_guards
            and self.cm_now_idx is not None
            and hour_f >= self.morning_start_hour - 1e-4
            and not cm_now
        ):
            comfort_next = False

        if self.use_adaptive_holiday:
            n_occ_est = max(float(self.n_zones_total), self._max_occ_ever)
            hol_steps = int(np.clip(math.ceil(8.0 * 36.0 / max(n_occ_est, 18.0)), 4, 9))
            hol_offset = hol_steps * STEP_HR
        else:
            hol_offset = (
                self.holiday_detect_offset_hr
                if self.n_zones_total < 50
                else max(0.25, self.holiday_detect_offset_hr - 0.08)
            )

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

        eff_max_precond_hr = (
            self.bang_max_precond_hr if self.use_adaptive_bang_precond else self.max_precond_hr
        )
        if self.use_slab_precond:
            min_t_all = min(temps_now.values()) if temps_now else 294.0
            deep_thresh = (
                self.bang_slab_deep_thresh_k
                if self.use_adaptive_bang_precond
                else self.slab_deep_freeze_thresh_k
            )
            if min_t_all < self.comfort_lo - deep_thresh:
                eff_max_precond_hr = self.slab_max_precond_hr

        in_precond_window = (
            not in_occupied_window
            and not sched_holiday_soon
            and hrs_to_open is not None
            and hrs_to_open <= eff_max_precond_hr
        )

        gain_heat_mult = 1.0
        if (self.use_gain_step_model or self.use_two_node_observer) and cm_now:
            hrs_since_morn = hour_f - self.morning_start_hour
            if 0.0 <= hrs_since_morn < self.gain_heat_ramp_hr:
                gain_heat_mult = self.gain_heat_start_frac + (1.0 - self.gain_heat_start_frac) * (
                    hrs_since_morn / max(self.gain_heat_ramp_hr, 0.05)
                )

        occ_release_active = (
            self.use_thermal_occ_sensing
            and in_occupied_window
            and self._occ_leaving
            and not self._occ_sense_dead
            and occ > 0.0
            and bool(np.any(self._occ_released))
        )

        return {
            "obs": obs,
            "hour_f": hour_f,
            "day_i": day_i,
            "hour_next": hour_next,
            "day_next": day_next,
            "is_weekday_cur": is_weekday_cur,
            "is_weekday_next": is_weekday_next,
            "cm_now": cm_now,
            "occ": occ,
            "oat": oat,
            "t_water_cur": t_water_cur,
            "temps_now": temps_now,
            "w_elec": w_elec,
            "w_gas": w_gas,
            "depart_start_hr": depart_start_hr,
            "hrs_to_open": hrs_to_open,
            "in_occupied_window": in_occupied_window,
            "in_precond_window": in_precond_window,
            "gain_heat_mult": gain_heat_mult,
            "occ_release_active": occ_release_active,
        }

    def _solve_physics(
        self,
        st: dict[str, Any],
        hier_residual: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, float, dict[str, float | int]]:
        """Run the AHU/VAV/Boiler solver (optionally applying hierarchical residuals)."""
        obs = st["obs"]
        hour_f = st["hour_f"]
        day_i = st["day_i"]
        hour_next = st["hour_next"]
        cm_now = st["cm_now"]
        occ = st["occ"]
        oat = st["oat"]
        t_water_cur = st["t_water_cur"]
        temps_now = st["temps_now"]
        w_elec = st["w_elec"]
        w_gas = st["w_gas"]
        depart_start_hr = st["depart_start_hr"]
        hrs_to_open = st["hrs_to_open"]
        in_occupied_window = st["in_occupied_window"]
        in_precond_window = st["in_precond_window"]
        gain_heat_mult = st["gain_heat_mult"]
        occ_release_active = st["occ_release_active"]

        diag: dict[str, float | int] = {
            "mpc_wait_calls": 0,
            "mpc_wait_offs": 0,
        }

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        for r_idx in self.recirc_indices:
            continuous[r_idx] = 1.0

        if not in_occupied_window and not in_precond_window:
            self._ahu_mode = [0] * self.n_ahu
            for t_idx in self.all_zone_t_idxs:
                self._hvac_lag1[t_idx] = (False, 0.0, 295.0, 0.0)
            self._prev_tw_sp = self.swt_min
            self._prev_coil_any = False
            return continuous, discrete, self.swt_min, diag

        hrs_to_close = max(0.0, self.evening_start_hour - hour_next) if in_occupied_window else 99.0
        k_rem_eod = int(round(hrs_to_close / STEP_HR)) if in_occupied_window else 999
        in_eod_window = self.use_pontryagin_eod and in_occupied_window and (hrs_to_close <= self.eod_window_hr + 1e-4)
        eod_hyst_scale = float(np.clip(hrs_to_close / max(self.eod_coast_hr, 0.1), 0.0, 1.0))

        cool_gain_ff = 0.0
        if not self.use_gain_step_model and not self.use_two_node_observer:
            if in_occupied_window and (self.morning_start_hour + 0.02) <= hour_next <= (self.morning_start_hour + 0.20):
                cool_gain_ff = self.morning_gain_ff_k

        morn_pad_heat = 0.0
        morn_pad_cool = 0.0
        if self.use_newsvendor_margin and in_occupied_window:
            hrs_since_open = max(0.0, hour_next - self.morning_start_hour)
            if hrs_since_open < self.nv_morning_dur_hr:
                base_mp = self.nv_morning_pad_k * (1.0 - hrs_since_open / max(self.nv_morning_dur_hr, 0.05))
                morn_pad_heat = base_mp
                morn_pad_cool = (
                    (self.gain_cool_morn_pad_scale * base_mp)
                    if (self.use_gain_step_model or self.use_two_node_observer)
                    else base_mp
                )

        morning_cool_shift = 0.0
        if in_occupied_window and hour_next < 12.0 and (self._max_occ_today > 0.0 or hour_next > self.morning_start_hour + 0.2):
            diurnal_swing = max(0.0, self._max_oat_24h - self._min_oat_24h)
            if self.diurnal_precool_k > 0.0 and self._max_oat_24h > self.diurnal_oat_peak_thresh_k:
                hot_scale = float(np.clip((self._max_oat_24h - self.diurnal_oat_peak_thresh_k) / 6.0, 0.0, 1.0))
                swing_scale = float(np.clip((diurnal_swing - 4.0) / max(self.diurnal_swing_full_k, 1.0), 0.0, 1.0))
                cool_advantage = float(np.clip((self._max_oat_24h - oat) / 8.0, 0.25, 1.0))
                morning_cool_shift = max(
                    morning_cool_shift, self.diurnal_precool_k * hot_scale * swing_scale * cool_advantage
                )
            if self.tou_precool_k > 0.0 and self._max_oat_24h > 304.5 and hour_next >= self.tou_precool_start_hr:
                ramp = float(np.clip((hour_next - self.tou_precool_start_hr) / max(12.0 - self.tou_precool_start_hr, 0.5), 0.0, 1.0))
                morning_cool_shift = max(morning_cool_shift, self.tou_precool_k * ramp)

        if occ_release_active:
            self._occ_stats["released_zone_steps"] += int(np.sum(self._occ_released))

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
            zpos_arr = ahu["zpos_arr"]
            if hier_residual is not None:
                res_z = hier_residual[zpos_arr]
                res_ahu_wait = float(hier_residual[self.n_zones_total + k, 0])
                res_ahu_lh = float(hier_residual[self.n_zones_total + k, 1])
            else:
                res_z = None
                res_ahu_wait = 0.0
                res_ahu_lh = 0.0

            z_temps = np.array([temps_now[z["t_idx"]] for z in zones], dtype=np.float64)
            z_drifts_base = np.array([self._drift[z["t_idx"]] for z in zones], dtype=np.float64)
            use_gain_vec = (self.use_gain_step_model or self.use_two_node_observer) and cm_now
            z_gains = np.array(
                [self._gain_step[z["t_idx"]] if use_gain_vec else 0.0 for z in zones],
                dtype=np.float64,
            )
            z_drifts_cool = z_drifts_base + z_gains
            z_drifts_heat = z_drifts_base + gain_heat_mult * z_gains
            z_drifts = z_drifts_cool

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
            if in_occupied_window and res_ahu_lh != 0.0:
                hyst_mult = math.exp(self.ahu_hyst_log_scale * res_ahu_lh)
                eff_hyst_heat *= hyst_mult
                eff_hyst_cool *= hyst_mult

            z_lo = np.full(n_z, self.comfort_lo, dtype=np.float64)
            z_hi = np.full(n_z, self.comfort_hi, dtype=np.float64)
            if self.use_universal_kaggle_guards and in_occupied_window and cm_now and hour_f >= self.morning_start_hour + 0.10:
                for j, z in enumerate(zones):
                    if z["hsp_idx"] is not None and z["csp_idx"] is not None:
                        hsp = float(obs[z["hsp_idx"]])
                        csp = float(obs[z["csp_idx"]])
                        if 280.0 <= hsp < csp <= 310.0:
                            z_lo[j] = hsp
                            z_hi[j] = csp

            z_released = self._occ_released[zpos_arr] if occ_release_active else np.zeros(n_z, dtype=bool)
            z_active = ~z_released
            if occ_release_active and np.any(z_released):
                cold_rel = self.occ_release_cold_fri_k if (day_i == 4) else self.occ_release_cold_k
                z_lo_eff = np.where(z_released, z_lo - cold_rel, z_lo)
                z_hi_eff = np.where(z_released, z_hi + self.occ_release_warm_k, z_hi)
            else:
                z_lo_eff = z_lo
                z_hi_eff = z_hi

            if occ_release_active and self.occ_use_weighted_comfort:
                cap_w = max(1, self._occ_cap_est)
                rem_all = np.where(
                    ~self._occ_released,
                    np.maximum(1, np.minimum(cap_w, np.maximum(self._occ_arr_min - self._occ_dep_conf, cap_w - self._occ_dep_conf))),
                    0,
                )
                tot_w = float(max(int(np.sum(rem_all)), 1))
                z_weights = rem_all[zpos_arr].astype(np.float64) / tot_w
            else:
                z_weights = None

            if self.use_newsvendor_margin:
                if self.use_v10_tight_margin:
                    z_mlo = np.clip(self.v10_nv_base_lo + self.v10_nv_k_sigma * z_errs + morn_pad_heat, self.v10_nv_min_k, self.v10_nv_max_k)
                    if self.use_cool_tight_margin:
                        z_mhi = np.clip(self.cool_nv_base_hi + self.cool_nv_k_sigma * z_errs + morn_pad_cool, self.cool_nv_min_k, self.cool_nv_max_k)
                    else:
                        z_mhi = np.clip(self.nv_base_hi + self.nv_k_sigma * z_errs + morn_pad_cool, self.nv_min_k, self.nv_max_k)
                else:
                    z_mlo = np.clip(self.nv_base_lo + self.nv_k_sigma * z_errs + morn_pad_heat, self.nv_min_k, self.nv_max_k)
                    if self.use_cool_tight_margin:
                        z_mhi = np.clip(self.cool_nv_base_hi + self.cool_nv_k_sigma * z_errs + morn_pad_cool, self.cool_nv_min_k, self.cool_nv_max_k)
                    else:
                        z_mhi = np.clip(self.nv_base_hi + self.nv_k_sigma * z_errs + morn_pad_cool, self.nv_min_k, self.nv_max_k)
            else:
                z_mlo = np.full(n_z, self.margin_lo, dtype=np.float64)
                z_mhi = np.full(n_z, self.margin_hi, dtype=np.float64)

            if in_eod_window and k_rem_eod <= self.eod_margin_relax_steps:
                eod_m_scale = max(0.0, float(k_rem_eod - 1) / float(self.eod_margin_relax_steps))
                z_mlo = z_mlo * eod_m_scale
                z_mhi = z_mhi * eod_m_scale
            else:
                eod_m_scale = 1.0

            # Hierarchical Zone RL Hook: shift occupied comfort margins (bit-exact when res_z == 0)
            if in_occupied_window and res_z is not None:
                d_lo = self.zone_margin_scale_k * eod_m_scale * res_z[:, 0]
                d_hi = self.zone_margin_scale_k * eod_m_scale * res_z[:, 1]
                lo_mod = z_active & (d_lo != 0.0)
                hi_mod = z_active & (d_hi != 0.0)
                if np.any(lo_mod):
                    z_mlo = np.where(lo_mod, np.clip(z_mlo + d_lo, 0.02 * eod_m_scale, 1.0), z_mlo)
                if np.any(hi_mod):
                    z_mhi = np.where(hi_mod, np.clip(z_mhi + d_hi, 0.04 * eod_m_scale, 1.0), z_mhi)

            eff_cool_extra = self.cool_precond_extra_k if self.use_cool_tight_margin else self.precond_cool_extra_k

            if in_occupied_window:
                tgt_lo = np.where(z_released, z_lo_eff, z_lo_eff + z_mlo)
                tgt_hi = np.where(z_released, z_hi_eff, np.maximum(tgt_lo + 0.35, z_hi_eff - z_mhi - morning_cool_shift))
                if hour_next <= self.morning_start_hour + 0.02:
                    tgt_hi = np.where(z_released, z_hi_eff, np.minimum(tgt_hi, self.comfort_hi - z_mhi - eff_cool_extra))
                if (
                    self.use_economizer
                    and self.econ_flush_k > 0.0
                    and self._max_oat_24h > 304.5
                    and oat < self.comfort_hi - 3.0
                    and hour_next < 10.5
                ):
                    tgt_hi = np.maximum(tgt_lo + 0.35, np.minimum(tgt_hi, z_hi_eff - z_mhi - self.econ_flush_k))
            else:
                assert hrs_to_open is not None
                lead_shift_hr = self.ahu_lead_scale_hr * res_ahu_lh if res_ahu_lh != 0.0 else 0.0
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

                heat_extra = self.bang_precond_heat_extra_k if self.use_adaptive_bang_precond else self.precond_heat_extra_k
                cool_extra_pre = self.bang_precond_cool_extra_k if self.use_adaptive_bang_precool else eff_cool_extra
                final_heat_tgt = self.comfort_lo + (self.v10_nv_min_k if self.use_adaptive_bang_precond else self.margin_lo) + heat_extra
                final_cool_tgt = self.comfort_hi - (self.v10_nv_min_k if self.use_adaptive_bang_precool else self.margin_hi) - cool_extra_pre

                if self.use_adaptive_bang_precond:
                    heat_deficit = np.maximum(0.0, final_heat_tgt - z_temps)
                    excess_def = np.maximum(0.0, heat_deficit - self.bang_slab_deep_thresh_k)
                    slab_factor = 1.0 / (1.0 + self.slab_drag_coeff * ((excess_def / 14.0) ** self.slab_drag_power))
                    zone_heat_rate = np.clip(
                        self.bang_preheat_eff * raw_heat_rate_k_hr * slab_factor,
                        self.bang_preheat_min_rate_k_hr,
                        self.preheat_max_rate_k_hr,
                    )
                    ph_pad_vec = np.maximum(0.0, self.bang_preheat_lead_pad_hr + self._zone_lead_adj_hr[zpos_arr] + lead_shift_hr)
                    b_arr_h = self.bang_preheat_arrival_blend
                    heat_slack = np.maximum(0.0, hrs_to_open - ph_pad_vec) * zone_heat_rate
                elif self.use_slab_precond:
                    heat_deficit = np.maximum(0.0, final_heat_tgt - z_temps)
                    excess_def = np.maximum(0.0, heat_deficit - self.slab_deficit_thresh_k)
                    slab_factor = 1.0 / (1.0 + self.slab_drag_coeff * ((excess_def / 14.0) ** self.slab_drag_power))
                    zone_heat_rate = np.clip(
                        self.slab_preheat_eff * raw_heat_rate_k_hr * slab_factor,
                        self.slab_min_rate_k_hr,
                        self.preheat_max_rate_k_hr,
                    )
                    ph_pad = max(0.0, self.slab_preheat_lead_pad_hr + lead_shift_hr) if lead_shift_hr != 0.0 else self.slab_preheat_lead_pad_hr
                    b_arr_h = self.slab_preheat_arrival_blend
                    heat_slack = np.maximum(0.0, hrs_to_open - ph_pad) * zone_heat_rate
                else:
                    zone_heat_rate = np.clip(
                        self.preheat_eff * raw_heat_rate_k_hr,
                        self.preheat_min_rate_k_hr,
                        self.preheat_max_rate_k_hr,
                    )
                    ph_pad = max(0.0, self.preheat_lead_pad_hr + lead_shift_hr) if lead_shift_hr != 0.0 else self.preheat_lead_pad_hr
                    b_arr_h = self.preheat_arrival_blend
                    heat_slack = np.maximum(0.0, hrs_to_open - ph_pad) * zone_heat_rate

                q_cool_max_w = vav_qmax * AIR_RHO_CP * max(4.0, 297.0 - self.sat_min)
                hot_wall_drag = max(0.0, (oat - self.comfort_hi) / 25.0) * 0.6
                raw_cool_rate_k_hr = 12.0 * np.maximum(
                    0.25, (q_cool_max_w / z_gcaps) - np.maximum(0.0, z_drifts_cool) - hot_wall_drag
                )
                if self.use_adaptive_bang_precool:
                    zone_cool_rate = np.clip(
                        self.bang_precool_eff * raw_cool_rate_k_hr,
                        self.precool_min_rate_k_hr,
                        self.bang_precool_max_rate_k_hr,
                    )
                    pc_pad_vec = np.maximum(0.0, self.bang_precool_lead_pad_hr + self._zone_cool_lead_adj_hr[zpos_arr] + lead_shift_hr)
                    cool_slack = np.maximum(0.0, hrs_to_open - pc_pad_vec) * zone_cool_rate
                else:
                    zone_cool_rate = np.clip(
                        self.precool_eff * raw_cool_rate_k_hr,
                        self.precool_min_rate_k_hr,
                        self.precool_max_rate_k_hr,
                    )
                    pc_pad = max(0.0, self.precool_lead_pad_hr + lead_shift_hr) if lead_shift_hr != 0.0 else self.precool_lead_pad_hr
                    cool_slack = np.maximum(0.0, hrs_to_open - pc_pad) * zone_cool_rate

                heat_curve = final_heat_tgt - heat_slack
                cool_curve = final_cool_tgt + cool_slack
                eff_bang_cool_win = self.bang_max_precond_hr + max(0.0, lead_shift_hr)
                if (
                    self.use_adaptive_bang_precool
                    and not self.use_adaptive_bang_precond
                    and hrs_to_open > eff_bang_cool_win
                ):
                    cool_curve = np.maximum(cool_curve, np.maximum(z_temps, z_free_cool))

                heat_triggered = (final_heat_tgt - np.minimum(z_temps, z_free_heat)) > heat_slack
                cool_triggered = np.maximum(z_temps, z_free_cool) > cool_curve
                if np.any(heat_triggered):
                    self._precond_did_heat_today[zpos_arr[heat_triggered]] = True
                if np.any(cool_triggered):
                    self._precond_did_cool_today[zpos_arr[cool_triggered]] = True

                tgt_lo = np.where(
                    heat_triggered,
                    b_arr_h * heat_curve + (1.0 - b_arr_h) * final_heat_tgt,
                    heat_curve,
                )
                tgt_hi = np.where(
                    cool_triggered,
                    (self.preheat_arrival_blend * cool_curve + (1.0 - self.preheat_arrival_blend) * final_cool_tgt)
                    if self.use_smart_precond
                    else final_cool_tgt,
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
                    deep_t = self.bang_slab_deep_thresh_k if self.use_adaptive_bang_precond else self.slab_deep_freeze_thresh_k
                    if min_z < self.comfort_lo - deep_t:
                        base_p = self.bang_preheat_lead_pad_hr if self.use_adaptive_bang_precond else self.slab_preheat_lead_pad_hr
                        ph_p = max(0.0, base_p + lead_shift_hr) if lead_shift_hr != 0.0 else base_p
                        max_need_hr = float(np.max(np.maximum(0.0, final_heat_tgt - z_temps) / np.maximum(zone_heat_rate, 0.5))) + ph_p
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
                        boiler_precharge_target_k = self.boiler_min_active_k + oat_coldness * (
                            self.boiler_max_active_k - self.boiler_min_active_k
                        )

            heat_def = np.maximum(tgt_lo - z_temps, tgt_lo - z_free_heat)
            cool_def = np.maximum(z_temps - tgt_hi, z_free_cool - tgt_hi)
            max_heat_def = float(np.max(heat_def))
            max_cool_def = float(np.max(cool_def))

            min_z_pred = float(np.min(np.minimum(z_temps, z_free_heat)))
            if oat > self.hot_no_reheat_oat_k and min_z_pred >= float(np.min(z_lo_eff)):
                max_heat_def = 0.0

            prev_mode = self._ahu_mode[k]
            h_heat = eff_hyst_heat if (in_occupied_window and prev_mode in (1, 2)) else 0.0
            h_cool = eff_hyst_cool if (in_occupied_window and prev_mode in (-1, 2)) else 0.0

            need_heat = (max_heat_def + h_heat) > 0.0 and (
                oat <= self.hot_no_reheat_oat_k or bool(np.any(np.minimum(z_temps, z_free_heat) < z_lo_eff))
            )
            need_cool = (max_cool_def + h_cool) > 0.0
            if need_heat and need_cool:
                if max_heat_def <= 0.0:
                    need_heat = False
                if max_cool_def <= 0.0:
                    need_cool = False

            if not need_heat and not need_cool:
                if occ_release_active and not np.any(z_active):
                    self._occ_stats["empty_ahu_steps"] += 1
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
                        oat <= self.hot_no_reheat_oat_k or min(z_temps[j], z_free_heat[j]) < z_lo_eff[j]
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
                    if z_temps[j] > z_hi_eff[j] or z_free_cool[j] > z_hi_eff[j]:
                        t_nd = min(t_nd, z_hi_eff[j] - z_mhi[j])
                    t_nd = max(t_nd, z_lo_eff[j] + 0.30)
                    t_next_des_arr[j] = t_nd
                    q_cool_zones[j] = z_gcaps[j] * max(0.0, z_free_cool[j] - t_nd)
                elif z_action_type[j] == 1:
                    t_nd = z_free_heat[j] + self.step_damping * max(0.0, z_target[j] - z_free_heat[j])
                    if in_occupied_window and (z_temps[j] < z_lo_eff[j] or z_free_heat[j] < z_lo_eff[j]):
                        t_nd = max(t_nd, z_lo_eff[j] + (0.0 if z_released[j] else z_mlo[j]))
                    t_nd = min(t_nd, z_hi_eff[j] - 0.5)
                    t_next_des_arr[j] = t_nd

            if not need_cool:
                recirc = MAX_RECIRC
                t_sup_sp = self.sat_max
            elif self.use_exact_mixed_sat:
                recirc, t_sup_sp, _, _, _, _ = self._choose_sat_and_recirc_exact(
                    z_temps, z_free_heat, z_free_cool, z_gcaps, z_action_type,
                    t_next_des_arr, q_cool_zones, tgt_lo, tgt_hi, vav_qmax, ahu_max_flow,
                    oat, t_water_cur, w_elec, w_gas, need_heat, in_occupied_window,
                    z_lo_eval=z_lo_eff if occ_release_active else None,
                    z_hi_eval=z_hi_eff if occ_release_active else None,
                    z_weights=z_weights,
                )
            else:
                recirc, t_sup_sp = self._choose_cooling_sat_and_recirc_v7(
                    z_temps, oat, q_cool_zones, vav_qmax, ahu_max_flow, need_heat
                )

            if in_eod_window and self._step > 6:
                saved_eod_bias = self.eod_off_bias
                if res_ahu_lh != 0.0:
                    self.eod_off_bias = saved_eod_bias * (1.0 - self.ahu_eod_bias_scale * res_ahu_lh)
                try:
                    shut_eod = self._eod_should_shut_ahu(
                        k_rem_eod, occ, z_temps, z_drifts, z_bias_term, z_unc, z_gcaps,
                        z_action_type, t_next_des_arr, q_cool_zones, tgt_lo, tgt_hi,
                        vav_qmax, ahu_max_flow, recirc, t_sup_sp, oat, t_water_cur, w_elec, w_gas,
                        z_lo_eval=z_lo_eff if occ_release_active else None,
                        z_hi_eval=z_hi_eff if occ_release_active else None,
                        z_weights=z_weights,
                    )
                finally:
                    self.eod_off_bias = saved_eod_bias
                if shut_eod:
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

            if self.use_on_vs_wait_mpc and in_occupied_window and self._step > 6:
                lo_chk = z_lo_eff if occ_release_active else self.comfort_lo
                hi_chk = z_hi_eff if occ_release_active else self.comfort_hi
                if res_ahu_wait != 0.0:
                    eff_wait_bias = float(np.clip(self.mpc_wait_bias - self.ahu_wait_bias_scale * res_ahu_wait, 0.85, 1.25))
                    eff_wait_dev = float(
                        np.clip(
                            self.mpc_max_wait_dev_k + self.ahu_wait_dev_scale_k * max(0.0, res_ahu_wait),
                            0.0,
                            max(0.15, self.ahu_wait_dev_scale_k),
                        )
                    )
                else:
                    eff_wait_bias = self.mpc_wait_bias
                    eff_wait_dev = self.mpc_max_wait_dev_k

                if eff_wait_dev > 0.0:
                    all_safe_if_wait = (
                        bool(np.all((z_free_heat - z_unc) >= lo_chk - eff_wait_dev))
                        and bool(np.all((z_free_cool + z_unc) <= hi_chk + eff_wait_dev))
                        and bool(np.all(z_temps >= lo_chk - eff_wait_dev))
                        and bool(np.all(z_temps <= hi_chk + eff_wait_dev))
                    )
                else:
                    all_safe_if_wait = (
                        bool(np.all((z_free_heat - z_unc) >= lo_chk))
                        and bool(np.all((z_free_cool + z_unc) <= hi_chk))
                        and bool(np.all(z_temps >= lo_chk + 0.02))
                        and bool(np.all(z_temps <= hi_chk - 0.02))
                    )
                if all_safe_if_wait:
                    diag["mpc_wait_calls"] = int(diag["mpc_wait_calls"]) + 1
                    j_on = self._simulate_ahu_horizon_cost(
                        False, z_temps, z_drifts_heat, z_drifts_cool, z_bias_term, z_unc, z_gcaps, vav_qmax,
                        ahu_max_flow, tgt_lo, tgt_hi, recirc, t_sup_sp, oat, t_water_cur,
                        w_elec, w_gas, cool_gain_ff,
                        z_lo_eval=z_lo_eff if occ_release_active else None,
                        z_hi_eval=z_hi_eff if occ_release_active else None,
                        z_weights=z_weights,
                    )
                    j_wait = self._simulate_ahu_horizon_cost(
                        True, z_temps, z_drifts_heat, z_drifts_cool, z_bias_term, z_unc, z_gcaps, vav_qmax,
                        ahu_max_flow, tgt_lo, tgt_hi, recirc, t_sup_sp, oat, t_water_cur,
                        w_elec, w_gas, cool_gain_ff,
                        z_lo_eval=z_lo_eff if occ_release_active else None,
                        z_hi_eval=z_hi_eff if occ_release_active else None,
                        z_weights=z_weights,
                    )
                    if eff_wait_bias * j_wait < j_on:
                        diag["mpc_wait_offs"] = int(diag["mpc_wait_offs"]) + 1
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

            if (
                self.use_sparse_pulse_sleep
                and occ_release_active
                and not in_eod_window
                and self._step > 6
                and np.any(z_released)
                and np.any(z_active)
            ):
                z_action_type, t_next_des_arr, q_cool_zones, did_pulse = self._try_sparse_pulse_sleep(
                    z_temps, z_free_heat, z_free_cool, z_drifts, z_bias_term, z_gcaps,
                    z_action_type, t_next_des_arr, q_cool_zones, tgt_lo, tgt_hi,
                    z_lo_eff, z_hi_eff, z_active,
                    z_weights if z_weights is not None else np.where(z_active, 1.0 / self.n_zones_total, 0.0),
                    vav_qmax, ahu_max_flow, recirc, t_sup_sp, oat, t_water_cur,
                    w_elec, w_gas, need_heat, need_cool, k_rem_eod,
                )
                if did_pulse:
                    self._occ_stats["sparse_pulse_steps"] += 1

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
                    if t_no_rh < tgt_lo[j] and (oat <= self.hot_no_reheat_oat_k or t_no_rh < z_lo_eff[j]):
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

        tw_sp_out = self.swt_min
        if any_heating_needed and reheat_entries:
            max_cw = max(e[1] for e in reheat_entries)
            dp_bar = float(np.clip((max_cw / WATER_CAP_PER_SQRT_BAR) ** 2, self.min_dp_bar, self.dp_max))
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

            if self.use_opt_boiler_dp_eod or self.use_exact_boiler_ashp_v10:
                b_tgt_dp = self.v10_boiler_target_dp_bar if self.use_exact_boiler_ashp_v10 else self.opt_boiler_target_dp_bar
                b_min_hw = self.v10_boiler_min_heavy_w if self.use_exact_boiler_ashp_v10 else self.opt_boiler_min_heavy_w
                b_max_tau = self.v10_boiler_max_tau_hr if self.use_exact_boiler_ashp_v10 else self.opt_boiler_max_tau_hr
                b_eod_hr = self.v10_boiler_eod_hr if self.use_exact_boiler_ashp_v10 else self.opt_boiler_eod_hr

                if self._is_ashp:
                    tw_req = self.boiler_max_active_k
                elif in_occupied_window:
                    cw_hi = WATER_CAP_PER_SQRT_BAR * math.sqrt(19.5)
                    min_tw_load = max_q_coil_t_sup + (max_required_q_coil_w / cw_hi) + 1.0
                    cw_low_dp = WATER_CAP_PER_SQRT_BAR * math.sqrt(max(1.0, b_tgt_dp))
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
                    tau_discharge_hr = charge_j / (max(sustained_load_w, 1.0) * 3600.0)
                    sum_cw = sum(e[1] for e in reheat_entries)
                    p_pump_cur_w = (sum_cw / WATER_RHO_CP) * (dp_bar * 1e5) / PUMP_EFF
                    dp_ratio = min(1.0, b_tgt_dp / max(dp_bar, 0.1))
                    p_pump_saved_w = p_pump_cur_w * max(0.0, 1.0 - (dp_ratio ** 1.5))
                    q_tank_loss_extra_w = 6.3 * dtw_charge
                    if hrs_to_close <= b_eod_hr or usable_tank_j >= self.opt_boiler_discharge_ratio * est_rem_j:
                        tw_req = min_tw_load
                    elif (
                        self._max_occ_today > 0.0
                        and occ > 0.0
                        and hour_next >= self.morning_start_hour + 0.50
                        and sustained_load_w >= b_min_hw
                        and dp_bar >= b_tgt_dp + 1.5
                        and tau_discharge_hr <= b_max_tau
                        and sustained_rem_j >= 1.5 * charge_j
                        and (w_elec * p_pump_saved_w >= 2.5 * w_gas * q_tank_loss_extra_w)
                    ):
                        tw_req = tw_low_dp
                    else:
                        tw_req = min(tw_req, max(min_tw_load + 1.5, t_water_cur))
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
            self._prev_coil_any = True
            tw_sp_out = tw_sp

        elif need_boiler_precharge:
            discrete[self.water_discrete_idx] = 0
            tw_pre = float(np.clip(boiler_precharge_target_k, self.boiler_min_active_k, self.boiler_max_active_k))
            if self.water_temp_act_idx is not None:
                continuous[self.water_temp_act_idx] = self._to_norm(tw_pre, self.swt_min, self.swt_max)
            if self.water_dp_act_idx is not None:
                continuous[self.water_dp_act_idx] = -1.0
            self._prev_tw_sp = tw_pre
            self._prev_coil_any = False
            tw_sp_out = tw_pre
        else:
            discrete[self.water_discrete_idx] = 0
            if self.water_temp_act_idx is not None:
                continuous[self.water_temp_act_idx] = -1.0
            if self.water_dp_act_idx is not None:
                continuous[self.water_dp_act_idx] = -1.0
            self._prev_tw_sp = self.swt_min
            self._prev_coil_any = False
            tw_sp_out = self.swt_min

        return continuous, discrete, tw_sp_out, diag

    def prepare_step(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Chạy Bộ quan sát 2 nút trên `obs` và trả về `(features_14D, active_action_mask)`."""
        st = self._run_observer_phase(obs)
        feats = self._build_features(
            obs=obs,
            temps_now=st["temps_now"],
            hour_next=st["hour_next"],
            is_weekday_next=st["is_weekday_next"],
            in_occupied_window=st["in_occupied_window"],
            in_precond_window=st["in_precond_window"],
            cm_now=st["cm_now"],
            occ=st["occ"],
            oat=st["oat"],
            occ_release_active=st["occ_release_active"],
            gain_heat_mult=st["gain_heat_mult"],
        )
        mask = np.zeros((self.n_rl_rows, 2), dtype=bool)
        if st["in_occupied_window"]:
            released = self._occ_released if st["occ_release_active"] else np.zeros(self.n_zones_total, dtype=bool)
            active_z = ~released
            mask[:self.n_zones_total, 0] = active_z
            mask[:self.n_zones_total, 1] = active_z
            for ahu in self.ahus:
                if np.any(active_z[ahu["zpos_arr"]]):
                    mask[self.n_zones_total + ahu["k"], :] = True
        elif st["in_precond_window"]:
            mask[self.n_zones_total:, 1] = True
        self._pending = {"st": st, "mask": mask}
        return feats, mask

    def apply_residual(self, residual: np.ndarray | None) -> dict[str, np.ndarray]:
        """Giải bộ tối ưu vật lý kèm tham số chiến lược RL và đồng bộ lại Bộ quan sát 2 nút."""
        if self._pending is None:
            raise RuntimeError("Call prepare_step(obs) before apply_residual(residual)")
        pend = self._pending
        self._pending = None
        st = pend["st"]
        mask = pend["mask"]

        if residual is None:
            res = np.zeros((self.n_rl_rows, 2), dtype=np.float64)
        else:
            res = np.asarray(residual, dtype=np.float64)
            if res.shape != (self.n_rl_rows, 2):
                raise ValueError(f"Expected residual shape {(self.n_rl_rows, 2)}, got {res.shape}")
            res = np.where(mask, np.clip(np.nan_to_num(res, nan=0.0), -1.0, 1.0), 0.0)

        active_ch = int(np.count_nonzero(mask))
        attempted = int(np.count_nonzero(res))
        has_nonzero = attempted > 0
        continuous, discrete, tw_sp_out, diag = self._solve_physics(st, res if has_nonzero else None)
        eff_diff = float(np.abs(res).sum())
        sat_masked = int(np.count_nonzero(mask & (np.abs(res) >= 0.999)))

        if self.use_two_node_observer:
            self._record_action_for_2node(
                st["obs"], continuous, discrete, st["oat"], st["t_water_cur"], tw_sp_out, st["cm_now"]
            )

        self.last_step_diagnostics = {
            "available_channels": active_ch,
            "attempted_channels": attempted,
            "saturation_masked_channels": sat_masked,
            "total_abs_action_diff": eff_diff,
            "mpc_wait_calls": int(diag["mpc_wait_calls"]),
            "mpc_wait_offs": int(diag["mpc_wait_offs"]),
        }
        return {"continuous_action": continuous, "discrete_action": discrete}

    def get_action(self, obs: np.ndarray, actor: Any | None = None) -> dict[str, np.ndarray]:
        """API 1 lệnh cho suy luận (tương thích hoàn toàn với Kaggle Server)."""
        feats, mask = self.prepare_step(obs)
        if actor is not None and np.any(mask):
            residual = actor(feats)
        else:
            residual = None
        return self.apply_residual(residual)
