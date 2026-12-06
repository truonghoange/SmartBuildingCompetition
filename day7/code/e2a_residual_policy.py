"""Ngày 6 (Châu) — PID_best (Precondition60PID) + residual VAV từ actor PPO E2a (NumPy), giao diện (meta, action_spec).

Tái lập đúng ResidualEnvWrapper + NumpyInferenceActor của Hoàng (team_hvac/rl/{wrapper,numpy_actor,features}.py):
  feature = nhiệt độ phòng (K) = obs[zone_temp_indices]·std + mean
  residual = tanh-MLP(feature) shape (phòng, 2) → cột 0 damper, cột 1 reheat
  lệnh VAV = clip(lệnh PID + delta_scale·residual, −1, 1); kênh khác giữ nguyên.
Tham số (JSON): {"actor": "<đường dẫn actor_XXXX.json>", "delta_scale": 0.2}
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "chien_day4"))
from controllers.rule_pid import Precondition60PID  # noqa: E402


class _Actor:
    def __init__(self, path):
        a = json.loads(Path(path).read_text())
        assert a["version"] == 1
        self.m, self.s = np.float32(a["temperature_mean"]), np.float32(a["temperature_std"])
        self.layers = [(np.asarray(l["weight"], np.float32), np.asarray(l["bias"], np.float32)) for l in a["layers"]]

    def __call__(self, f):
        x = (np.asarray(f, np.float32) - self.m) / self.s
        for w, b in self.layers:
            x = np.tanh(x @ w.T + b)
        return x


class E2aResidual(Precondition60PID):
    def __init__(self, building_meta_data, action_spec, actor=None, delta_scale=0.2):
        super().__init__(building_meta_data, action_spec)
        self.actor = _Actor(Path.home() / "kaggle" / actor) if actor else None
        self.delta_scale = float(delta_scale)
        meta = building_meta_data
        self.zidx = np.asarray(meta["zone_temp_indices"], dtype=np.intp)
        st = meta["observation_normalization_metadata"]["zone_air_temperature_sensor"]
        self.t_mean, self.t_std = st["sample_mean"], st["sample_std"]
        fields, za = meta["observation_field_names"], meta["zone_action_indices"]
        ai = np.full((len(self.zidx), 2), -1, dtype=np.intp)
        for r, oi in enumerate(self.zidx):
            dev = fields[oi].removesuffix("_zone_air_temperature_sensor")
            acts = za.get(dev, {})
            ai[r, 0] = acts.get("supply_air_damper_percentage_command", -1)
            ai[r, 1] = acts.get("reheat_valve_percentage_command", -1)
        self.avail = ai >= 0
        self.aidx = ai[self.avail]

    def get_action(self, obs):
        base = super().get_action(obs)
        if self.actor is None or self.delta_scale == 0:
            return base
        feat = (np.asarray(obs)[self.zidx] * self.t_std + self.t_mean).reshape(-1, 1)
        off = self.delta_scale * self.actor(feat)[self.avail].astype(np.float64)
        if not np.count_nonzero(off):
            return base
        c = np.array(base["continuous_action"], copy=True)
        c[self.aidx] = np.clip(c[self.aidx] + off, -1.0, 1.0)
        return {**base, "continuous_action": c}
