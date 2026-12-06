"""Ngày 7 (Châu) — soi TOÀN BỘ hiệu chỉnh VAV của residual PPO (mọi phòng × mọi bước), không chỉ vài ca.

Mỗi bước, mỗi phòng: lệnh PID (damper, reheat), lệnh sau residual, phần sửa hiệu dụng (sau clip), nhiệt độ phòng,
dải setpoint, AHU bật?, nhiệt độ gió cấp AHU, số người toàn tòa. Phân loại mỗi lần sửa (|Δ| > 0.005):
  - AHU tắt          → sửa vô ích (không có gió, reheat không tác dụng)
  - phòng LẠNH (< heat sp): reheat ↑ = đúng hướng; damper ↑ đúng nếu gió cấp ấm hơn phòng
  - phòng NÓNG (> cool sp): reheat ↓ = đúng; damper ↑ đúng nếu gió cấp lạnh hơn phòng
  - trong dải        → "tiết kiệm" nếu giảm (bớt gió/reheat), "tốn thêm" nếu tăng
Ra: ~/kaggle/out/day7/probe_<tên>_<kịch bản>.parquet + probe_summary.csv
  python day7_vav_probe.py
"""
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_validate_dev as rv  # noqa: E402
from e2a_residual_policy import E2aResidual  # noqa: E402

OUT = rv.OUT / "day7"
STEPS = 2016
SCEN = rv.SPLITS["val_fast"]
ACTORS = {"e2a_ck075": "e2a/actor_0075.json", "e2b02_ck100": "e2b/e2b_mean_0.2/actor_0100.json",
          "e2b04_ck025": "e2b/e2b_mean_0.4/actor_0025.json"}
SCALE = {"e2a_ck075": 0.2, "e2b02_ck100": 0.2, "e2b04_ck025": 0.4}
THR = 0.005


class Probe(E2aResidual):
    def __init__(self, meta, spec, **kw):
        super().__init__(meta, spec, **kw)
        full = np.full(self.avail.shape, -1, dtype=np.intp)
        full[self.avail] = self.aidx
        self.aidx_full = full

    def get_action(self, obs):
        base = super(E2aResidual, self).get_action(obs)  # PID thuần
        self.last_base = np.asarray(base["continuous_action"], dtype=np.float64).copy()
        self.last_disc = np.asarray(base["discrete_action"]).copy()
        out = self._apply(obs, base)
        self.last_final = np.asarray(out["continuous_action"], dtype=np.float64).copy()
        return out

    def _apply(self, obs, base):
        if self.actor is None or self.delta_scale == 0:
            return base
        feat = (np.asarray(obs)[self.zidx] * self.t_std + self.t_mean).reshape(-1, 1)
        off = self.delta_scale * self.actor(feat)[self.avail].astype(np.float64)
        c = np.array(base["continuous_action"], copy=True)
        c[self.aidx] = np.clip(c[self.aidx] + off, -1.0, 1.0)
        return {**base, "continuous_action": c}


def run(args):
    name, sc = args
    env, meta = rv.load_env(sc, None)
    dn = rv.denorm_fn(meta)
    f = meta["observation_field_names"]
    idx = {n: i for i, n in enumerate(f)}
    pol = Probe(meta, env.action_spec(), actor=ACTORS[name], delta_scale=SCALE[name])
    rooms = [f[i].removesuffix("_zone_air_temperature_sensor").replace("VAV_", "room_") for i in pol.zidx]
    ahu_of = {r: a for a, rs in meta["ahu_zone_assignments"].items() for r in rs}
    ahus = sorted(meta["ahu_zone_assignments"])
    rows = []
    obs, _ = env.reset()
    try:
        for t in range(STEPS):
            a = pol.get_action(obs)
            sat = {k: dn(f"ahs_{k}_supply_air_temperature_sensor", float(obs[idx[f"ahs_{k}_supply_air_temperature_sensor"]]))
                   for k in ahus if f"ahs_{k}_supply_air_temperature_sensor" in idx}
            run_ = {k: dn(f"ahs_{k}_supervisor_run_command", float(obs[idx[f"ahs_{k}_supervisor_run_command"]])) > 0.5
                    for k in ahus if f"ahs_{k}_supervisor_run_command" in idx}
            temps = np.asarray(obs)[pol.zidx] * pol.t_std + pol.t_mean
            obs, reward, term, trunc, _ = env.step({"continuous_action": np.asarray(a["continuous_action"], np.float32),
                                                    "discrete_action": np.asarray(a["discrete_action"], np.int32)})
            info, resp = env.get_reward_info_and_response()
            zi = info.zone_reward_infos
            for r, room in enumerate(rooms):
                ai = (int(pol.aidx_full[r, 0]), int(pol.aidx_full[r, 1]))
                k = ahu_of.get(room)
                z = zi.get(room)
                rows.append((t, room, k, run_.get(k, False), sat.get(k, np.nan), temps[r],
                             z.heating_setpoint_temperature if z else np.nan, z.cooling_setpoint_temperature if z else np.nan,
                             z.average_occupancy if z else np.nan,
                             *(pol.last_base[i] if i >= 0 else np.nan for i in ai),
                             *(pol.last_final[i] if i >= 0 else np.nan for i in ai), float(reward)))
            if term or trunc:
                break
    finally:
        env.close()
    d = pd.DataFrame(rows, columns=["step", "room", "ahu", "ahu_on", "sat_k", "temp_k", "heat_sp", "cool_sp", "zone_occ",
                                    "base_damper", "base_reheat", "fin_damper", "fin_reheat", "reward"])
    d.to_parquet(OUT / f"probe_{name}_{sc.replace('/', '__')}.parquet", index=False)
    return classify(d, name, sc)


def classify(d, name, sc):
    d = d.copy()
    d["dd"] = d.fin_damper - d.base_damper
    d["dr"] = d.fin_reheat - d.base_reheat
    cold, hot = d.temp_k < d.heat_sp, d.temp_k > d.cool_sp
    inb = ~cold & ~hot
    warm_air = d.sat_k > d.temp_k
    out = {"policy": name, "scenario": sc, "zone_steps": len(d)}
    for ch, col in (("reheat", "dr"), ("damper", "dd")):
        m = d[col].abs() > THR
        out[f"{ch}_edit_pct"] = m.mean() * 100
        out[f"{ch}_mean_abs"] = d[col].abs().mean()
        out[f"{ch}_off_ahu_pct"] = (m & ~d.ahu_on).sum() / max(m.sum(), 1) * 100
        on = m & d.ahu_on
        if ch == "reheat":
            right = (cold & (d.dr > 0)) | (hot & (d.dr < 0))
            wrong = (cold & (d.dr < 0)) | (hot & (d.dr > 0))
        else:
            heat_dir = np.where(warm_air, 1, -1)       # damper ↑ làm phòng ấm lên nếu gió cấp ấm hơn
            right = (cold & (np.sign(d.dd) == heat_dir)) | (hot & (np.sign(d.dd) == -heat_dir))
            wrong = (cold & (np.sign(d.dd) == -heat_dir)) | (hot & (np.sign(d.dd) == heat_dir))
        n_out = (on & ~inb).sum()
        out[f"{ch}_outband_right_pct"] = (on & right).sum() / max(n_out, 1) * 100
        out[f"{ch}_outband_wrong_pct"] = (on & wrong).sum() / max(n_out, 1) * 100
        n_in = (on & inb).sum()
        out[f"{ch}_inband_save_pct"] = (on & inb & (d[col] < 0)).sum() / max(n_in, 1) * 100
        out[f"{ch}_inband_spend_pct"] = (on & inb & (d[col] > 0)).sum() / max(n_in, 1) * 100
        out[f"{ch}_share_inband_pct"] = n_in / max(on.sum(), 1) * 100
        out[f"{ch}_base_sat_pct"] = (d[f"base_{ch}"].abs() >= 0.99).mean() * 100
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(n, s) for n in ACTORS for s in SCEN]
    with ProcessPoolExecutor(12, mp_context=mp.get_context("fork")) as pool:
        rows = list(pool.map(run, jobs))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "probe_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.2f}".format):
        print(df.drop(columns="zone_steps").to_string(index=False))
        print(df.groupby("policy").mean(numeric_only=True).drop(columns="zone_steps").T.to_string())


if __name__ == "__main__":
    main()
