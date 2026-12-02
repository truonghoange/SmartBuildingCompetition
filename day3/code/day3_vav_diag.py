"""Ngày 3 (Châu) — chẩn đoán từng VAV (chỉ Dev): phòng lạnh/nóng kinh niên do bão hòa phần cứng hay do logic?

Mỗi bước, mỗi VAV ghi: damper (thực), reheat (thực), lưu lượng gió nhận được, tỷ lệ bị AHU cắt lưu lượng,
hiệu suất coil (chưa/đã chặn trần xả 308,15 K), nhiệt độ gió xả vào phòng, công suất reheat, nhiệt vào phòng.
Bộ chấm giống run_validate_dev.py (không đổi reward). Bảng tĩnh: lưu lượng tối đa, hệ số reheat, phòng phục vụ.

Chạy: python day3_vav_diag.py [--steps 8640] [--workers 6]
Ra  : ~/kaggle/out/day3/vav/<policy>/vav_<kịch bản>.parquet, steps_<kịch bản>.csv.gz, static_<kịch bản>.csv
"""
import argparse
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_validate_dev as rv  # noqa: E402

SCEN = ["building_train_2/phoenix_6", "building_train_2/fairbanks_2"]
DOUT = rv.OUT / "day3" / "vav"
AIR = None


def run(scenario, policy_name, steps):
    from smart_buildings.smart_control.simulator import constants as C
    env, meta = rv.load_env(scenario)
    hvac = env.building.simulator.hvac
    vids = sorted(hvac.vavs)
    static = pd.DataFrame([{
        "vav": v, "zones": "|".join(hvac.get_zones_for_vav(v)) if hasattr(hvac, "get_zones_for_vav") else "",
        "ahu": hvac.vavs[v].air_handler.device_id(), "max_air_flow_rate": hvac.vavs[v].max_air_flow_rate,
        "reheat_max_water_flow_factor": hvac.vavs[v]._reheat_max_water_flow_factor,
        "min_damper": hvac.vavs[v].min_damper_setting,
        "max_discharge_k": hvac.vavs[v]._max_discharge_air_temperature} for v in vids])
    rows, srows = [], []
    try:
        policy = rv.initialize_policy(rv.POLICIES[policy_name], meta, env.action_spec())
        obs, _ = env.reset()
        for t in range(steps):
            a = policy.get_action(obs)
            obs, reward, term, trunc, _ = env.step({
                "continuous_action": np.asarray(a["continuous_action"], dtype=np.float32),
                "discrete_action": np.asarray(a["discrete_action"], dtype=np.int32)})
            info, resp = env.get_reward_info_and_response()
            wt = hvac.hot_water_system.supply_water_temperature_sensor
            zi = info.zone_reward_infos
            srows.append({"step": t, "reward": float(reward), "occupied": int(resp.total_occupancy > 0),
                          "water_temp_c": wt - 273.15})
            for v in vids:
                x = hvac.vavs[v]
                sat = x.air_handler.supply_air_temperature_sensor
                eff_raw = x._reheat_effectiveness()
                eff = x._reheat_effectiveness(sat, wt)
                z = zi.get(x._zone_id)
                rows.append((t, v, x.damper_setting, x.reheat_valve_setting, x.flow_rate_demand,
                             x.supply_air_flow_ratio, eff_raw, eff,
                             x.compute_zone_supply_temp(sat, wt) - 273.15 if x.damper_setting > 0 else np.nan,
                             x.compute_reheat_energy_rate(sat, wt), sat - 273.15,
                             int(x.air_handler.run_command.value) if hasattr(x.air_handler.run_command, "value") else -1,
                             z.zone_air_temperature - 273.15 if z else np.nan,
                             z.heating_setpoint_temperature - 273.15 if z else np.nan,
                             z.cooling_setpoint_temperature - 273.15 if z else np.nan))
            if term or trunc:
                break
    finally:
        env.close()
    cols = ["step", "vav", "damper", "reheat", "flow", "flow_ratio", "eff_raw", "eff", "discharge_c", "reheat_w",
            "sat_c", "ahu_run", "zone_temp_c", "heat_sp_c", "cool_sp_c"]
    df = pd.DataFrame(rows, columns=cols)
    for c in cols[2:]:
        if df[c].dtype == np.float64:
            df[c] = df[c].astype(np.float32)
    return df, pd.DataFrame(srows), static


def job(args):
    scenario, policy, steps = args
    t0 = time.time()
    df, sdf, static = run(scenario, policy, steps)
    tag = scenario.replace("/", "__")
    out = DOUT / policy
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / f"vav_{tag}.parquet", index=False)
    sdf.to_csv(out / f"steps_{tag}.csv.gz", index=False)
    static.to_csv(DOUT / f"static_{tag}.csv", index=False)
    return scenario, policy, abs(sdf.reward.mean()), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    assert set(SCEN) <= set(rv.DEV)
    jobs = [(s, p, a.steps) for s in SCEN for p in rv.POLICIES
            if not (DOUT / p / f"vav_{s.replace('/', '__')}.parquet").exists()]
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool:
        for f in as_completed([pool.submit(job, j) for j in jobs]):
            s, p, lb, w = f.result()
            print(f"{s:30s} {p:15s} LB={lb:.5f} ({w / 60:.1f} phút)", flush=True)


if __name__ == "__main__":
    main()
