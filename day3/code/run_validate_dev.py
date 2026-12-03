"""Chạy bổ sung để validate (chỉ tập DEV): log thiết bị HVAC + độ bền theo seed.

Bộ chấm giống hệt run_baselines_8640.py (khớp run_policy() của BTC). Chỉ THÊM cột log:
  - nhiệt độ ngoài trời, AHU bật/tắt, áp suất quạt, lưu lượng gió ngoài / gió cấp, nhiệt độ gió cấp,
    nhiệt độ nước nóng, công suất quạt / làm lạnh / đốt gas / bơm
  - từng phòng: độ mở damper, reheat (0..1)
Lượt "seed": đổi seed người đến/về + đối lưu bằng gin (chỉ để phân tích độ bền).

Chạy:  python run_validate_dev.py [--workers 12] [--steps 8640]
"""
import argparse
import json
import multiprocessing as mp
import os
import re
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

STARTER_KIT = Path.home() / "kaggle" / "starter-kit"
SCENARIOS = STARTER_KIT / "smart_buildings" / "training_scenarios"
OUT = Path.home() / "kaggle" / "out"
VOUT = OUT / "validate"
os.chdir(STARTER_KIT)
sys.path.insert(0, str(STARTER_KIT))

from smart_buildings.evaluate import (create_building_meta_data, get_action_indices,  # noqa: E402
                                      initialize_policy, load_hybrid_environment)
from smart_buildings.baselines.fixed_setpoint import FixedSetpointPolicy  # noqa: E402
from smart_buildings.baselines.pid import PIDPolicy  # noqa: E402
from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy  # noqa: E402

POLICIES = {"fixed_setpoint": FixedSetpointPolicy, "pid": PIDPolicy, "pid_water": PIDWaterResetPolicy}
FIELDS = ("agent_reward_value", "total_occupancy",
          "normalized_productivity_regret", "normalized_energy_cost", "normalized_carbon_emission",
          "productivity_weight", "energy_cost_weight", "carbon_emission_weight",
          "electricity_energy_cost", "natural_gas_energy_cost", "carbon_emitted")
K0 = 273.15
SPLITS = json.load(open(OUT / "splits.json"))
DEV = SPLITS["dev"]
SEED_SCENARIOS = ["building_train_1/fairbanks_1", "building_train_1/singapore_8", "building_train_1/denver_7"]
SEEDS = [101, 202, 303]


def load_env(scenario, seed=None):
    directory = SCENARIOS / scenario
    gin_path = directory / "config.gin"
    tmp = None
    if seed is not None:
        text = gin_path.read_text()
        text, n = re.subn(r"StochasticConvectionSimulator\.seed = \d+",
                          f"StochasticConvectionSimulator.seed = {seed}", text)
        assert n == 1, "Không thấy seed đối lưu"
        text, n = re.subn(r"(randomized_occupancy/RandomizedArrivalDepartureOccupancy:\n)",
                          rf"\1  seed = {seed}\n", text)
        assert n == 1, "Không thấy khối occupancy"
        tmp = tempfile.NamedTemporaryFile("w", suffix=".gin", delete=False)
        tmp.write(text); tmp.close()
        gin_path = Path(tmp.name)
    env = load_hybrid_environment(gin_path)
    if tmp:
        os.unlink(tmp.name)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    return env, create_building_meta_data(env, directory)


def denorm_fn(meta):
    """Quan sát của env là giá trị THÔ (K, Pa, m3/s) — đã kiểm tra: không chuẩn hóa."""
    return lambda name, value: value


def decompose(r):
    w = r["productivity_weight"] + r["energy_cost_weight"] + r["carbon_emission_weight"]
    return {"comfort": r["productivity_weight"] * r["normalized_productivity_regret"] / w,
            "energy": -r["energy_cost_weight"] * r["normalized_energy_cost"] / w,
            "carbon": -r["carbon_emission_weight"] * r["normalized_carbon_emission"] / w}


def room_geometry(env, meta):
    """Diện tích (số ô) và số ô giáp tường ngoài của từng phòng + AHU phục vụ."""
    b = env.building.simulator.building
    ct = b.cv_type
    ext = ct == "exterior_space"
    near_ext = np.zeros_like(ext)                      # ô cách không gian ngoài trời <= 2 ô
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            near_ext |= np.roll(np.roll(ext, dx, 0), dy, 1)
    ahu_of = {room: ahu for ahu, rooms in meta["ahu_zone_assignments"].items() for room in rooms}
    rows = []
    for room, cells in b.room_dict.items():
        if not room.startswith("room_"):
            continue
        idx = tuple(np.array(cells).T)
        rows.append({"zone": room, "area_cells": len(cells),
                     "exterior_cells": int(near_ext[idx].sum()),
                     "ahu": ahu_of.get(room, ahu_of.get(room.replace("room_", "VAV_"), "?"))})
    g = pd.DataFrame(rows)
    g["exterior_ratio"] = g.exterior_cells / g.area_cells
    return g


def run(scenario, policy_name, steps, seed):
    env, meta = load_env(scenario, seed)
    names = meta["observation_field_names"]
    idx = {n: i for i, n in enumerate(names)}
    dn = denorm_fn(meta)
    ahus = sorted({n.split("_")[1] + "_" + n.split("_")[2] for n in names if n.startswith("ahs_")})
    obs_cols = {k: [f"ahs_{a}_{k}" for a in ahus if f"ahs_{a}_{k}" in idx] for k in (
        "outside_air_temperature_sensor", "supervisor_run_command", "supply_air_static_pressure_sensor",
        "outside_air_flowrate_sensor", "supply_air_flowrate_sensor", "supply_air_temperature_sensor")}
    hws = [n for n in ("hws_supply_water_temperature_sensor", "hws_supply_water_temperature_setpoint") if n in idx]
    ai = get_action_indices(env)
    zones = sorted(ai["zone_action_indices"])
    z_damp = np.array([ai["zone_action_indices"][z]["supply_air_damper_percentage_command"] for z in zones])
    z_reh = np.array([ai["zone_action_indices"][z]["reheat_valve_percentage_command"] for z in zones])
    i_sin, i_cos, i_now = idx["hod_sin_000"], idx["hod_cos_000"], idx.get("comfort_mode_now")
    geo = room_geometry(env, meta) if seed is None else None
    rows, zarr, zone_ids = [], [], None
    try:
        policy = initialize_policy(POLICIES[policy_name], meta, env.action_spec())
        obs, _ = env.reset()
        for t in range(steps):
            hour = float(np.arctan2(obs[i_sin], obs[i_cos]) / (2 * np.pi) * 24 % 24)
            o = {k: np.array([dn(n, float(obs[idx[n]])) for n in v]) for k, v in obs_cols.items()}
            hw = {n: dn(n, float(obs[idx[n]])) for n in hws}
            a = policy.get_action(obs)
            ca = np.asarray(a["continuous_action"], dtype=np.float32)
            action = {"continuous_action": ca, "discrete_action": np.asarray(a["discrete_action"], dtype=np.int32)}
            obs, reward, term, trunc, _ = env.step(action)
            info, resp = env.get_reward_info_and_response()
            r = {k: float(getattr(resp, k)) for k in FIELDS}
            zi = info.zone_reward_infos
            if zone_ids is None:
                zone_ids = sorted(zi.keys())
            z = np.array([[zi[k].zone_air_temperature, zi[k].heating_setpoint_temperature,
                           zi[k].cooling_setpoint_temperature, zi[k].average_occupancy] for k in zone_ids])
            dev = np.maximum(0.0, np.maximum(z[:, 0] - z[:, 2], z[:, 1] - z[:, 0]))
            damp, reh = (ca[z_damp] + 1) / 2, (ca[z_reh] + 1) / 2
            zarr.append(np.column_stack([z, dev]))
            ahi = info.air_handler_reward_infos
            boi = info.boiler_reward_infos
            sa_flow = o["supply_air_flowrate_sensor"].sum()
            rows.append({
                "step": t, "hour": hour, "comfort_mode_now": float(obs[i_now]) if i_now is not None else np.nan,
                "reward": float(reward), "occupied": int(r["total_occupancy"] > 0),
                "oat_c": o["outside_air_temperature_sensor"].mean() - K0,
                "ahu_on_frac": o["supervisor_run_command"].mean(),
                "static_pressure_pa": o["supply_air_static_pressure_sensor"].mean(),
                "oa_flow": o["outside_air_flowrate_sensor"].sum(), "sa_flow": sa_flow,
                "oa_fraction": o["outside_air_flowrate_sensor"].sum() / sa_flow if sa_flow > 1e-9 else np.nan,
                "supply_air_temp_c": o["supply_air_temperature_sensor"].mean() - K0,
                **{n.replace("hws_", "hws_") + ("_c" if "temperature" in n else ""):
                   (v - K0 if "temperature" in n else v) for n, v in hw.items()},
                "act_sat_mean": float(ca[ai["temp_indices"]].mean()) if len(ai["temp_indices"]) else np.nan,
                "act_pressure_mean": float(ca[ai["pressure_indices"]].mean()) if len(ai["pressure_indices"]) else np.nan,
                "act_water": float(ca[ai["water_indices"]].mean()) if len(ai["water_indices"]) else np.nan,
                "act_recirc_mean": float(ca[ai["recirculation_indices"]].mean()) if len(ai["recirculation_indices"]) else np.nan,
                "damper_mean": float(damp.mean()), "reheat_mean": float(reh.mean()),
                "reheat_open_frac": float((reh > 0.01).mean()),
                "blower_w": sum(v.blower_electrical_energy_rate for v in ahi.values()),
                "ac_w": sum(v.air_conditioning_electrical_energy_rate for v in ahi.values()),
                "gas_w": sum(v.natural_gas_heating_energy_rate for v in boi.values()),
                "pump_w": sum(v.pump_electrical_energy_rate for v in boi.values()),
                "max_dev_k": float(dev.max()), **decompose(r), **r})
            if term or trunc:
                break
    finally:
        env.close()
    sdf = pd.DataFrame(rows)
    arr = np.stack(zarr)
    n_steps, n_z = arr.shape[:2]
    zdf = pd.DataFrame({"step": np.repeat(np.arange(n_steps), n_z), "zone": np.tile(zone_ids, n_steps),
                        "temp_c": arr[:, :, 0].ravel() - K0, "heat_sp_c": arr[:, :, 1].ravel() - K0,
                        "cool_sp_c": arr[:, :, 2].ravel() - K0, "occupancy": arr[:, :, 3].ravel(),
                        "deviation_k": arr[:, :, 4].ravel()})
    return sdf, zdf, geo


def job(args):
    kind, scenario, policy_name, steps, seed = args
    tag = scenario.replace("/", "__") + (f"__seed{seed}" if seed is not None else "")
    out = VOUT / kind / policy_name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sdf, zdf, geo = run(scenario, policy_name, steps, seed)
    if kind == "hvac":
        sdf.to_csv(out / f"steps_{tag}.csv.gz", index=False)
        zdf.to_parquet(out / f"zones_{tag}.parquet", index=False)
        if geo is not None:
            geo.to_csv(VOUT / f"geometry_{scenario.replace('/', '__')}.csv", index=False)
    total = sdf.reward.sum()
    summ = {"kind": kind, "scenario": scenario, "policy": policy_name, "seed": seed, "steps": len(sdf),
            "total_reward": total, "lb_score": abs(total / len(sdf)),
            "decomp_max_err": float((sdf.reward - sdf[["comfort", "energy", "carbon"]].sum(axis=1)).abs().max()),
            "wall_time_sec": time.time() - t0}
    json.dump(summ, open(out / f"summary_{tag}.json", "w"), indent=2, default=float)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--only", nargs="+", default=None, help="chỉ chạy các kịch bản này (thử nhanh)")
    a = ap.parse_args()
    dev = a.only or DEV
    assert set(dev) <= set(DEV), "Chỉ chạy trên tập Dev"
    jobs = [("hvac", s, p, a.steps, None) for p in POLICIES for s in dev]
    jobs += [("seed", s, p, a.steps, sd) for p in ("pid_water", "fixed_setpoint")
             for s in SEED_SCENARIOS if s in dev for sd in SEEDS]
    def done(j):
        kind, s, p, _, sd = j
        tag = s.replace("/", "__") + (f"__seed{sd}" if sd is not None else "")
        return (VOUT / kind / p / f"summary_{tag}.json").exists()
    jobs = [j for j in jobs if not done(j)]
    jobs.sort(key=lambda j: -int("building_train_2" in j[1]))
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} lượt, {a.workers} tiến trình", flush=True)
    t_all = time.time()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool:
        futs = {pool.submit(job, j): j for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            kind, s, p, _, sd = futs[f]
            try:
                r = f.result()
                print(f"{datetime.now():%H:%M:%S} [{i}/{len(jobs)}] {kind:4s} {p:14s} {s:30s} seed={sd} "
                      f"LB={r['lb_score']:.5f} err={r['decomp_max_err']:.1e} ({r['wall_time_sec'] / 60:.1f} phút)",
                      flush=True)
            except Exception as e:
                print(f"{datetime.now():%H:%M:%S} [{i}/{len(jobs)}] LỖI {kind} {p} {s} seed={sd}: {e!r}", flush=True)
    print(f"Xong ({(time.time() - t_all) / 60:.1f} phút)", flush=True)


if __name__ == "__main__":
    main()
