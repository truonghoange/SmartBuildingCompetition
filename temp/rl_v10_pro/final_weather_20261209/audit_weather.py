"""Audit the exact 59570854 notebook; keep evaluation data out of training."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
import time

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SK = ROOT / "starter-kit"
ORIGINAL = ROOT / "temp/rl_v10_pro/combo_es_weather"
sys.path[:0] = [str(SK), str(ROOT / "temp")]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def freeze():
    record = json.loads((ORIGINAL / "kaggle_submission/kaggle_submission_record.json").read_text())
    nb = ORIGINAL / "kaggle_submission/submission_v10_ppo18_es_weather.ipynb"
    actor = ORIGINAL / "ppo18_es_weather.json"
    assert record["submission_ref"] == 59570854
    assert sha(nb) == record["notebook_sha256"] and sha(actor) == record["actor_sha256"]
    folder = HERE / "frozen_59570854"
    folder.mkdir(parents=True, exist_ok=True)
    for source, name in ((nb, "submission.ipynb"), (actor, "actor.json")):
        dest = folder / name
        if dest.exists():
            assert sha(dest) == sha(source)
        else:
            shutil.copy2(source, dest)
    save(folder / "submission_record.json", record)
    protocol = HERE / "audit_protocol.json"
    if not protocol.exists():
        save(protocol, {"created_at": datetime.now().astimezone().isoformat(),
             "submission_ref": 59570854, "notebook_sha256": sha(nb), "actor_sha256": sha(actor),
             "primary": "Exact embedded notebook policy on Holdout-10 x 8640 and Stress-7 x 2880, no tuning.",
             "reference": "Same ES weights, only mild_weather_margin disabled; paired fresh simulator loads.",
             "autopsy": "Exact reward decomposition; hour/phase/weather bins; per-zone comfort contribution; device kWh.",
             "blind_scope": "Checkpoint frozen before this audit; buildings have historical prior evaluations, so not globally virgin Hold-out.",
             "training_firewall": "Only DEV buildings 1/2 may optimize or select a new candidate. Hold-out/Stress results are report-only.",
             "cloud_budget": "At most one new private Kaggle training run; launch only after audit and DEV smoke evidence."})


def load_namespace():
    nb = json.loads((HERE / "frozen_59570854/submission.ipynb").read_text(encoding="utf-8"))
    ns = {"__name__": "frozen_submission_59570854"}
    for cell in nb["cells"][1:4]:
        src = cell["source"]
        src = "".join(src) if isinstance(src, list) else src
        exec(compile(src, "<frozen 59570854>", "exec"), ns)
    expected = json.loads((HERE / "frozen_59570854/actor.json").read_text())
    assert ns["TRAINED_ACTOR_ARTIFACT"] == expected
    return ns


class TracedActor:
    def __init__(self, actor):
        self.actor = actor
        self.oat = float("nan")
        self.zone_abs = self.ahu_abs = 0.0

    def __call__(self, features):
        result = self.actor(features)
        zones = features[:, self.actor.feature_dim + 1] < .5
        if zones.any():
            self.oat = float(features[zones][0, 5]) * 20 + 295 - 273.15
            self.zone_abs = float(np.abs(result[zones]).mean())
        self.ahu_abs = float(np.abs(result[~zones]).mean()) if (~zones).any() else 0.0
        return result


def splits(name):
    from rl_v10.evaluate_rl_v10 import HOLDOUT_SCENS, DEV_SCENS
    from validate_v9_unseen import STRESS_SCENS
    if name == "holdout":
        return HOLDOUT_SCENS, 8640
    if name == "stress":
        return STRESS_SCENS, 2880
    if name == "dev_smoke":
        return DEV_SCENS[1:2], 384
    raise ValueError(name)


def run_job(job):
    split, root, building, weather, steps, kind = job
    os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".numba-cache"))
    os.chdir(SK)
    ns = load_namespace()
    actor_hash = sha(HERE / "frozen_59570854/actor.json")
    if kind == "es_only":
        ns["TRAINED_ACTOR_ARTIFACT"].pop("mild_weather_margin", None)
    target = HERE / "audit" / split / building / weather / kind
    summary = target / "summary.json"
    fingerprint = {"notebook_sha256": sha(HERE / "frozen_59570854/submission.ipynb"),
                   "actor_sha256": actor_hash, "evaluator_sha256": sha(Path(__file__)),
                   "config_sha256": sha(Path(root) / building / weather / "config.gin"),
                   "kind": kind, "steps": steps, "seed": 42, "occupancy_normalization_constant": 125.0}
    if summary.exists():
        cached = json.loads(summary.read_text())
        if cached.get("fingerprint") == fingerprint:
            return split, kind, f"{building}/{weather}", cached
    from smart_buildings.evaluate import load_hybrid_environment, create_building_meta_data
    folder = Path(root) / building / weather
    env = load_hybrid_environment(folder / "config.gin")
    target.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    try:
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = create_building_meta_data(env, folder)
        spec = env.action_spec()
        policy = ns["LockedRLV10Policy"](meta, spec)
        ctrl = policy.controller
        trace = TracedActor(policy.actor)
        policy.actor = trace
        obs, _ = env.reset(seed=42)
        oat_fields = [i for i,n in enumerate(meta["observation_field_names"]) if n.endswith("outside_air_temperature_sensor")]
        oat_stats = meta["observation_normalization_metadata"].get("outside_air_temperature_sensor", {})
        sums = defaultdict(float)
        buckets = {key: defaultdict(lambda: defaultdict(float)) for key in ("hour", "phase", "weather")}
        zones = defaultdict(lambda: defaultdict(float))
        checksum = fp = tp = 0
        worst = []
        latencies = []
        error_max = 0.0
        with gzip.open(target / "steps.csv.gz", "wt", newline="", encoding="utf-8") as stream:
            writer = None
            for step in range(steps):
                trace.zone_abs = trace.ahu_abs = 0.0
                t0 = time.perf_counter()
                action = policy.get_action(obs)
                latencies.append(1000 * (time.perf_counter() - t0))
                if not np.isfinite(action["continuous_action"]).all() or not all(spec[k].contains(action[k]) for k in spec):
                    raise ValueError(f"Invalid action: {building}/{weather}/{step}")
                obs, reward, terminated, truncated, _ = env.step(action)
                if not math.isfinite(reward) or ((terminated or truncated) and step + 1 < steps):
                    raise ValueError(f"Invalid/short episode: {building}/{weather}/{step}")
                ri, rr = env.get_reward_info_and_response()
                w = rr.productivity_weight + rr.energy_cost_weight + rr.carbon_emission_weight
                comfort = -rr.productivity_weight * rr.normalized_productivity_regret / w
                energy = rr.energy_cost_weight * rr.normalized_energy_cost / w
                carbon = rr.carbon_emission_weight * rr.normalized_carbon_emission / w
                err = abs(float(reward) + comfort + energy + carbon)
                error_max = max(error_max, err)
                if err > 2e-6:
                    raise ValueError(f"Reward decomposition failed: {err}")
                occupied = rr.total_occupancy > 0
                ts = env.building.current_timestamp
                hour = ts.hour + ts.minute / 60
                phase = ("occupied_morning" if hour < 8 else "occupied_midday" if hour < 13 else "occupied_afternoon") if occupied else ("unoccupied_preopen" if 3 <= hour < 6 else "unoccupied_day" if 6 <= hour < 19 else "unoccupied_night")
                # If actor is not called outside active phases, decode current OAT from metadata instead of reusing it.
                oat_value = float(np.mean(obs[oat_fields]))
                oat = (oat_value if oat_value > 150 else oat_value * float(oat_stats.get("sample_std", 1)) + float(oat_stats.get("sample_mean", 0))) - 273.15
                wb = "below_5C" if oat <= 5 else "5_to_9C" if oat < 9 else "9_to_20C" if oat < 20 else "above_20C"
                row = {"step": step+1, "timestamp": str(ts), "phase": phase, "oat_c": oat,
                       "reward": float(reward), "comfort": comfort, "energy": energy, "carbon": carbon,
                       "occupied_ec": energy+carbon if occupied else 0.0,
                       "unoccupied_ec": 0.0 if occupied else energy+carbon,
                       "occupancy": float(rr.total_occupancy), "zone_residual_abs": trace.zone_abs,
                       "ahu_residual_abs": trace.ahu_abs}
                checksum += int(round(rr.total_occupancy))
                row["fan_kwh"] = sum(a.blower_electrical_energy_rate for a in ri.air_handler_reward_infos.values()) / 12000
                row["chiller_kwh"] = sum(abs(a.air_conditioning_electrical_energy_rate) for a in ri.air_handler_reward_infos.values()) / 12000
                row["gas_kwh"] = sum(a.natural_gas_heating_energy_rate for a in ri.boiler_reward_infos.values()) / 12000
                row["pump_kwh"] = sum(a.pump_electrical_energy_rate for a in ri.boiler_reward_infos.values()) / 12000
                maxdev = 0.0
                released_by_room = {ctrl._room_by_tidx[idx]: bool(ctrl._occ_released[pos]) for pos,idx in enumerate(ctrl.all_zone_t_idxs)}
                zone_losses = 0.0
                for zid,z in ri.zone_reward_infos.items():
                    occ = float(z.average_occupancy)
                    dev = max(0.0, z.heating_setpoint_temperature-z.zone_air_temperature, z.zone_air_temperature-z.cooling_setpoint_temperature)
                    zr = zones[zid]
                    zr["occupied_zone_steps"] += int(occ > 0)
                    zr["occupant_degree_steps"] += occ * dev
                    zr["max_dev_k"] = max(zr["max_dev_k"], dev if occ > 0 else 0)
                    if occ > 0:
                        maxdev = max(maxdev,dev)
                    rf = env.reward_function
                    if occupied:
                        productivity = rf._get_zone_productivity_reward(z.heating_setpoint_temperature,z.cooling_setpoint_temperature,z.zone_air_temperature,300,occ)
                        denom = (rf._max_productivity_personhour_usd-rf._min_productivity_personhour_usd)*rr.total_occupancy/12
                        loss = rr.productivity_weight/w * (rf._max_productivity_personhour_usd*occ/12-productivity)/denom
                        zr["comfort_loss"] += loss
                        zone_losses += loss
                    if released_by_room.get(zid,False) and occupied and ctrl._occ_leaving:
                        if occ > 0: fp += 1; zr["false_release_zone_steps"] += 1
                        else: tp += 1
                if abs(zone_losses-comfort) > 2e-6:
                    raise ValueError(f"Zone attribution mismatch: {zone_losses} vs {comfort}")
                row["max_dev_k"] = maxdev
                sums["max_dev_k"] = max(sums["max_dev_k"],maxdev)
                for k in ("reward","comfort","energy","carbon","occupied_ec","unoccupied_ec","fan_kwh","chiller_kwh","gas_kwh","pump_kwh"):
                    sums[k] += row[k]
                    for dimension,label in (("hour",str(ts.hour)),("phase",phase),("weather",wb)):
                        buckets[dimension][label][k] += row[k]
                if writer is None:
                    writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader()
                writer.writerow(row)
                worst.append({k:row[k] for k in ("step","timestamp","phase","oat_c","comfort","max_dev_k")})
                if len(worst)>80:
                    worst.sort(key=lambda r:r["comfort"],reverse=True);del worst[40:]
        result = {"fingerprint":fingerprint,"building":building,"scenario":weather,"total_steps":steps,
                  "total_reward":sums["reward"],"score":abs(sums["reward"])/steps,
                  "components_per_step":{k:sums[k]/steps for k in ("comfort","energy","carbon","occupied_ec","unoccupied_ec")},
                  "device_kwh":{k:sums[k] for k in ("fan_kwh","chiller_kwh","gas_kwh","pump_kwh")},
                  "max_dev_k":sums["max_dev_k"],"fp":fp,"tp":tp,"occ_checksum":checksum,
                  "decomposition_max_error":error_max,"mean_inference_ms":mean(latencies),
                  "p95_inference_ms":float(np.percentile(latencies,95)),"seconds":time.perf_counter()-started,
                  "bins":{d:{label:dict(values) for label,values in rows.items()} for d,rows in buckets.items()},
                  "zones":{z:dict(r) for z,r in zones.items()},"worst_steps":sorted(worst,key=lambda r:r["comfort"],reverse=True)[:20]}
        save(summary,result)
        print(f"{split} {kind} {building}/{weather}: {result['score']:.8f} FP={fp} ({result['seconds']:.1f}s)",flush=True)
        return split,kind,f"{building}/{weather}",result
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=("both","holdout","stress","dev_smoke"),default="both")
    p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    freeze()
    todo=[]
    groups=("holdout","stress") if args.split=="both" else (args.split,)
    for split in groups:
        cases,steps=splits(split)
        for root,b,w in cases:
            for kind in ("weather","es_only"):
                todo.append((split,root,b,w,steps,kind))
    records=defaultdict(lambda:defaultdict(dict))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending=[pool.submit(run_job,j) for j in todo]
        for future in as_completed(pending):
            try:
                split,kind,scenario,result=future.result()
            except Exception as exc:
                print(f"AUDIT ERROR: {exc!r}",flush=True)
                for other in pending:other.cancel()
                raise
            records[split][kind][scenario]=result
    aggregate={}
    for split,kinds in records.items():
        assert set(kinds["weather"])==set(kinds["es_only"])
        for scenario in kinds["weather"]:
            assert kinds["weather"][scenario]["occ_checksum"]==kinds["es_only"][scenario]["occ_checksum"]
        aggregate[split]={}
        for kind,rows in kinds.items():
            aggregate[split][kind]={"mean_score":mean(r["score"] for r in rows.values()),
                "n":len(rows),"steps":next(iter(rows.values()))["total_steps"],"fp":sum(r["fp"] for r in rows.values()),
                "max_dev_k":max(r["max_dev_k"] for r in rows.values()),
                "components":{k:mean(r["components_per_step"][k] for r in rows.values()) for k in next(iter(rows.values()))["components_per_step"]},
                "scores":{sc:r["score"] for sc,r in rows.items()}}
        base=aggregate[split]["es_only"]["mean_score"]
        aggregate[split]["weather"]["change_vs_es_only_pct"]=100*(aggregate[split]["weather"]["mean_score"]/base-1) if base>0 else None
        aggregate[split]["weather"]["wins_vs_es_only"]=sum(r["score"]<kinds["es_only"][s]["score"] for s,r in kinds["weather"].items())
        if split == "dev_smoke":
            continue
        for kind in kinds:
            command=[sys.executable,str(SK/"score_leaderboard.py"),str(HERE/"audit"/split),"--policy",kind,"--expect",str(len(kinds[kind]))]
            if aggregate[split][kind]["steps"] != 8640:
                command.extend(("--baselines","self"))
            output=subprocess.check_output(command,text=True,encoding="utf-8",env={**os.environ,"PYTHONIOENCODING":"utf-8"})
            (HERE/f"official_{split}_{kind}.log").write_text(output,encoding="utf-8")
    save(HERE/f"audit_{args.split}.json",aggregate)
    print(json.dumps(aggregate,indent=2),flush=True)


if __name__=="__main__":
    main()
