"""Ngày 3 (Châu) — khung chấm Ablation độc lập cho các biến thể của Chiến (E1a, E1b, ...).

Bộ chấm giống hệt run_validate_dev.py / run_baselines_8640.py (khớp run_policy() của BTC), có thêm
log thiết bị (điện quạt, gas, AHU bật/tắt, reheat) để kiểm tra DoD "không gây nổ điện quạt".

Policy ngoài: 1 file .py chứa class có giao diện BTC
    class X:  __init__(self, building_meta_data, action_spec[, **params]);  get_action(obs) -> dict
Tham số (tùy chọn): file JSON → truyền vào __init__ dạng **params.

Ví dụ:
  python day3_ablation.py --name pid_water --builtin pid_water --split val_fast
  python day3_ablation.py --name E1a_sensor_band --policy-file chien/rule_pid.py \
        --class RulePIDController --params chien/e1a_sensor_band.json --split val_fast
  python day3_ablation.py --name E1a_sensor_band ... --split val_full          (8640 bước, xác nhận)
  python day3_ablation.py --table                                              (in bảng Ablation)

Kết quả: ~/kaggle/out/ablation/<name>/<split>_<steps>/{per_scenario.csv, steps_*.csv.gz, manifest.json}
         ~/kaggle/out/ablation/ablation_table.csv  (so với pid_water cùng split/steps)
Hold-out (tòa 4, 5) bị chặn cứng.
"""
import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

CWD = Path.cwd()                      # run_validate_dev đổi thư mục → giữ đường dẫn gốc
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_validate_dev as rv  # noqa: E402  (os.chdir starter-kit, POLICIES, run())

AOUT = rv.OUT / "ablation"
STEP_SEC = 300.0
REF = "pid_water"
SPLITS = rv.SPLITS
ALLOWED = {"dev", "dev_fast", "val_fast", "val_full"}
FAN_BLOWUP_PCT = 10.0      # điện quạt tăng > 10% so với pid_water → cờ "nổ quạt"
NOISE_PCT = 3.0            # |Δ LB| < 3% coi là nhiễu (đổi seed lệch 0,4–2,4%)


def load_external(name, policy_file, class_name, params_file):
    policy_file = str(CWD / policy_file)
    params_file = str(CWD / params_file) if params_file else None
    spec = importlib.util.spec_from_file_location(f"ext_{name}", policy_file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    base = getattr(mod, class_name)
    params = json.load(open(params_file)) if params_file else {}
    if not params:
        return base, params

    class WithParams(base):
        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec, **params)
    WithParams.__name__ = f"{class_name}_{name}"
    return WithParams, params


def summarize(sdf, zdf, scenario, name, wall):
    occ = sdf.occupied == 1
    zocc = zdf[zdf.step.isin(sdf.step[occ])]
    ahu = sdf.ahu_on_frac.to_numpy()
    toggles = np.abs(np.diff(ahu)) > 1e-6
    occ_next = occ.to_numpy()[1:]
    kwh = lambda col: float(sdf[col].sum() * STEP_SEC / 3.6e6)
    tot = sdf.reward.sum()
    return {
        "policy": name, "scenario": scenario, "climate": scenario.split("/")[1].rsplit("_", 1)[0],
        "num_zones": int(zdf.zone.nunique()), "steps": len(sdf),
        "lb_score": abs(tot / len(sdf)), "total_reward": tot,
        "occ_comfort_loss": float(-sdf.comfort[occ].sum()),
        "occ_energy_carbon_loss": float(-(sdf.energy + sdf.carbon)[occ].sum()),
        "unocc_energy_carbon_loss": float(-(sdf.energy + sdf.carbon)[~occ].sum()),
        "unocc_comfort_loss": float(-sdf.comfort[~occ].sum()),
        "mean_dev_occ_k": float(zocc.deviation_k.mean()),
        "p95_dev_occ_k": float(zocc.deviation_k.quantile(0.95)),
        "violation_gt_1k_pct": float((zocc.deviation_k > 1).mean() * 100),
        "zone_spread_occ_k": float(zocc.groupby("step").temp_c.agg(lambda s: s.max() - s.min()).mean()),
        "ahu_toggle_occ_pct": float(toggles[occ_next].mean() * 100) if occ_next.any() else np.nan,
        "blower_kwh": kwh("blower_w"), "ac_kwh": kwh("ac_w"), "gas_kwh": kwh("gas_w"), "pump_kwh": kwh("pump_w"),
        "reheat_open_occ_pct": float(sdf.reheat_open_frac[occ].mean() * 100),
        "static_pressure_occ_pa": float(sdf.static_pressure_pa[occ].mean()),
        "decomp_max_err": float((sdf.reward - sdf[["comfort", "energy", "carbon"]].sum(axis=1)).abs().max()),
        "wall_time_sec": wall,
    }


def job(args):
    name, scenario, steps, outdir, save_zones = args
    t0 = time.time()
    sdf, zdf, _ = rv.run(scenario, name, steps, None)
    tag = scenario.replace("/", "__")
    out = Path(outdir)
    sdf.to_csv(out / f"steps_{tag}.csv.gz", index=False)
    if save_zones:
        zdf.to_parquet(out / f"zones_{tag}.parquet", index=False)
    s = summarize(sdf, zdf, scenario, name, time.time() - t0)
    json.dump(s, open(out / f"summary_{tag}.json", "w"), indent=2, default=float)
    return s


def build_table():
    rows = []
    for f in sorted(AOUT.glob("*/*/per_scenario.csv")):
        df = pd.read_csv(f)
        split, steps = f.parent.name.rsplit("_", 1)
        df["split"], df["steps"] = split, int(steps)
        rows.append(df)
    if not rows:
        print("Chưa có kết quả")
        return None
    df = pd.concat(rows)
    out = []
    for (split, steps), g in df.groupby(["split", "steps"]):
        ref = g[g.policy == REF].set_index("scenario")
        for pol, p in g.groupby("policy"):
            p = p.set_index("scenario")
            row = {"split": split, "steps": steps, "policy": pol, "n": len(p),
                   "lb_mean": p.lb_score.mean(), "occ_comfort": p.occ_comfort_loss.sum(),
                   "occ_ec": p.occ_energy_carbon_loss.sum(), "unocc_ec": p.unocc_energy_carbon_loss.sum(),
                   "mean_dev_occ_k": p.mean_dev_occ_k.mean(), "ahu_toggle_occ_pct": p.ahu_toggle_occ_pct.mean(),
                   "blower_kwh": p.blower_kwh.sum(), "gas_kwh": p.gas_kwh.sum()}
            common = p.index.intersection(ref.index)
            if len(ref) and len(common) == len(p):
                d = (p.lb_score[common] / ref.lb_score[common] - 1) * 100
                row.update({
                    "lb_vs_ref_pct": (p.lb_score[common].mean() / ref.lb_score[common].mean() - 1) * 100,
                    "wins_vs_ref": f"{int((d < 0).sum())}/{len(common)}",
                    "worst_scenario_pct": d.max(),
                    "blower_vs_ref_pct": (p.blower_kwh[common].sum() / ref.blower_kwh[common].sum() - 1) * 100,
                })
                if pol != REF:
                    if row["lb_vs_ref_pct"] > 20:
                        v = "BỎ (tệ hơn > 20%)"
                    elif row["blower_vs_ref_pct"] > FAN_BLOWUP_PCT:
                        v = f"CẢNH BÁO quạt +{row['blower_vs_ref_pct']:.0f}%"
                    elif steps < 8640:
                        v = "ỨNG VIÊN → xác nhận Val-Full 8640" if row["lb_vs_ref_pct"] < 0 else "không cải thiện"
                    elif abs(row["lb_vs_ref_pct"]) < NOISE_PCT:
                        v = f"TRUNG TÍNH (|Δ| < {NOISE_PCT:.0f}% = nhiễu seed)"
                    elif row["lb_vs_ref_pct"] < 0 and row["worst_scenario_pct"] > 20:
                        v = f"GIỮ CÓ ĐIỀU KIỆN (thua {row['worst_scenario_pct']:.0f}% ở 1 kịch bản)"
                    else:
                        v = "GIỮ" if row["lb_vs_ref_pct"] < 0 else "BỎ"
                    row["verdict"] = v
            out.append(row)
    t = pd.DataFrame(out).sort_values(["split", "steps", "lb_mean"])
    t.to_csv(AOUT / "ablation_table.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print(t.to_string(index=False))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--builtin", choices=sorted(rv.POLICIES))
    ap.add_argument("--policy-file")
    ap.add_argument("--class", dest="class_name")
    ap.add_argument("--params")
    ap.add_argument("--split", default="val_fast")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--save-zones", action="store_true", help="lưu nhiệt độ từng phòng (để vẽ Critical Points)")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if a.table:
        build_table()
        return
    assert a.split in ALLOWED, f"split {a.split} không được phép (Hold-out khóa tới Ngày 10)"
    scen = a.only or SPLITS[a.split]
    assert set(scen) <= set(SPLITS[a.split]), "Kịch bản ngoài split"
    assert not set(scen) & set(SPLITS["holdout"]), "Hold-out bị khóa"
    steps = a.steps or SPLITS["steps"][a.split]

    params = {}
    if a.builtin:
        src = f"builtin:{a.builtin}"
        rv.POLICIES[a.name] = rv.POLICIES[a.builtin]
    else:
        cls, params = load_external(a.name, a.policy_file, a.class_name, a.params)
        rv.POLICIES[a.name] = cls
        a.policy_file = str(CWD / a.policy_file)
        src = f"{Path(a.policy_file).name}:{a.class_name} sha256={hashlib.sha256(open(a.policy_file, 'rb').read()).hexdigest()[:16]}"

    outdir = AOUT / a.name / f"{a.split}_{steps}"
    outdir.mkdir(parents=True, exist_ok=True)
    json.dump({"name": a.name, "source": src, "params": params, "split": a.split, "steps": steps,
               "scenarios": scen, "started": datetime.now().isoformat(timespec="seconds")},
              open(outdir / "manifest.json", "w"), indent=2, ensure_ascii=False)
    todo = [s for s in scen if not (outdir / f"summary_{s.replace('/', '__')}.json").exists()]
    print(f"{datetime.now():%H:%M:%S} {a.name} {a.split} {steps} bước: {len(todo)}/{len(scen)} lượt", flush=True)
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool:
        futs = {pool.submit(job, (a.name, s, steps, str(outdir), a.save_zones)): s for s in todo}
        for f in as_completed(futs):
            try:
                r = f.result()
                print(f"{datetime.now():%H:%M:%S} {a.name:16s} {futs[f]:30s} LB={r['lb_score']:.5f} "
                      f"quạt={r['blower_kwh']:.0f}kWh AHU-toggle={r['ahu_toggle_occ_pct']:.0f}% "
                      f"({r['wall_time_sec'] / 60:.1f} phút)", flush=True)
            except Exception as e:
                print(f"LỖI {futs[f]}: {e!r}", flush=True)
    rows = [json.load(open(p)) for p in sorted(outdir.glob("summary_*.json"))]
    pd.DataFrame(rows).to_csv(outdir / "per_scenario.csv", index=False)
    build_table()


if __name__ == "__main__":
    main()
