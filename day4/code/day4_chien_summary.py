"""Ngày 4 (Châu) — tổng hợp E1b/E1c/E1d của Chiến trên Dev 8640: LB + chỉ số buổi sáng/đêm/cuối tuần.

Đọc ~/kaggle/out/ablation/d4_*/dev_8640/{summary,steps}_*.  Mốc = d4_pid_water.
Ra: ~/kaggle/out/day4/chien_dev_8640_{scenario,policy}.csv
"""
import json
from pathlib import Path

import pandas as pd

import day4_morning_metrics as mm

A = Path.home() / "kaggle" / "out" / "ablation"
OUT = Path.home() / "kaggle" / "out" / "day4"
POL = ["d4_pid_water", "d4_chien_inner_margin", "d4_chien_precond60", "d4_chien_shutdown",
       "d4_chien_heatcap", "d4_chien_heatcap_opt"]
COLS = ["morn_comfort_loss", "mon_morn_per_day", "other_morn_per_day", "preheat_ec_loss",
        "night_ec_loss", "weekend_ec_loss"]


def main():
    rows = []
    for p in POL:
        d = A / p / "dev_8640"
        for f in sorted(d.glob("steps_*.csv.gz")):
            tag = f.name[6:-7]
            s = json.load(open(d / f"summary_{tag}.json"))
            sdf = pd.read_csv(f)
            m = mm.metrics(sdf, None)
            occ = sdf.occupied == 1
            rows.append({"policy": p, "scenario": tag.replace("__", "/"), "lb": s["lb_score"],
                         "occ_comfort": -sdf.comfort[occ].sum() / len(sdf),
                         "ec_occ": -(sdf.energy + sdf.carbon)[occ].sum() / len(sdf),
                         "ec_unocc": -(sdf.energy + sdf.carbon)[~occ].sum() / len(sdf),
                         **{k: m[k] for k in COLS if k in m}})
    df = pd.DataFrame(rows)
    ref = df[df.policy == POL[0]].set_index("scenario")
    df["lb_vs_ref_pct"] = [(r.lb / ref.at[r.scenario, "lb"] - 1) * 100 for _, r in df.iterrows()]
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "chien_dev_8640_scenario.csv", index=False)
    g = df.groupby("policy", sort=False)
    agg = g[["lb", "occ_comfort", "ec_occ", "ec_unocc"] + COLS].mean()
    agg["lb_vs_ref_pct"] = (agg.lb / agg.at[POL[0], "lb"] - 1) * 100
    agg["wins"] = g.lb_vs_ref_pct.apply(lambda x: int((x < -1e-6).sum()))
    agg["worst_pct"] = g.lb_vs_ref_pct.max()
    agg.to_csv(OUT / "chien_dev_8640_policy.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print(agg.to_string())
        print(df.pivot(index="scenario", columns="policy", values="lb_vs_ref_pct")[POL[1:]].round(1).to_string())


if __name__ == "__main__":
    main()
