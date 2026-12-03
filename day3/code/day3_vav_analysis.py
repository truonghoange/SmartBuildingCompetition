"""Ngày 3 (Châu) — phân loại NGUYÊN NHÂN từng bước phòng lệch (chỉ Dev), từ log day3_vav_diag.py.

Khi phòng LẠNH (T < heat_sp − 0,5 K, có người), bước đó thuộc loại nào (theo thứ tự ưu tiên):
  no_air        AHU tắt / lưu lượng ≈ 0                      → logic bật AHU
  cap_35C       reheat ≥ 99% và coil bị chặn trần xả 35°C     → GIỚI HẠN PHẦN CỨNG (trần 308,15 K)
  coil_full     reheat ≥ 99%, không chạm trần (thiếu nước/gió) → giới hạn nước nóng / lưu lượng
  ahu_capped    AHU cắt lưu lượng (flow_ratio < 0,99)          → giới hạn quạt
  logic_reheat  reheat < 99%                                   → LOGIC (còn dư địa mở reheat)
Khi phòng NÓNG (T > cool_sp + 0,5 K):
  no_air / ahu_capped / damper_full (damper ≥ 99% vẫn nóng → gió cấp chưa đủ lạnh) /
  reheat_on (reheat > 1% khi đang nóng → sưởi ký sinh) / logic_damper (damper < 99%)
Ra: ~/kaggle/out/day3/vav/vav_cause_{cold,hot}.csv, vav_chronic_rooms.csv, vav_area_vs_dev.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path.home() / "kaggle" / "out"
D = OUT / "day3" / "vav"
VAL = OUT / "validate"
M = 0.5


def classify(df):
    cold = df.zone_temp_c < df.heat_sp_c - M
    hot = df.zone_temp_c > df.cool_sp_c + M
    no_air = (df.ahu_run == 0) | (df.flow < 1e-3)
    full_rh = df.reheat >= 0.99
    capped35 = full_rh & (df.eff < df.eff_raw - 1e-6)
    ahu_cap = df.flow_ratio < 0.99
    c = np.select([no_air, capped35, full_rh, ahu_cap], ["no_air", "cap_35C", "coil_full", "ahu_capped"],
                  "logic_reheat")
    h = np.select([no_air, ahu_cap, df.reheat > 0.01, df.damper >= 0.99], ["no_air", "ahu_capped", "reheat_on",
                  "damper_full"], "logic_damper")
    df["cause"] = np.where(cold, c, np.where(hot, h, "ok"))
    df["side"] = np.where(cold, "cold", np.where(hot, "hot", "ok"))
    df["dev"] = np.maximum(0, np.maximum(df.zone_temp_c - df.cool_sp_c, df.heat_sp_c - df.zone_temp_c))
    return df


def main():
    cause_rows, chronic, area_rows = [], [], []
    for pdir in sorted(p for p in D.iterdir() if p.is_dir()):
        for f in sorted(pdir.glob("vav_*.parquet")):
            tag = f.stem[4:]
            sc = tag.replace("__", "/")
            s = pd.read_csv(pdir / f"steps_{tag}.csv.gz")
            df = pd.read_parquet(f)
            df = df[df.step.isin(set(s.step[s.occupied == 1]))].copy()
            df = classify(df)
            tot_dev = df.dev.sum()
            for side in ("cold", "hot"):
                g = df[df.side == side]
                share = g.groupby("cause").dev.sum() / tot_dev * 100
                for k, v in share.items():
                    cause_rows.append({"scenario": sc, "policy": pdir.name, "side": side, "cause": k,
                                       "dev_share_pct": v, "steps_share_pct": (g.cause == k).mean() * 100})
            geo = pd.read_csv(VAL / f"geometry_{tag}.csv")
            geo["vav"] = geo.zone.str.replace("room_", "VAV_")
            per = df.groupby("vav").agg(mean_dev=("dev", "mean"), temp=("zone_temp_c", "mean"),
                                        cold_pct=("side", lambda x: (x == "cold").mean() * 100),
                                        hot_pct=("side", lambda x: (x == "hot").mean() * 100),
                                        damper=("damper", "mean"), reheat=("reheat", "mean"),
                                        discharge_c=("discharge_c", "mean"), flow=("flow", "mean"))
            per["dev_share_pct"] = df.groupby("vav").dev.sum() / tot_dev * 100
            per = per.join(geo.set_index("vav")[["area_cells", "exterior_ratio", "ahu"]])
            top = per.sort_values("mean_dev", ascending=False).head(6)
            for v, r in top.iterrows():
                cc = df[(df.vav == v) & (df.side != "ok")].cause.value_counts(normalize=True) * 100
                chronic.append({"scenario": sc, "policy": pdir.name, "vav": v, **{k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.to_dict().items()},
                                "causes": ", ".join(f"{k} {x:.0f}%" for k, x in cc.items())})
            from scipy.stats import spearmanr
            for side in ("cold_pct", "hot_pct", "mean_dev"):
                area_rows.append({"scenario": sc, "policy": pdir.name, "metric": side,
                                  "rho_area": spearmanr(per.area_cells, per[side]).correlation,
                                  "rho_exterior": spearmanr(per.exterior_ratio, per[side]).correlation})
    c = pd.DataFrame(cause_rows)
    c.to_csv(D / "vav_cause.csv", index=False)
    ch = pd.DataFrame(chronic)
    ch.to_csv(D / "vav_chronic_rooms.csv", index=False)
    ar = pd.DataFrame(area_rows)
    ar.to_csv(D / "vav_area_vs_dev.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 80,
                           "display.float_format", "{:.2f}".format):
        print(c.pivot_table(index=["scenario", "policy", "side"], columns="cause", values="dev_share_pct",
                            fill_value=0).round(1).to_string())
        print(ch[["scenario", "policy", "vav", "mean_dev", "temp", "cold_pct", "hot_pct", "damper", "reheat",
                  "discharge_c", "area_cells", "exterior_ratio", "ahu", "dev_share_pct", "causes"]].to_string(index=False))
        print(ar.to_string(index=False))


if __name__ == "__main__":
    main()
