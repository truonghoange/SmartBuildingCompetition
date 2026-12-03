"""Ngày 4 (Châu) — chỉ số BUỔI SÁNG / CUỐI TUẦN để chấm E1b (Pre-conditioning, Inner Margin) và E1c (tắt đêm/cuối tuần).

Đọc log có sẵn của day3_ablation.py: ~/kaggle/out/ablation/<policy>/<split>_<steps>/steps_*.csv.gz (+ zones_*.parquet nếu có).
Lịch (kiểm tra trên log): bước 0 = CN 06:00; comfort mode 06:00–19:00 T2–T6; T7, CN trống.
  ngày làm việc   = ngày có comfort_mode_now > 0 ở > 12 bước
  sáng thứ Hai    = ngày làm việc mà ngày trước đó KHÔNG phải ngày làm việc (sau cuối tuần / nghỉ lễ)
Chỉ số mỗi kịch bản:
  morn_comfort_loss       tổng tổn thất comfort 06:00–08:00 các ngày làm việc (2 giờ đầu ca)
  morn_share_pct          % tổn thất comfort cả ca nằm trong 2 giờ đầu
  mon_morn_per_day        tổn thất comfort 06–08h trung bình 1 sáng thứ Hai
  other_morn_per_day      ... trung bình 1 sáng ngày thường khác (T3–T6)
  preheat_ec_loss         năng lượng+carbon 03:00–06:00 trước ngày làm việc (giá của bật sớm)
  night_ec_loss           năng lượng+carbon ngoài comfort mode, đêm ngày thường
  weekend_ec_loss         năng lượng+carbon ngày không làm việc (T7, CN, lễ)
  (có zones) morn_dev_k   độ lệch TB các phòng 06–08h;  recover_min / mon_recover_min: số phút từ 06:00 tới khi
                          ≤ 10% phòng lệch > 1 K (TB ngày thường / sáng thứ Hai; chưa hồi phục tới 10:00 → 240)
Ra: ~/kaggle/out/day4/morning_<split>_<steps>.csv (+ cột so với pid_water)
  python day4_morning_metrics.py                       # mọi split/steps có trong out/ablation
  python day4_morning_metrics.py --split val_full --steps 4032
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path.home() / "kaggle" / "out"
A = OUT / "ablation"
D4 = OUT / "day4"
REF = "pid_water"
DAY = 288
REC_TH_K, REC_FRAC, REC_MAX_MIN = 1.0, 0.10, 240


def day_index(sdf):
    return np.cumsum(np.r_[0, (np.diff(sdf.hour.to_numpy()) < 0)])


def recover_minutes(zdf, sdf, days):
    """Phút từ 06:00 tới khi ≤ 10% phòng lệch > 1 K, cho từng ngày trong `days`."""
    viol = (zdf.deviation_k > REC_TH_K).groupby(zdf.step).mean()
    res = {}
    for d in days:
        st = sdf[(sdf.day == d) & (sdf.hour >= 5.99) & (sdf.hour < 10)]
        v = viol.reindex(st.step).to_numpy()
        ok = np.flatnonzero(v <= REC_FRAC)
        res[d] = ok[0] * 5.0 if len(ok) else float(REC_MAX_MIN)
    return res


def metrics(sdf, zdf):
    sdf = sdf.copy()
    sdf["day"] = day_index(sdf)
    sdf["ec"] = sdf.energy + sdf.carbon
    work = sdf.groupby("day").comfort_mode_now.apply(lambda x: (x > 0.5).sum() > 12)
    wdays = set(work[work].index)
    monday = {d for d in wdays if d - 1 in work.index and not work[d - 1]}
    other = wdays - monday
    is_w = sdf.day.isin(wdays)
    morn = is_w & (sdf.hour >= 5.99) & (sdf.hour < 8)
    cm = sdf.comfort_mode_now > 0.5
    mloss = -sdf.comfort[morn].groupby(sdf.day[morn]).sum()
    r = {
        "steps": len(sdf), "workdays": len(wdays), "mondays": len(monday),
        "lb_score": abs(sdf.reward.mean()),
        "morn_comfort_loss": mloss.sum(),
        "morn_share_pct": mloss.sum() / max(-sdf.comfort[cm].sum(), 1e-9) * 100,
        "mon_morn_per_day": mloss.reindex(sorted(monday)).mean() if monday else np.nan,
        "other_morn_per_day": mloss.reindex(sorted(other)).mean() if other else np.nan,
        "preheat_ec_loss": -sdf.ec[is_w & (sdf.hour >= 3) & (sdf.hour < 5.99)].sum(),
        "night_ec_loss": -sdf.ec[is_w & ~cm & ~((sdf.hour >= 3) & (sdf.hour < 5.99))].sum(),
        "weekend_ec_loss": -sdf.ec[~is_w].sum(),
    }
    if zdf is not None:
        zm = zdf[zdf.step.isin(sdf.step[morn])]
        r["morn_dev_k"] = zm.deviation_k.mean()
        rec = recover_minutes(zdf, sdf, sorted(wdays))
        r["recover_min"] = np.mean([rec[d] for d in other]) if other else np.nan
        r["mon_recover_min"] = np.mean([rec[d] for d in monday]) if monday else np.nan
    return r


def run(split, steps):
    rows = []
    for pdir in sorted(A.glob(f"*/{split}_{steps}")):
        for f in sorted(pdir.glob("steps_*.csv.gz")):
            tag = f.name[len("steps_"):-len(".csv.gz")]
            sdf = pd.read_csv(f)
            zf = pdir / f"zones_{tag}.parquet"
            zdf = pd.read_parquet(zf) if zf.exists() else None
            rows.append({"policy": pdir.parent.name, "scenario": tag.replace("__", "/"), **metrics(sdf, zdf)})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    ref = df[df.policy == REF].set_index("scenario")
    for c in ("morn_comfort_loss", "mon_morn_per_day", "preheat_ec_loss", "night_ec_loss", "weekend_ec_loss"):
        df[f"{c}_vs_ref_pct"] = [(r[c] / ref.at[r.scenario, c] - 1) * 100 if r.scenario in ref.index and
                                 abs(ref.at[r.scenario, c]) > 1e-9 else np.nan for _, r in df.iterrows()]
    D4.mkdir(parents=True, exist_ok=True)
    df.to_csv(D4 / f"morning_{split}_{steps}.csv", index=False)
    cols = ["policy", "scenario", "lb_score", "morn_comfort_loss", "morn_share_pct", "mon_morn_per_day",
            "other_morn_per_day", "preheat_ec_loss", "night_ec_loss", "weekend_ec_loss"] + \
           [c for c in ("morn_dev_k", "recover_min", "mon_recover_min") if c in df]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(f"\n=== {split} {steps} ===")
        print(df[cols].sort_values(["scenario", "policy"]).to_string(index=False))
        agg = df.groupby("policy")[cols[2:]].mean(numeric_only=True)
        print(agg.to_string())
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split")
    ap.add_argument("--steps", type=int)
    a = ap.parse_args()
    combos = sorted({tuple(p.name.rsplit("_", 1)) for p in A.glob("*/*_*") if p.is_dir()})
    for split, steps in combos:
        if "holdout" in split or (a.split and split != a.split) or (a.steps and int(steps) != a.steps):
            continue
        run(split, int(steps))


if __name__ == "__main__":
    main()
