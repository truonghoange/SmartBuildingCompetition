"""Ngày 4 (Châu) — Critical Points bộ 2: zoom giao ca sáng 03:00–10:00 (vùng chính 05:00–09:00).

So các policy trên cùng kịch bản, 2 loại sáng: SÁNG THỨ HAI (sau cuối tuần, nhà lạnh/nóng nhất) và 1 ngày giữa tuần.
Hàng trên: nhiệt độ TB các phòng (dải p10–p90 tô mờ) + dải setpoint;  hàng dưới: % phòng lệch > 1 K (nét liền)
và tỉ lệ AHU bật (nét đứt).
Cần log có zones (day3_ablation.py --save-zones):
  ~/kaggle/out/ablation/<policy>/<split>_<steps>/{steps,zones}_<tag>.*
  python day4_critical_points_morning.py --split val_full --steps 4032 --policies pid_water fixed_setpoint E1b_xxx
Ra: ~/kaggle/out/day4/fig_day4_cp2_<kịch bản>.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from day4_morning_metrics import day_index  # noqa: E402

OUT = Path.home() / "kaggle" / "out"
A = OUT / "ablation"
D4 = OUT / "day4"
H0, H1 = 3.0, 10.0


def load(policy, split, steps, tag):
    d = A / policy / f"{split}_{steps}"
    zf = d / f"zones_{tag}.parquet"
    if not zf.exists():
        return None
    s = pd.read_csv(d / f"steps_{tag}.csv.gz")
    s["day"] = day_index(s)
    return s, pd.read_parquet(zf)


def pick_days(s, week):
    work = s.groupby("day").comfort_mode_now.apply(lambda x: (x > 0.5).sum() > 12)
    mondays = [d for d in work.index if work[d] and d - 1 in work.index and not work[d - 1]]
    mon = mondays[min(week, len(mondays) - 1)]
    mid = next((d for d in range(mon + 2, mon + 5) if work.get(d, False)), mon + 2)
    return {"Sáng thứ Hai (ngày %d)" % mon: mon, "Giữa tuần (ngày %d)" % mid: mid}


def window(s, z, day):
    st = s[(s.day == day) & (s.hour >= H0) & (s.hour < H1)]
    zz = z[z.step.isin(st.step)]
    g = zz.groupby("step")
    w = pd.DataFrame({"mean": g.temp_c.mean(), "p10": g.temp_c.quantile(.1), "p90": g.temp_c.quantile(.9),
                      "heat": g.heat_sp_c.median(), "cool": g.cool_sp_c.median(),
                      "viol": g.deviation_k.apply(lambda x: (x > 1).mean() * 100)})
    w = w.join(st.set_index("step")[["hour", "ahu_on_frac", "comfort", "energy", "carbon"]])
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val_full")
    ap.add_argument("--steps", type=int, default=4032)
    ap.add_argument("--policies", nargs="+", default=["pid_water", "fixed_setpoint", "E1a_no_setback"])
    ap.add_argument("--week", type=int, default=1, help="thứ Hai thứ mấy (0 = đầu tiên); mặc định tuần 2")
    a = ap.parse_args()
    D4.mkdir(parents=True, exist_ok=True)
    tags = sorted({f.name[6:-8] for p in a.policies for f in (A / p / f"{a.split}_{a.steps}").glob("zones_*.parquet")})
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    rows = []
    for tag in tags:
        data = {p: load(p, a.split, a.steps, tag) for p in a.policies}
        data = {p: v for p, v in data.items() if v is not None}
        if not data:
            continue
        days = pick_days(next(iter(data.values()))[0], a.week)
        fig, ax = plt.subplots(2, len(days), figsize=(7 * len(days), 7.5), sharex=True, sharey="row")
        for j, (lab, day) in enumerate(days.items()):
            band_done = False
            for i, (p, (s, z)) in enumerate(data.items()):
                w = window(s, z, day)
                c = colors[i % len(colors)]
                if not band_done:
                    ax[0, j].step(w.hour, w.heat, "k--", lw=.8, where="post", label="dải setpoint")
                    ax[0, j].step(w.hour, w.cool, "k--", lw=.8, where="post")
                    band_done = True
                ax[0, j].plot(w.hour, w["mean"], color=c, lw=1.6, label=p)
                ax[0, j].fill_between(w.hour, w.p10, w.p90, color=c, alpha=.12)
                ax[1, j].plot(w.hour, w.viol, color=c, lw=1.4, label=f"{p}: % phòng lệch > 1 K")
                ax[1, j].plot(w.hour, w.ahu_on_frac * 100, color=c, lw=.9, ls=":", label=f"{p}: AHU bật %")
                m = (w.hour >= 5.99) & (w.hour < 9)
                rows.append({"scenario": tag.replace("__", "/"), "policy": p, "morning": lab.split(" (")[0], "day": day,
                             "comfort_loss_05_09": -w.comfort[m].sum(), "ec_loss_03_09": -(w.energy + w.carbon)[w.hour < 9].sum(),
                             "viol_pct_06_09": w.viol[m].mean(), "temp_at_06_c": w["mean"][(w.hour - 6).abs().idxmin()]})
            for r in range(2):
                ax[r, j].axvspan(5, 9, color="gold", alpha=.08)
                ax[r, j].axvline(6, color="gray", lw=.6)
                ax[r, j].grid(alpha=.3)
            ax[0, j].set_title(lab, fontsize=10)
            ax[1, j].set_xlabel("giờ")
        ax[0, 0].set_ylabel("nhiệt độ phòng (°C), TB & p10–p90")
        ax[1, 0].set_ylabel("%")
        ax[0, 0].legend(fontsize=7, loc="best")
        ax[1, -1].legend(fontsize=6, loc="upper right")
        fig.suptitle(f"Critical Points bộ 2 — giao ca sáng — {tag.replace('__', '/')} ({a.split} {a.steps})", fontsize=11)
        fig.tight_layout()
        fig.savefig(D4 / f"fig_day4_cp2_{tag.split('__')[1]}.png", dpi=120)
        plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv(D4 / "day4_cp2_metrics.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
