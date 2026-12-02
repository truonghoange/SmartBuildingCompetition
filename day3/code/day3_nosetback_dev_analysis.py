"""Ngày 3 (Châu) — thiết kế luật "setback có điều kiện thời tiết" CHỈ từ dữ liệu DEV.

So cặp `E1a_no_setback` với `pid_water` (cùng kịch bản, cùng thời tiết, 8640 bước) theo từng "khối ngày"
19:00 → 19:00 hôm sau (đêm có/không setback + ngày làm việc kế tiếp chịu ảnh hưởng).
  Δ = tổng reward(no_setback) − tổng reward(pid_water) trong khối  (> 0: no_setback tốt hơn)
Đặc trưng: nhiệt độ ngoài trời TB ban đêm (19–06h) của khối.
Ước lượng luật "bỏ setback khi OAT đêm > T": lợi = Σ Δ các khối có OAT đêm > T (xấp xỉ, bỏ qua tương tác giữa các ngày).
Ra: ~/kaggle/out/day3/nosetback_dev/{blocks.csv, by_bin.csv, threshold_scan.csv, fig_nosetback_dev.png}
VAL KHÔNG ĐƯỢC DÙNG Ở ĐÂY (để Val còn là tập kiểm tra độc lập).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path.home() / "kaggle" / "out"
A = OUT / "ablation"
F = OUT / "day3" / "nosetback_dev"
START = 156          # step 0 = CN 06:00 → 19:00 = bước 156
DAY = 288


def main():
    dev = json.load(open(OUT / "splits.json"))["dev"]
    F.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in dev:
        tag = s.replace("/", "__")
        pw = pd.read_csv(A / "pid_water" / "dev_8640" / f"steps_{tag}.csv.gz")
        ns = pd.read_csv(A / "E1a_no_setback" / "dev_8640" / f"steps_{tag}.csv.gz")
        n = min(len(pw), len(ns))
        night = ((pw.hour >= 19) | (pw.hour < 6)).to_numpy()
        for k in range((n - START) // DAY):
            a, b = START + k * DAY, START + (k + 1) * DAY
            sl = slice(a, b)
            nm = night[sl]
            rows.append({
                "scenario": s, "climate": s.split("/")[1].rsplit("_", 1)[0], "building": s.split("/")[0][-1],
                "block": k, "oat_night_c": pw.oat_c.iloc[sl][nm].mean(), "oat_day_c": pw.oat_c.iloc[sl][~nm].mean(),
                "occupied_next_day": int(pw.occupied.iloc[sl].sum() > 12),
                "delta_reward": ns.reward.iloc[sl].sum() - pw.reward.iloc[sl].sum(),
                "delta_comfort": ns.comfort.iloc[sl].sum() - pw.comfort.iloc[sl].sum(),
                "delta_energy_carbon": (ns.energy + ns.carbon).iloc[sl].sum() - (pw.energy + pw.carbon).iloc[sl].sum(),
                "pid_water_reward": pw.reward.iloc[sl].sum()})
    d = pd.DataFrame(rows)
    d.to_csv(F / "blocks.csv", index=False)

    bins = [-60, -10, 0, 10, 15, 20, 25, 30, 60]
    d["bin"] = pd.cut(d.oat_night_c, bins)
    by = d.groupby("bin", observed=True).agg(blocks=("delta_reward", "size"), delta_sum=("delta_reward", "sum"),
                                             delta_mean=("delta_reward", "mean"),
                                             win_pct=("delta_reward", lambda x: (x > 0).mean() * 100),
                                             d_comfort=("delta_comfort", "sum"), d_ec=("delta_energy_carbon", "sum"))
    by.to_csv(F / "by_bin.csv")

    total_pw = d.pid_water_reward.sum()
    scan = []
    for T in np.arange(-10, 31, 1.0):
        gain = d.loc[d.oat_night_c > T, "delta_reward"].sum()
        scan.append({"T_night_c": T, "est_gain_reward": gain, "est_lb_change_pct": -gain / abs(total_pw) * 100,
                     "blocks_no_setback_pct": (d.oat_night_c > T).mean() * 100})
    scan = pd.DataFrame(scan)
    scan.to_csv(F / "threshold_scan.csv", index=False)
    full = d.delta_reward.sum()
    best = scan.loc[scan.est_gain_reward.idxmax()]

    # độ bền ngưỡng: leave-one-scenario-out
    loso = []
    for s in d.scenario.unique():
        tr = d[d.scenario != s]
        g = [(T, tr.loc[tr.oat_night_c > T, "delta_reward"].sum()) for T in np.arange(-10, 31, 1.0)]
        Tb = max(g, key=lambda x: x[1])[0]
        te = d[d.scenario == s]
        loso.append({"held_out": s, "T_chosen": Tb,
                     "held_out_gain_rule": te.loc[te.oat_night_c > Tb, "delta_reward"].sum(),
                     "held_out_gain_always": te.delta_reward.sum(),
                     "held_out_pid_water_reward": te.pid_water_reward.sum()})
    loso = pd.DataFrame(loso)
    loso.to_csv(F / "loso.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for c, g in d.groupby("climate"):
        ax[0].scatter(g.oat_night_c, g.delta_reward, s=12, alpha=.7, label=c)
    ax[0].axhline(0, color="k", lw=.7)
    ax[0].axvline(best.T_night_c, color="r", ls="--", lw=.8, label=f"T* = {best.T_night_c:.0f}°C")
    ax[0].set_xlabel("OAT trung bình ban đêm (°C)"); ax[0].set_ylabel("Δ reward / khối ngày (>0: no_setback tốt hơn)")
    ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
    ax[0].set_title("Dev: no_setback − pid_water theo từng khối ngày", fontsize=10)
    ax[1].plot(scan.T_night_c, scan.est_lb_change_pct, "o-", ms=3)
    ax[1].axhline(-full / abs(total_pw) * 100, color="gray", ls=":", label="luôn no_setback")
    ax[1].axhline(0, color="k", lw=.7, label="luôn setback (pid_water)")
    ax[1].set_xlabel("ngưỡng T: bỏ setback khi OAT đêm > T (°C)"); ax[1].set_ylabel("ước lượng thay đổi LB (%)")
    ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
    ax[1].set_title("Quét ngưỡng (Dev, ước lượng)", fontsize=10)
    fig.tight_layout(); fig.savefig(F / "fig_nosetback_dev.png", dpi=120); plt.close(fig)

    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(by.to_string())
        print(f"\nLuôn no_setback: ước lượng LB {-full / abs(total_pw) * 100:+.1f}%")
        print("Ngưỡng tốt nhất:", best.to_dict())
        print(scan.iloc[::3].to_string(index=False))
        print(loso.to_string(index=False))
        print("LOSO tổng: luật", loso.held_out_gain_rule.sum(), " luôn no_setback", loso.held_out_gain_always.sum(),
              " → LB thay đổi luật", -loso.held_out_gain_rule.sum() / abs(loso.held_out_pid_water_reward.sum()) * 100, "%")
        print(d.groupby("scenario").agg(gain=("delta_reward", "sum"), oat_night=("oat_night_c", "mean")).to_string())


if __name__ == "__main__":
    main()
