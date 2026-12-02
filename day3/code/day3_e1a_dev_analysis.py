"""Ngày 3 (Châu) — phân tích log E1a (Dev) của Chiến + Critical Points bộ 1 có biến thể E1a.

Input : thư mục giải nén Train_Log_E1A.zip (manifest.json + <exp>/<tòa>/<kịch bản>/<policy>/{summary.json,
        reward_components.csv, timeseries.csv, ahu_log.csv})
        ~/kaggle/out/validate/hvac/pid_water/  (log của Châu: dải setpoint, đối chiếu pid_water)
Output: ~/kaggle/out/day3/e1a_dev/{e1a_dev_table.csv, e1a_check.csv, fig_*.png}
Chạy : python day3_e1a_dev_analysis.py <thư mục giải nén>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

K0 = 273.15
OUT = Path.home() / "kaggle" / "out"
VAL = OUT / "validate" / "hvac" / "pid_water"
FOUT = OUT / "day3" / "e1a_dev"
W = {"p": 0.6, "e": 0.2, "c": 0.2}
COL = {"pid_water": "#2a6fdb", "pid_sensor_band": "#8e44ad", "pid_worst_zone": "#c0392b",
       "pid_sensor_band_worst_zone": "#e67e22", "pid_no_setback": "#16a085", "pid_no_setback_worst_zone": "#7f8c8d"}


def band(scenario, n):
    """Dải setpoint theo bước (không phụ thuộc policy) + nhiệt độ từng phòng của pid_water (Châu)."""
    tag = scenario.replace("/", "__")
    z = pd.read_parquet(VAL / f"zones_{tag}.parquet")
    z = z[z.step < n]
    uni = z.groupby("step")[["heat_sp_c", "cool_sp_c"]].agg(lambda s: s.max() - s.min()).to_numpy().max()
    b = z.groupby("step")[["heat_sp_c", "cool_sp_c"]].median()
    temps = z.pivot(index="step", columns="zone", values="temp_c")
    return b, temps, uni


def load_run(d):
    rc = pd.read_csv(d / "reward_components.csv")
    ts = pd.read_csv(d / "timeseries.csv")
    ahu = pd.read_csv(d / "ahu_log.csv")
    return rc, ts, ahu


def analyse(scenario, policy, d, b):
    rc, ts, ahu = load_run(d)
    n = len(rc)
    occ = (rc.total_occupancy > 0).to_numpy()
    wsum = sum(W.values())
    comfort = W["p"] * rc.normalized_productivity_regret / wsum
    ec = -(W["e"] * rc.normalized_energy_cost + W["c"] * rc.normalized_carbon_emission) / wsum
    zt = ts[[c for c in ts.columns if c.startswith("zone_")]].to_numpy() - K0
    # timeseries.csv của Chiến ghi nhiệt độ TRƯỚC bước t (dòng 0 = 294 K ban đầu) → dịch 1 bước cho khớp reward
    # (đã kiểm: sau khi dịch, khớp tuyệt đối log zone_reward_infos của Châu)
    zt = np.vstack([zt[1:], zt[-1:]])
    lo, hi = b.heat_sp_c.to_numpy()[:n, None], b.cool_sp_c.to_numpy()[:n, None]
    dev = np.maximum(0, np.maximum(zt - hi, lo - zt))
    do = dev[occ]
    run = ahu[[c for c in ahu.columns if c.startswith("ahu_run_cmds_")]].to_numpy().mean(axis=1)
    tog = np.abs(np.diff(run)) > 1e-6
    return {
        "scenario": scenario, "policy": policy, "steps": n,
        "total_reward": rc.agent_reward.sum(), "lb_score": abs(rc.agent_reward.mean()),
        "occ_comfort_loss": -comfort[occ].sum(), "occ_ec_loss": -ec[occ].sum(), "unocc_ec_loss": -ec[~occ].sum(),
        "decomp_err": float(np.abs(rc.agent_reward - comfort - ec).max()),
        "mean_dev_occ_k": do.mean(), "p95_dev_occ_k": np.quantile(do, .95),
        "violation_gt_1k_pct": (do > 1).mean() * 100,
        "hot_share_pct": 100 * (zt[occ] > hi[occ]).sum() / max(1, (do > 0).sum()),
        "worst_zone_mean_dev_k": do.mean(axis=0).max(),
        "zone_spread_occ_k": (zt[occ].max(axis=1) - zt[occ].min(axis=1)).mean(),
        "ahu_toggle_occ_pct": tog[occ[1:]].mean() * 100, "ahu_on_occ_pct": run[occ].mean() * 100,
    }, (zt, dev, occ, run)


def plot_window(scenario, series, b, a=216, ndays=3):
    pols = list(series)
    e = a + ndays * 288
    fig, axes = plt.subplots(len(pols) + 1, 1, figsize=(14, 2.3 * len(pols) + 2.2), sharex=True,
                             gridspec_kw={"height_ratios": [3] * len(pols) + [1.6]})
    t = np.arange(e - a) / 12.0
    for ax, p in zip(axes, pols):
        zt, dev, occ, run = series[p]
        w = zt[a:e]
        c = COL.get(p, "#555")
        ax.fill_between(t, np.quantile(w, .1, axis=1), np.quantile(w, .9, axis=1), color=c, alpha=.25, lw=0,
                        label="p10–p90 phòng")
        ax.plot(t, w.mean(axis=1), color=c, lw=1.3, label="TB phòng")
        ax.plot(t, w.max(axis=1), color="#c0392b", lw=.7, label="nóng nhất")
        ax.plot(t, w.min(axis=1), color="#2471a3", lw=.7, label="lạnh nhất")
        ax.plot(t, b.heat_sp_c.to_numpy()[a:e], "k--", lw=.7, label="dải setpoint")
        ax.plot(t, b.cool_sp_c.to_numpy()[a:e], "k--", lw=.7)
        ax.fill_between(t, 0, 1, where=occ[a:e], transform=ax.get_xaxis_transform(), color="#999", alpha=.08, lw=0)
        d = dev[a:e][occ[a:e]]
        ax.set_title(f"{p} — trong cửa sổ: lệch TB {d.mean():.2f} K, chênh nóng–lạnh "
                     f"{(w[occ[a:e]].max(1) - w[occ[a:e]].min(1)).mean():.1f} K", fontsize=9, loc="left")
        ax.set_ylabel("°C"); ax.grid(alpha=.3)
    axes[0].legend(fontsize=7, ncol=5, loc="upper right")
    for p in pols:
        axes[-1].step(t, series[p][3][a:e], where="post", color=COL.get(p, "#555"), lw=.8, alpha=.85, label=p)
    axes[-1].set_ylabel("AHU bật"); axes[-1].set_ylim(-.05, 1.05); axes[-1].grid(alpha=.3)
    axes[-1].legend(fontsize=7, ncol=3, loc="upper right")
    axes[-1].set_xlabel(f"giờ kể từ thứ Hai 00:00 (bước {a}); nền xám = có người")
    fig.suptitle(f"Critical Points bộ 1 + E1a — {scenario} (log Chiến, 2016 bước)", fontsize=11)
    fig.tight_layout()
    f = FOUT / f"fig_day3_e1a_{scenario.split('/')[1]}.png"
    fig.savefig(f, dpi=115); plt.close(fig)
    return f


def plot_dist(all_series):
    scen = list(all_series)
    fig, axes = plt.subplots(1, len(scen), figsize=(5.5 * len(scen), 4.4), squeeze=False)
    for ax, s in zip(axes[0], scen):
        pols = list(all_series[s])
        vals = [all_series[s][p][1][all_series[s][p][2]].mean(axis=0) for p in pols]
        bp = ax.boxplot(vals, tick_labels=[p.replace("pid_", "").replace("_", "\n") for p in pols], patch_artist=True)
        for patch, p in zip(bp["boxes"], pols):
            patch.set_facecolor(COL.get(p, "#555")); patch.set_alpha(.5)
        ax.set_title(s, fontsize=10); ax.grid(alpha=.3, axis="y"); ax.tick_params(axis="x", labelsize=7)
        ax.set_ylabel("lệch TB từng phòng khi có người (K)")
    fig.suptitle("E1a — phân bố độ lệch theo phòng (Dev, 2016 bước)", fontsize=11)
    fig.tight_layout()
    f = FOUT / "fig_day3_e1a_dist.png"
    fig.savefig(f, dpi=115); plt.close(fig)
    return f


def main():
    root = Path(sys.argv[1])
    man = json.load(open(root / "manifest.json"))
    dev = json.load(open(OUT / "splits.json"))["dev"]
    FOUT.mkdir(parents=True, exist_ok=True)
    rows, checks, all_series = [], [], {}
    by_s = {}
    for r in man["runs"]:
        assert r["scenario"] in dev, f"{r['scenario']} không thuộc Dev"
        by_s.setdefault(r["scenario"], []).append(r)
    for s, runs in by_s.items():
        n = runs[0]["total_steps"]
        b, my_temps, uni = band(s, n)
        my = pd.read_csv(VAL / f"steps_{s.replace('/', '__')}.csv.gz").iloc[:n]
        series = {}
        for r in runs:
            m, ser = analyse(s, r["policy"], root / r["folder"], b)
            m["manifest_reward_match"] = abs(m["total_reward"] - r["total_reward"]) < 1e-6
            rows.append(m); series[r["policy"]] = ser
            if r["policy"] == "pid_water":
                zt = ser[0]
                mine = np.sort(my_temps.to_numpy(), axis=1)[:-1]
                checks.append({"scenario": s, "chien_total_reward": m["total_reward"],
                               "chau_total_reward_prefix": my.reward.sum(),
                               "reward_abs_diff": abs(m["total_reward"] - my.reward.sum()),
                               "zone_temp_max_diff_k(sorted)": float(np.abs(np.sort(zt, axis=1)[:-1] - mine).max()),
                               "setpoint_same_all_zones": uni < 1e-9})
        all_series[s] = series
        print("vẽ", plot_window(s, series, b))
    print("vẽ", plot_dist(all_series))
    t = pd.DataFrame(rows)
    ref = t[t.policy == "pid_water"].set_index("scenario").lb_score
    t["lb_vs_pid_water_pct"] = (t.lb_score / t.scenario.map(ref) - 1) * 100
    t.to_csv(FOUT / "e1a_dev_table.csv", index=False)
    c = pd.DataFrame(checks); c.to_csv(FOUT / "e1a_check.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print(c.to_string(index=False))
        print(t.drop(columns=["steps", "total_reward"]).to_string(index=False))


if __name__ == "__main__":
    main()
