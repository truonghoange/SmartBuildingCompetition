"""Ngày 3 (Châu) — Biểu đồ Critical Points bộ 1 (chỉ tập Dev).

So sánh giữa các policy trên tòa 85 phòng (building_train_2):
  Hình 1  fig_day3_cp1_<kịch bản>.png   3 ngày làm việc: nhiệt độ phòng TB / nóng nhất / lạnh nhất / dải p10–p90
                                         + dải setpoint, và tỷ lệ AHU bật (cùng trục thời gian)
  Hình 2  fig_day3_cp1_dist.png          phân bố độ lệch theo phòng khi có người (mỗi kịch bản × policy)
  Bảng    day3_cp1_metrics.csv           độ lệch TB, p95, chênh nóng–lạnh, tỷ lệ AHU đổi trạng thái, ...

Nguồn dữ liệu: ~/kaggle/out/validate/hvac/<policy>/  (baseline, 8640 bước)
               ~/kaggle/out/ablation/<policy>/dev_<steps>/  (biến thể chạy bằng day3_ablation.py --split dev --save-zones)
Chạy:  python day3_critical_points.py [--policies pid_water fixed_setpoint E1a_x ...]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path.home() / "kaggle" / "out"
FOUT = OUT / "day3"
SCEN = ["building_train_2/phoenix_6", "building_train_2/singapore_1", "building_train_2/fairbanks_2"]
COLORS = {"pid_water": "#2a6fdb", "fixed_setpoint": "#d9822b", "pid": "#3a9d5d"}
EXTRA = ["#8e44ad", "#c0392b", "#16a085", "#7f8c8d"]
STEPS_PER_DAY = 288


def find(policy, scenario):
    tag = scenario.replace("/", "__")
    cands = [OUT / "validate" / "hvac" / policy] + sorted((OUT / "ablation" / policy).glob("dev_*"))
    for d in cands:
        s, z = d / f"steps_{tag}.csv.gz", d / f"zones_{tag}.parquet"
        if s.exists() and z.exists():
            return pd.read_csv(s), pd.read_parquet(z)
    return None, None


def pick_window(sdf, ndays=3):
    """Ngày làm việc liên tiếp đầu tiên ở tuần 2 trở đi (mỗi ngày đều có người); bắt đầu 00:00."""
    n = len(sdf) // STEPS_PER_DAY
    # step 0 = Chủ nhật 06:00 → nửa đêm đầu tiên ở step 216 (18h)
    off = 216
    for d0 in range(7, n - ndays):
        a = off + d0 * STEPS_PER_DAY
        ok = all(sdf.occupied.iloc[a + k * STEPS_PER_DAY: a + (k + 1) * STEPS_PER_DAY].sum() > 12
                 for k in range(ndays))
        if ok and a + ndays * STEPS_PER_DAY <= len(sdf):
            return a, a + ndays * STEPS_PER_DAY
    return 0, min(len(sdf), ndays * STEPS_PER_DAY)


def metrics(sdf, zdf, policy, scenario):
    occ_steps = set(sdf.step[sdf.occupied == 1])
    zo = zdf[zdf.step.isin(occ_steps)]
    per_step = zo.groupby("step").temp_c.agg(["min", "max", "mean"])
    per_zone = zo.groupby("zone").deviation_k.mean()
    ahu = sdf.ahu_on_frac.to_numpy()
    tog = np.abs(np.diff(ahu)) > 1e-6
    occ_next = (sdf.occupied == 1).to_numpy()[1:]
    cooling = sdf.oat_c > 20
    return {
        "scenario": scenario, "policy": policy, "steps": len(sdf), "num_zones": zdf.zone.nunique(),
        "lb_score": abs(sdf.reward.mean()),
        "mean_dev_occ_k": zo.deviation_k.mean(), "p95_dev_occ_k": zo.deviation_k.quantile(.95),
        "violation_gt_1k_pct": (zo.deviation_k > 1).mean() * 100,
        "hot_share_pct": 100 * (zo.temp_c > zo.cool_sp_c).sum() / max(1, (zo.deviation_k > 0).sum()),
        "zone_spread_occ_k": (per_step["max"] - per_step["min"]).mean(),
        "worst_zone_mean_dev_k": per_zone.max(), "zones_meandev_gt1k": int((per_zone > 1).sum()),
        "ahu_toggle_occ_pct": tog[occ_next].mean() * 100,
        "ahu_on_occ_pct": sdf.ahu_on_frac[sdf.occupied == 1].mean() * 100,
        "reheat_open_when_oat_gt20_pct": sdf.reheat_open_frac[cooling & (sdf.occupied == 1)].mean() * 100,
        "blower_kwh": sdf.blower_w.sum() * 300 / 3.6e6, "gas_kwh": sdf.gas_w.sum() * 300 / 3.6e6,
    }


def plot_window(scenario, data, colors):
    pols = list(data)
    first = data[pols[0]][0]
    a, b = pick_window(first)
    fig, axes = plt.subplots(len(pols) + 1, 1, figsize=(14, 2.6 * len(pols) + 2.4), sharex=True,
                             gridspec_kw={"height_ratios": [3] * len(pols) + [1.6]})
    for ax, p in zip(axes, pols):
        sdf, zdf = data[p]
        w = zdf[(zdf.step >= a) & (zdf.step < b)]
        g = w.groupby("step")
        t = (g.temp_c.mean().index.to_numpy() - a) / 12.0
        ax.fill_between(t, g.temp_c.quantile(.1).to_numpy(), g.temp_c.quantile(.9).to_numpy(),
                        color=colors[p], alpha=.25, lw=0, label="p10–p90 phòng")
        ax.plot(t, g.temp_c.mean().to_numpy(), color=colors[p], lw=1.4, label="TB phòng")
        ax.plot(t, g.temp_c.max().to_numpy(), color="#c0392b", lw=.8, label="phòng nóng nhất")
        ax.plot(t, g.temp_c.min().to_numpy(), color="#2471a3", lw=.8, label="phòng lạnh nhất")
        ax.plot(t, g.heat_sp_c.median().to_numpy(), "k--", lw=.7, label="dải setpoint")
        ax.plot(t, g.cool_sp_c.median().to_numpy(), "k--", lw=.7)
        occ = sdf.occupied.iloc[a:b].to_numpy()
        ax.fill_between(np.arange(b - a) / 12.0, 0, 1, where=occ > 0, transform=ax.get_xaxis_transform(),
                        color="#999", alpha=.08, lw=0)
        m = metrics(sdf.iloc[a:b], w, p, scenario)
        ax.set_title(f"{p} — LB(cả lượt) {abs(sdf.reward.mean()):.4f} · trong cửa sổ: lệch TB {m['mean_dev_occ_k']:.2f} K, "
                     f"chênh nóng–lạnh {m['zone_spread_occ_k']:.1f} K", fontsize=9, loc="left")
        ax.set_ylabel("°C")
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=7, ncol=5, loc="upper right")
    ax = axes[-1]
    for p in pols:
        sdf = data[p][0]
        ax.step(np.arange(b - a) / 12.0, sdf.ahu_on_frac.iloc[a:b].to_numpy(), where="post",
                color=colors[p], lw=.8, alpha=.85, label=p)
    ax.set_ylabel("AHU bật")
    ax.set_ylim(-.05, 1.05)
    ax.legend(fontsize=7, ncol=len(pols), loc="upper right")
    ax.grid(alpha=.3)
    ax.set_xlabel(f"giờ kể từ bước {a} (nền xám = có người)")
    fig.suptitle(f"Critical Points bộ 1 — {scenario} ({first.shape[0]} bước, 3 ngày làm việc)", fontsize=11)
    fig.tight_layout()
    f = FOUT / f"fig_day3_cp1_{scenario.split('/')[1]}.png"
    fig.savefig(f, dpi=120)
    plt.close(fig)
    return f


def plot_dist(all_data, colors):
    scen = list(all_data)
    fig, axes = plt.subplots(1, len(scen), figsize=(5 * len(scen), 4), squeeze=False)
    for ax, s in zip(axes[0], scen):
        pols = list(all_data[s])
        vals = []
        for p in pols:
            sdf, zdf = all_data[s][p]
            zo = zdf[zdf.step.isin(set(sdf.step[sdf.occupied == 1]))]
            vals.append(zo.groupby("zone").deviation_k.mean().to_numpy())
        bp = ax.boxplot(vals, tick_labels=pols, patch_artist=True, showfliers=True)
        for patch, p in zip(bp["boxes"], pols):
            patch.set_facecolor(colors[p]); patch.set_alpha(.5)
        ax.set_title(s.split("/")[1], fontsize=10)
        ax.set_ylabel("độ lệch TB từng phòng khi có người (K)")
        ax.grid(alpha=.3, axis="y")
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Phân bố độ lệch theo phòng (mỗi điểm = 1 trong 85 phòng)", fontsize=11)
    fig.tight_layout()
    f = FOUT / "fig_day3_cp1_dist.png"
    fig.savefig(f, dpi=120)
    plt.close(fig)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="*", default=["pid_water", "fixed_setpoint", "pid"])
    ap.add_argument("--scenarios", nargs="*", default=SCEN)
    a = ap.parse_args()
    import json
    dev = json.load(open(OUT / "splits.json"))["dev"]
    assert set(a.scenarios) <= set(dev), "Critical Points chỉ vẽ trên Dev"
    FOUT.mkdir(parents=True, exist_ok=True)
    colors = dict(COLORS)
    for i, p in enumerate(x for x in a.policies if x not in COLORS):
        colors[p] = EXTRA[i % len(EXTRA)]
    all_data, rows = {}, []
    for s in a.scenarios:
        d = {}
        for p in a.policies:
            sdf, zdf = find(p, s)
            if sdf is None:
                print(f"thiếu {p} {s}")
                continue
            d[p] = (sdf, zdf)
            rows.append(metrics(sdf, zdf, p, s))
        if d:
            all_data[s] = d
            print("vẽ", plot_window(s, d, colors))
    print("vẽ", plot_dist(all_data, colors))
    t = pd.DataFrame(rows)
    t.to_csv(FOUT / "day3_cp1_metrics.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
