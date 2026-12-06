"""Ngày 8 (Châu) — 2 biểu đồ cốt lõi cho báo cáo + bảng Val-Full VAV Residual.

Hình 1: đường cong học E2a (.sum/0.2), E2b (.mean/0.2, .mean/0.4): Val-Fast LB theo update (vạch PID_best),
        joint_clip_fraction và effective_action_diff theo update (log train, trung bình trượt 5 update).
Hình 2: Val-Full theo khí hậu (gộp tòa 7 + 8): pid_water (PID_v0), PID_best, E2a ck75 (TB 3 seed ± min/max), E2c.
Nguồn: day6/input/e2a/training.json, day7/input/.../day7/{comparison.json, e2b_mean_*/training.json},
       day8/input/.../day9/comparison.json (Hoàng, seed 42, cùng bộ chấm), day7/output/data/e2a_val_full_seeds.csv (Châu, seed 101/202).
Chạy từ thư mục gốc dự án:  python day8/code/day8_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

R = Path(__file__).resolve().parents[2]
O = R / "day8" / "output"
H7 = R / "day7/input/team_hvac/results/day7"
H9 = R / "day8/input/team_hvac/results/day9"
O.mkdir(parents=True, exist_ok=True)

# ---------- Hình 1 ----------
runs = {"E2a .sum/0.2": R / "day6/input/e2a/training.json",
        "E2b .mean/0.2": H7 / "e2b_mean_0.2/training.json",
        "E2b .mean/0.4": H7 / "e2b_mean_0.4/training.json"}
comp = json.load(open(H7 / "comparison.json"))
pid_vf = comp["pid_only"]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
curve_rows = []
for name, p in runs.items():
    t = pd.DataFrame(json.load(open(p)))
    sc = {int(k): v for k, v in comp["runs"][name]["scores_by_update"].items() if k != "pid_only"}
    xs = sorted(sc)
    ax[0].plot(xs, [sc[x] for x in xs], "o-", label=name)
    ax[1].plot(t["update"].to_numpy(), t.joint_clip_fraction.rolling(5, min_periods=1).mean().to_numpy(), label=name)
    ax[2].plot(t["update"].to_numpy(), t.effective_action_diff.rolling(5, min_periods=1).mean().to_numpy(), label=name)
    for x in xs:
        row = t[t["update"] == x]
        curve_rows.append({"run": name, "update": x, "val_fast_lb": sc[x],
                           "delta_vs_pid_pct": (sc[x] / pid_vf - 1) * 100,
                           "joint_clip_fraction": float(row.joint_clip_fraction.iloc[0]) if len(row) else None,
                           "effective_action_diff": float(row.effective_action_diff.iloc[0]) if len(row) else None})
ax[0].axhline(pid_vf, color="k", ls="--", label="PID_best")
ax[0].set(title="Val-Fast LB (5 × 2016 bước, seed 42)", xlabel="update", ylabel="LB (thấp = tốt)")
ax[1].axhline(0.4, color="r", ls=":", lw=.8, label="ngưỡng 5A (0.4)")
ax[1].set(title="joint_clip_fraction (TB trượt 5)", xlabel="update")
ax[2].axhline(0.05, color="r", ls=":", lw=.8, label="ngưỡng 5C (0.05)")
ax[2].set(title="effective_action_diff = mean|a_final − a_base| (TB trượt 5)", xlabel="update")
for a in ax:
    a.grid(alpha=.3); a.legend(fontsize=8)
fig.suptitle("Hình 1 — Đường cong học Residual PPO trên PID_best: E2a (.sum) vs E2b (.mean)")
fig.tight_layout(); fig.savefig(O / "fig1_learning_curves.png", dpi=130); plt.close(fig)
pd.DataFrame(curve_rows).to_csv(O / "fig1_learning_curves.csv", index=False)

# ---------- Hình 2 ----------
c9 = json.load(open(H9 / "comparison.json"))["scores_by_candidate"]
# pid_water của Hoàng (= baseline_returns.json "shipped", mean 0.05555) KHÔNG chạy cùng bộ chấm → dùng pid_water Châu chạy
# cùng bộ chấm với PID_best (day5 val_full_8640_scenario.csv); PID_best của hai bên khớp từng chữ số.
rows = [{"policy": k, "seed": 42, "scenario": s, "lb": v["score"]} for k, d in c9.items() if k != "pid_water" for s, v in d.items()]
v5 = pd.read_csv(R / "day5/output/val_full/val_full_8640_scenario.csv")
rows += [{"policy": "pid_water", "seed": 42, "scenario": r.scenario, "lb": r.lb_score}
         for _, r in v5[v5.policy == "pid_water"].iterrows()]
sd = pd.read_csv(R / "day7/output/data/e2a_val_full_seeds.csv")
for _, r in sd.iterrows():
    rows += [{"policy": "pid_best", "seed": int(r.seed), "scenario": r.sc, "lb": r.d7_pid_best},
             {"policy": "e2a", "seed": int(r.seed), "scenario": r.sc, "lb": r.d7_e2a_ck075}]
d = pd.DataFrame(rows)
d["climate"] = d.scenario.str.split("/").str[1].str.rsplit("_", n=1).str[0]
d.to_csv(O / "fig2_val_full_long.csv", index=False)
per_seed = d.groupby(["policy", "seed", "climate"]).lb.mean().reset_index()
agg = per_seed.groupby(["policy", "climate"]).lb.agg(["mean", "min", "max", "count"]).reset_index()
overall = d.groupby(["policy", "seed"]).lb.mean().groupby("policy").agg(["mean", "min", "max", "count"])
order = [("pid_water", "PID_v0 (pid_water)"), ("pid_best", "PID_best (Precondition60)"),
         ("e2a", "Residual PPO E2a ck75"), ("e2c", "E2c (AHU + VAV) ck25")]
climates = ["atlanta", "denver", "fairbanks", "phoenix", "singapore"]
fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [3, 1]})
w = 0.2
for i, (k, lab) in enumerate(order):
    g = agg[agg.policy == k].set_index("climate").reindex(climates)
    x = [j + (i - 1.5) * w for j in range(len(climates))]
    err = [(g["mean"] - g["min"]).values, (g["max"] - g["mean"]).values] if g["count"].max() > 1 else None
    ax[0].bar(x, g["mean"].to_numpy(), w, yerr=err, capsize=3, label=lab + (" — TB 3 seed" if g["count"].max() > 1 else ""))
    o = overall.loc[k]
    ax[1].bar(i, o["mean"], 0.6, yerr=[[o["mean"] - o["min"]], [o["max"] - o["mean"]]] if o["count"] > 1 else None, capsize=3)
    ax[1].text(i, o["mean"], f"{o['mean']:.4f}", ha="center", va="bottom", fontsize=8)
ax[0].set_xticks(range(len(climates))); ax[0].set_xticklabels(climates)
ax[0].set(title="Val-Full theo khí hậu (TB tòa 7 + 8, 8640 bước)", ylabel="LB (thấp = tốt)")
ax[0].legend(fontsize=8); ax[0].grid(alpha=.3, axis="y")
ax[1].set_xticks(range(len(order))); ax[1].set_xticklabels(["PID_v0", "PID_best", "E2a", "E2c"])
ax[1].set(title="Val-Full trung bình 10 kịch bản"); ax[1].grid(alpha=.3, axis="y")
ax[1].set_ylim(0.044, 0.0615)
fig.suptitle("Hình 2 — PID_v0 vs PID_best vs Residual PPO trên Val-Full (thanh lỗi = min/max qua seed 42/101/202)")
fig.tight_layout(); fig.savefig(O / "fig2_val_full_by_climate.png", dpi=130); plt.close(fig)
tab = agg.pivot(index="climate", columns="policy", values="mean")[[k for k, _ in order]]
tab.loc["TB 10 kịch bản"] = overall["mean"].reindex([k for k, _ in order])
tab.to_csv(O / "fig2_val_full_by_climate.csv")
print(tab.round(5).to_string())
print(overall.round(5).to_string())
print(pd.DataFrame(curve_rows).round(4).to_string(index=False))
