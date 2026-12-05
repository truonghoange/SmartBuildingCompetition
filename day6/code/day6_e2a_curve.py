"""Ngày 6 (Châu) — đường cong Val-Fast theo checkpoint E2a + độ bền seed + hành vi residual.

Đọc ~/kaggle/out/ablation/d6_*/val_fast_2016/ và ~/kaggle/out/v8/seed/d6_*/.
Ra ~/kaggle/out/day6/: e2a_curve.csv, e2a_seed.csv, e2a_action_diff.csv, fig_e2a_curve.png
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

K = Path.home() / "kaggle" / "out"
A, S, O = K / "ablation", K / "v8" / "seed", K / "day6"
O.mkdir(parents=True, exist_ok=True)
CK = {"d6_pid_best": 0, "d6_e2a_ck025": 25, "d6_e2a_ck050": 50, "d6_e2a_ck075": 75, "d6_e2a_ck100": 100, "d6_e2a_ck120": 120}


def short(s):
    return s.split("/")[0][-1] + s.split("/")[1][:4]


rows = []
for n, u in CK.items():
    for f in glob.glob(str(A / n / "val_fast_2016" / "summary_*.json")):
        j = json.load(open(f)); rows.append({"update": u, "scenario": j["scenario"], "lb": j["lb_score"],
                                              "occ_comfort": j["occ_comfort_loss"], "occ_ec": j["occ_energy_carbon_loss"],
                                              "unocc_ec": j["unocc_energy_carbon_loss"]})
c = pd.DataFrame(rows)
piv = c.pivot(index="scenario", columns="update", values="lb")
ref = piv[0]
curve = pd.DataFrame({"mean_lb": piv.mean(), "delta_vs_pid_pct": (piv.mean() / ref.mean() - 1) * 100,
                      "wins": (piv.lt(ref, axis=0) & piv.ne(ref, axis=0)).sum()})
c.to_csv(O / "e2a_curve.csv", index=False)
print(curve.round(5).to_string()); print(((piv.div(ref, axis=0) - 1) * 100).round(1).rename(index=short).to_string())

# seed
sr = []
for n in ["d6_pid_best", "d6_e2a_ck075", "d6_e2a_ck120"]:
    for f in glob.glob(str(S / n / "summary_*_s*.json")):
        j = json.load(open(f)); sr.append({"update": CK[n], "scenario": j["scenario"], "seed": j["seed"], "lb": j["lb_score"]})
    for _, r in c[c["update"] == CK[n]].iterrows():
        sr.append({"update": CK[n], "scenario": r.scenario, "seed": "mac_dinh", "lb": r.lb})
sd = pd.DataFrame(sr); sd.to_csv(O / "e2a_seed.csv", index=False)
m = sd.groupby(["seed", "update"]).lb.mean().unstack()
print("\nTrung bình 5 kịch bản theo seed:"); print(m.round(5).to_string())
print("Δ vs PID theo seed (%):"); print(((m.div(m[0], axis=0) - 1) * 100).drop(columns=0).round(2).to_string())

# hành vi residual: so damper/reheat TB với PID theo giờ & kịch bản (ck075)
dd = []
for s in piv.index:
    t = s.replace("/", "__")
    b = pd.read_csv(A / "d6_pid_best" / "val_fast_2016" / f"steps_{t}.csv.gz")
    for n in ["d6_e2a_ck075", "d6_e2a_ck120"]:
        e = pd.read_csv(A / n / "val_fast_2016" / f"steps_{t}.csv.gz")
        x = pd.DataFrame({"hour": b.hour.astype(int), "occ": b.occupied, "d_damper": e.damper_mean - b.damper_mean,
                          "d_reheat": e.reheat_mean - b.reheat_mean, "d_reward": e.reward - b.reward})
        x["scenario"], x["update"] = s, CK[n]
        dd.append(x)
dd = pd.concat(dd)
by_sc = dd.groupby(["update", "scenario"])[["d_damper", "d_reheat", "d_reward"]].mean()
by_sc.to_csv(O / "e2a_action_diff.csv")
print("\nΔ damper/reheat TB (0–1) và Δ reward/bước so với PID:"); print(by_sc.round(4).to_string())
print(dd[dd["update"] == 75].groupby("occ")[["d_damper", "d_reheat", "d_reward"]].mean().round(4).to_string())

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].plot(curve.index, curve.mean_lb, "o-", label="E2a (residual PPO)")
ax[0].axhline(ref.mean(), color="k", ls="--", label="PID_best (Precondition60)")
for sdv in [101, 202]:
    if sdv in m.index:
        ax[0].plot(m.columns, m.loc[sdv], "x:", label=f"seed {sdv}")
ax[0].set_xlabel("update"); ax[0].set_ylabel("Val-Fast LB (5 × 2016 bước)"); ax[0].legend(); ax[0].grid(alpha=.3)
for s in piv.index:
    ax[1].plot(piv.columns, (piv.loc[s] / ref[s] - 1) * 100, "o-", label=short(s))
ax[1].axhline(0, color="k", lw=.8); ax[1].set_xlabel("update"); ax[1].set_ylabel("Δ vs PID_best (%)")
ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
fig.suptitle("E2a — đường cong Val-Fast theo checkpoint"); fig.tight_layout(); fig.savefig(O / "fig_e2a_curve.png", dpi=120)
