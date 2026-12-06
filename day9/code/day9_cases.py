"""Ngày 9 (Châu) — ca thành công / thất bại cho phần Discussion, từ log thật đã có (không chạy mô phỏng mới).

Ca TC-1  PID_best (sưởi/làm mát sớm 60') vs pid_water — Singapore b2: hình CP bộ 2 Ngày 4 (fig_day4_cp2_chien_singapore_1.png).
Ca TC-2  Residual E2a ck75 vs PID_best — Phoenix b8 (Val-Fast): giảm gió + reheat lúc có người → bớt năng lượng.
Ca TB-1  E1c Shutdown — Singapore b2: dao động 17↔28 °C sau khi bật lại (hình CP bộ 2 Ngày 4).
Ca TB-2  E2b .mean/0.2 ck100 — sửa reheat SAI hướng ở phòng đang nóng (Val-Fast, log từng phòng Ngày 7).
Ra ~/kaggle/out/day9/: fig_tc2_e2a_phoenix.png, fig_tb2_e2b_reheat.png, cases.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

K = Path.home() / "kaggle" / "out"
O = K / "day9"
O.mkdir(parents=True, exist_ok=True)
A = K / "ablation"
res = {}

# ---------- TC-2: E2a vs PID_best, Phoenix b8 ----------
sc = "building_train_8__phoenix_4"
b = pd.read_csv(A / "d6_pid_best/val_fast_2016" / f"steps_{sc}.csv.gz")
e = pd.read_csv(A / "d6_e2a_ck075/val_fast_2016" / f"steps_{sc}.csv.gz")
b["day"] = (b.hour.diff() < 0).cumsum()
dr = (e.reward - b.reward)
occ = b.occupied == 1
daily = pd.DataFrame({"day": b.day, "d": dr}).groupby("day").d.sum()
best_day = int(daily.idxmax())
m = (b.day == best_day).to_numpy()
kwh = lambda df, c: df[c].sum() * 300 / 3.6e6
res["TC2"] = {
    "scenario": "building_train_8/phoenix_4 (Val-Fast 2016 bước)",
    "lb_pid_best": float(abs(b.reward.mean())), "lb_e2a": float(abs(e.reward.mean())),
    "delta_pct": float((abs(e.reward.mean()) / abs(b.reward.mean()) - 1) * 100),
    "occ_damper_pid": float(b.damper_mean[occ].mean()), "occ_damper_e2a": float(e.damper_mean[occ].mean()),
    "occ_reheat_pid": float(b.reheat_mean[occ].mean()), "occ_reheat_e2a": float(e.reheat_mean[occ].mean()),
    "kwh": {c: [float(kwh(b, c)), float(kwh(e, c))] for c in ["blower_w", "ac_w", "gas_w", "pump_w"]},
    "occ_comfort_loss": [float(-b.comfort[occ].sum()), float(-e.comfort[occ].sum())],
    "energy_carbon_loss": [float(-(b.energy + b.carbon).sum()), float(-(e.energy + e.carbon).sum())],
    "best_day": best_day,
}
fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
x = b.step[m] * 5 / 60.0
x = x - x.iloc[0] + b.hour[m].iloc[0]
ax[0].plot(x, b.damper_mean[m], label="PID_best"); ax[0].plot(x, e.damper_mean[m], label="E2a ck75")
ax[0].set_ylabel("damper TB (0–1)")
ax[1].plot(x, b.reheat_mean[m], label="PID_best"); ax[1].plot(x, e.reheat_mean[m], label="E2a ck75")
ax[1].set_ylabel("reheat TB (0–1)")
ax[2].plot(x, (b.blower_w + b.ac_w)[m] / 1e3, label="PID_best quạt+lạnh")
ax[2].plot(x, (e.blower_w + e.ac_w)[m] / 1e3, label="E2a quạt+lạnh"); ax[2].set_ylabel("kW")
ax[3].plot(x, dr[m].cumsum(), color="g"); ax[3].axhline(0, color="k", lw=.7)
ax[3].set_ylabel("Σ(reward E2a − PID)"); ax[3].set_xlabel("giờ (tính từ đầu ngày)")
for a in ax:
    a.grid(alpha=.3)
    a.fill_between(x, 0, 1, where=occ[m], transform=a.get_xaxis_transform(), color="gold", alpha=.12)
ax[0].legend(fontsize=8); ax[2].legend(fontsize=8)
fig.suptitle(f"TC-2 — E2a giảm gió/reheat lúc có người, Phoenix b8, ngày {best_day} (vàng = có người)")
fig.tight_layout(); fig.savefig(O / "fig_tc2_e2a_phoenix.png", dpi=120); plt.close(fig)

# ---------- TB-2: E2b sửa reheat sai hướng ----------
rows = []
for f in sorted((K / "day7").glob("probe_e2b02_ck100_*.parquet")):
    p = pd.read_parquet(f)
    p["dr"] = p.fin_reheat - p.base_reheat
    hot = (p.temp_k > p.cool_sp) & p.ahu_on & (p.zone_occ > 0)
    rows.append({"scenario": f.stem.replace("probe_e2b02_ck100_", ""),
                 "hot_occ_steps": int(hot.sum()),
                 "reheat_up_when_hot_pct": float((p.dr[hot] > 0.005).mean() * 100) if hot.any() else np.nan,
                 "mean_dr_when_hot": float(p.dr[hot].mean()) if hot.any() else np.nan})
tb2 = pd.DataFrame(rows)
res["TB2"] = tb2.to_dict(orient="records")
pick = tb2.sort_values("hot_occ_steps", ascending=False).iloc[0].scenario
p = pd.read_parquet(K / "day7" / f"probe_e2b02_ck100_{pick}.parquet")
p["dr"] = p.fin_reheat - p.base_reheat
hot = (p.temp_k > p.cool_sp) & p.ahu_on & (p.zone_occ > 0)
room = p[hot].room.value_counts().index[0]
z = p[p.room == room].reset_index(drop=True)
day = (z.step // 288)
dsel = int(day[(z.temp_k > z.cool_sp) & z.ahu_on].value_counts().index[0])
zz = z[day == dsel]
h = (zz.step % 288) * 5 / 60.0 + 6.0
fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
ax[0].plot(h, zz.temp_k - 273.15, label="nhiệt độ phòng")
ax[0].plot(h, zz.cool_sp - 273.15, "k--", lw=.8, label="cận trên dải"); ax[0].plot(h, zz.heat_sp - 273.15, "k:", lw=.8, label="cận dưới")
ax[0].set_ylabel("°C"); ax[0].legend(fontsize=8)
ax[1].plot(h, (zz.base_reheat + 1) / 2, label="reheat PID_best")
ax[1].plot(h, (zz.fin_reheat + 1) / 2, label="reheat sau E2b")
ax[1].fill_between(h, 0, 1, where=(zz.temp_k > zz.cool_sp).to_numpy(), transform=ax[1].get_xaxis_transform(), color="r", alpha=.12, label="phòng quá nóng")
ax[1].set_ylabel("độ mở van (0–1)"); ax[1].set_xlabel("giờ (bước 0 = 06:00)"); ax[1].legend(fontsize=8)
for a in ax:
    a.grid(alpha=.3)
fig.suptitle(f"TB-2 — E2b (.mean/0.2) mở thêm reheat khi phòng đã quá nóng: {pick.replace('__', '/')}, {room}, ngày {dsel}")
fig.tight_layout(); fig.savefig(O / "fig_tb2_e2b_reheat.png", dpi=120); plt.close(fig)
res["TB2_pick"] = {"scenario": pick, "room": room, "day": dsel}

json.dump(res, open(O / "cases.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
