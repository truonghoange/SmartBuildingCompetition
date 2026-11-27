"""Nhiệm vụ v1 của Châu (Thành viên B - CPU):
1. Đánh giá công bằng (seed=42, max_steps=2016 = 7 ngày) toàn bộ các mô hình trên:
   - Tập Seen (Train): building_train_1/fairbanks_1 (39z), building_train_2/phoenix_6 (85z)
   - Tập Unseen (Validation): building_train_8/phoenix_4 (30z), building_train_8/fairbanks_8 (30z),
                              building_train_7/denver_5 (36z), building_train_7/atlanta_8 (36z)
2. Bóc tách đầy đủ chỉ số vật lý cho Bảng 1 (Ablation Study) và Bảng 2 (Generalization):
   - Tổng Reward, Leaderboard Score = |mean_step_reward| (càng thấp càng tốt)
   - Tổng chi phí năng lượng USD (Điện + Gas), phát thải Carbon (kg), Tỷ lệ vi phạm nhiệt độ (%) trong giờ làm việc.
3. Xuất log chuỗi thời gian (Code 4 Mục 4.4) và vẽ 4 biểu đồ 300 DPI chuẩn học thuật cho báo cáo.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from cam_nang_v1.core import (
    OUT_DIR,
    TRAIN_SCENARIOS,
    VAL_SCENARIOS,
    PerZoneActorCritic,
    ResidualEnv,
    ZeroBaseController,
    make_tuned_pid_factory,
    scenario_context,
)


CLIMATE_LABELS = {
    "fairbanks_1": "Cực lạnh (Fairbanks)",
    "fairbanks_8": "Cực lạnh (Fairbanks)",
    "phoenix_6": "Nóng khô (Phoenix)",
    "phoenix_4": "Nóng khô (Phoenix)",
    "denver_5": "Lạnh khô (Denver)",
    "atlanta_8": "Ôn hòa ẩm (Atlanta)",
}


def _eval_worker(task: dict) -> dict:
    """Chấm điểm 1 mô hình trên 1 kịch bản kèm hook đo năng lượng & vi phạm nhiệt độ."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    model_key = task["model_key"]
    bld = task["building"]
    weather = task["weather"]
    split = task["split"]
    max_steps = task["max_steps"]
    seed = task["seed"]
    tuned_params = task["tuned_params"]
    ckpt_path = Path(task["ckpt_path"]) if task["ckpt_path"] else None
    delta_scale = float(task["delta_scale"])
    use_zero_base = bool(task["use_zero_base"])
    save_timeseries = bool(task["save_timeseries"])

    t0 = perf_counter()
    agent = None
    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        agent = PerZoneActorCritic(obs_dim=14, act_dim=2, hidden_dim=64, near_zero_init=True)
        agent.load_state_dict(state_dict)
        agent.eval()

    ctrl_factory = ZeroBaseController if use_zero_base else make_tuned_pid_factory(tuned_params)

    elec_usd = 0.0
    gas_usd = 0.0
    carbon_kg = 0.0
    prod_regret_usd = 0.0
    norm_energy_sum = 0.0

    records = []
    total_reward = 0.0
    occupied_zone_steps = 0
    violated_zone_steps = 0
    occupied_violation_kelvin_sum = 0.0

    with scenario_context(bld, weather) as (raw_env, meta):
        orig_compute = raw_env.reward_function.compute_reward
        step_energy = [0.0, 0.0, 0.0]

        def hooked_compute(info):
            resp = orig_compute(info)
            e_c = float(resp.electricity_energy_cost)
            g_c = float(resp.natural_gas_energy_cost)
            c_k = float(resp.carbon_emitted)
            step_energy[0] = e_c + g_c
            step_energy[1] = c_k
            step_energy[2] = float(-resp.productivity_regret)
            nonlocal elec_usd, gas_usd, carbon_kg, prod_regret_usd, norm_energy_sum
            elec_usd += e_c
            gas_usd += g_c
            carbon_kg += c_k
            prod_regret_usd += float(-resp.productivity_regret)
            norm_energy_sum += float(resp.normalized_energy_cost)
            return resp

        raw_env.reward_function.compute_reward = hooked_compute

        env = ResidualEnv(raw_env, meta, controller_factory=ctrl_factory, delta_scale=delta_scale)
        n_zones = len(env.features.zone_ids)
        feats, _ = env.reset(seed=seed)

        for step in range(max_steps):
            # Trạng thái nhiệt độ TRƯỚC hành động bước này để log đồ thị trực quan
            z_k, h_k, c_k = env.features.decode_temperatures_kelvin(env._last_obs)
            base_vav = env._base_action["continuous_action"][env.features.action_indices].copy()
            comfort_now = float(feats[0, 8])
            comfort_soon = float(feats[0, 9])

            if agent is None:
                residual = np.zeros(env.residual_shape, dtype=np.float32)
            else:
                with torch.no_grad():
                    obs_t = torch.tensor(feats, dtype=torch.float32)
                    mean_act = agent.actor_net(obs_t).cpu().numpy()
                residual = np.clip(mean_act, -1.0, 1.0)

            composed = env.compose_action(residual)
            final_vav = composed["continuous_action"][env.features.action_indices]

            feats, r, term, trunc, _ = env.step(residual)
            total_reward += float(r)

            # Đo vi phạm nhiệt độ tại thời điểm kết thúc bước (trạng thái mới sau tác động)
            z_next, h_next, c_next = env.features.decode_temperatures_kelvin(env._last_obs)
            c_now_next = float(feats[0, 8])
            heat_shortfall = np.maximum(0.0, h_next - z_next)
            cool_excess = np.maximum(0.0, z_next - c_next)
            zone_viol_k = heat_shortfall + cool_excess
            # Ngưỡng sai số số học nhỏ 0.05 K để phân biệt chạm biên với vi phạm thực
            viol_mask = zone_viol_k > 0.05
            if c_now_next > 0.5:
                occupied_zone_steps += n_zones
                violated_zone_steps += int(np.sum(viol_mask))
                occupied_violation_kelvin_sum += float(np.sum(zone_viol_k))

            if save_timeseries:
                # Chuyển lệnh van [-1, 1] sang % mở [0, 100] để biểu đồ vật lý dễ đọc
                base_damper_pct = float(np.mean((base_vav[:, 0] + 1.0) * 50.0))
                final_damper_pct = float(np.mean((final_vav[:, 0] + 1.0) * 50.0))
                base_reheat_pct = float(np.mean((base_vav[:, 1] + 1.0) * 50.0))
                final_reheat_pct = float(np.mean((final_vav[:, 1] + 1.0) * 50.0))
                # Chọn cả phòng trung bình và phòng tệ nhất (zone 0 & min/max) để vẽ biểu đồ rõ nét
                records.append({
                    "step": step,
                    "hours": step * 5.0 / 60.0,
                    "reward": float(r),
                    "energy_cost_usd": step_energy[0],
                    "comfort_loss_usd": step_energy[2],
                    "mean_zone_temp_C": float(np.mean(z_k) - 273.15),
                    "min_zone_temp_C": float(np.min(z_k) - 273.15),
                    "max_zone_temp_C": float(np.max(z_k) - 273.15),
                    "zone0_temp_C": float(z_k[0] - 273.15),
                    "heating_sp_C": float(np.mean(h_k) - 273.15),
                    "cooling_sp_C": float(np.mean(c_k) - 273.15),
                    "mean_heating_gap_K": float(np.mean(feats[:, 0]) * 5.0),
                    "mean_cooling_gap_K": float(np.mean(feats[:, 1]) * 5.0),
                    "comfort_now": comfort_now,
                    "comfort_soon": comfort_soon,
                    "base_damper_pct": base_damper_pct,
                    "final_damper_pct": final_damper_pct,
                    "base_reheat_pct": base_reheat_pct,
                    "final_reheat_pct": final_reheat_pct,
                    "mean_residual_damper": float(np.mean(residual[:, 0])),
                    "mean_residual_reheat": float(np.mean(residual[:, 1])),
                    "mean_abs_residual_damper": float(np.mean(np.abs(residual[:, 0]))),
                    "mean_abs_residual_reheat": float(np.mean(np.abs(residual[:, 1]))),
                    "violated_zones_count": int(np.sum(viol_mask)),
                })

            if term or trunc:
                break

    if save_timeseries and records:
        ts_dir = OUT_DIR / "timeseries"
        ts_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(
            ts_dir / f"ts_{bld}_{weather}_{model_key}.csv", index=False
        )

    steps_done = max_steps
    viol_pct = (100.0 * violated_zone_steps / occupied_zone_steps) if occupied_zone_steps > 0 else 0.0
    mean_viol_k = (occupied_violation_kelvin_sum / occupied_zone_steps) if occupied_zone_steps > 0 else 0.0

    return {
        "model": model_key,
        "scenario": f"{bld}/{weather}",
        "building": bld,
        "weather": weather,
        "climate": CLIMATE_LABELS.get(weather, weather),
        "split": split,
        "zones": n_zones,
        "steps": steps_done,
        "total_reward": total_reward,
        "mean_step_reward": total_reward / steps_done,
        "leaderboard_score": abs(total_reward) / steps_done,
        "energy_cost_usd": elec_usd + gas_usd,
        "electricity_cost_usd": elec_usd,
        "gas_cost_usd": gas_usd,
        "carbon_kg": carbon_kg,
        "comfort_loss_usd": prod_regret_usd,
        "normalized_energy_sum": norm_energy_sum,
        "temp_violation_pct": viol_pct,
        "mean_violation_K": mean_viol_k,
        "seconds": round(perf_counter() - t0, 2),
    }


def generate_plots(df_res: pd.DataFrame, best_res_key: str):
    charts_dir = OUT_DIR / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.facecolor": "white",
    })

    # --- BIỂU ĐỒ 1: Đường cong huấn luyện Pure PPO vs Residual PPO ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=300)

    # Panel A: 16 updates trên building_train_1/fairbanks_1 (Code 2)
    p_single = OUT_DIR / "pure_ppo_v1_single_training.csv"
    r_single = OUT_DIR / "hoang_ppo_v1_single_training.csv"
    if p_single.is_file() and r_single.is_file():
        df_ps = pd.read_csv(p_single)
        df_rs = pd.read_csv(r_single)
        axes[0].plot(df_ps["steps"], df_ps["mean_step_reward"], "o--", color="#d62728", lw=1.8, markersize=4, label="Pure Per-Zone PPO (No Base PID, delta=1.0)")
        axes[0].plot(df_rs["steps"], df_rs["mean_step_reward"], "s-", color="#1f77b4", lw=2.0, markersize=4, label="Residual PPO v1 (Optuna PID + PPO, delta=0.2)")
        axes[0].set_title("(a) Giai đoạn 1: 16 Updates trên Fairbanks (building_train_1)")
        axes[0].set_xlabel("Số bước mô phỏng (Environment Steps)")
        axes[0].set_ylabel("Mean Step Reward (càng gần 0 càng tốt)")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc="lower right", fontsize=8.5)

    # Panel B: 32 updates đa tòa nhà (fairbanks_1 & phoenix_6)
    p_multi = OUT_DIR / "pure_ppo_v1_multi_training.csv"
    r_multi = OUT_DIR / "hoang_ppo_v1_multi_training.csv"
    if p_multi.is_file() and r_multi.is_file():
        df_pm = pd.read_csv(p_multi)
        df_rm = pd.read_csv(r_multi)
        axes[1].plot(df_pm["steps"], df_pm["mean_step_reward"], "o--", color="#d62728", lw=1.8, markersize=4, label="Pure Per-Zone PPO (Multi-Building)")
        axes[1].plot(df_rm["steps"], df_rm["mean_step_reward"], "s-", color="#2ca02c", lw=2.0, markersize=4, label="Residual PPO v1 (Multi-Building)")
        for boundary in (2048, 4096, 6144):
            axes[1].axvline(boundary, color="gray", linestyle=":", alpha=0.6)
        axes[1].set_title("(b) Huấn luyện Đa tòa nhà: Luân phiên Fairbanks ↔ Phoenix (32 Updates)")
        axes[1].set_xlabel("Số bước mô phỏng (Environment Steps)")
        axes[1].set_ylabel("Mean Step Reward")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Biểu đồ 1: So sánh Đường cong Huấn luyện giữa Pure Per-Zone PPO và Per-Zone Residual PPO", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(charts_dir / "fig1_learning_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- BIỂU ĐỒ 2: Nhiệt độ phòng bám dải tiện nghi [heating_sp, cooling_sp] trong 72 giờ (Ngày 2 - Ngày 4: Thứ Hai - Thứ Tư) ---
    # Vẽ cả kịch bản Lạnh (building_train_8/fairbanks_8 Unseen) và Nóng (building_train_8/phoenix_4 Unseen)
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.0), dpi=300, sharex=True)
    scenarios_fig2 = [
        ("building_train_8", "phoenix_4", "(a) Tòa Unseen Nóng khô: building_train_8 / phoenix_4 (30 zones) — Nhiệt độ TB & Phòng nóng nhất"),
        ("building_train_8", "fairbanks_8", "(b) Tòa Unseen Cực lạnh: building_train_8 / fairbanks_8 (30 zones) — Nhiệt độ TB & Phòng lạnh nhất"),
    ]
    # Lấy cửa sổ 72 giờ từ giờ 18 (Chủ nhật tối -> hết Thứ Tư, bước 216 đến 1080)
    s_start, s_end = 216, 1080
    for ax, (bld, w, title) in zip(axes, scenarios_fig2):
        ts_def = OUT_DIR / "timeseries" / f"ts_{bld}_{w}_default_pid.csv"
        ts_res = OUT_DIR / "timeseries" / f"ts_{bld}_{w}_{best_res_key}.csv"
        if not (ts_def.is_file() and ts_res.is_file()):
            continue
        d0 = pd.read_csv(ts_def).iloc[s_start:s_end]
        d1 = pd.read_csv(ts_res).iloc[s_start:s_end]
        hrs = d0["hours"].to_numpy()

        # Tô vùng giờ làm việc comfort_now == 1
        ax.fill_between(
            hrs, 12, 32, where=(d0["comfort_now"] > 0.5),
            color="#fff3cd", alpha=0.55, label="Giờ làm việc (comfort_mode_now = 1)"
        )
        ax.plot(hrs, d0["heating_sp_C"], "--", color="#ff7f0e", lw=1.3, label="Heating Setpoint (°C)")
        ax.plot(hrs, d0["cooling_sp_C"], "--", color="#17becf", lw=1.3, label="Cooling Setpoint (°C)")

        if "phoenix" in w:
            ax.plot(hrs, d0["max_zone_temp_C"], "-", color="#d62728", alpha=0.8, lw=1.5, label="Default PID (Phòng nóng nhất)")
            ax.plot(hrs, d1["max_zone_temp_C"], "-", color="#1f77b4", lw=1.8, label="Residual PPO v1 (Phòng nóng nhất)")
            ax.plot(hrs, d0["mean_zone_temp_C"], ":", color="#8c564b", lw=1.2, label="Default PID (TB 30 phòng)")
            ax.plot(hrs, d1["mean_zone_temp_C"], "-.", color="#2ca02c", lw=1.3, label="Residual PPO v1 (TB 30 phòng)")
            ax.set_ylim(15.5, 29.5)
        else:
            ax.plot(hrs, d0["min_zone_temp_C"], "-", color="#d62728", alpha=0.8, lw=1.5, label="Default PID (Phòng lạnh nhất)")
            ax.plot(hrs, d1["min_zone_temp_C"], "-", color="#1f77b4", lw=1.8, label="Residual PPO v1 (Phòng lạnh nhất)")
            ax.plot(hrs, d0["mean_zone_temp_C"], ":", color="#8c564b", lw=1.2, label="Default PID (TB 30 phòng)")
            ax.plot(hrs, d1["mean_zone_temp_C"], "-.", color="#2ca02c", lw=1.3, label="Residual PPO v1 (TB 30 phòng)")
            ax.set_ylim(14.5, 27.5)

        ax.set_title(title)
        ax.set_ylabel("Nhiệt độ (°C)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", ncol=3, fontsize=8)

    axes[-1].set_xlabel("Thời gian mô phỏng tính từ đầu Episode (Giờ — cửa sổ 72h qua 3 ngày làm việc đầu tuần)")
    fig.suptitle("Biểu đồ 2: Quỹ đạo Nhiệt độ Phòng bám Dải tiện nghi trên Tòa nhà Lạ (Unseen Validation)", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(charts_dir / "fig2_zone_temp_comfort.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- BIỂU ĐỒ 3: Tín hiệu van Damper & Reheat (Base PID vs Final Residual PPO + Delta) ---
    ts_res_phx = OUT_DIR / "timeseries" / f"ts_building_train_8_phoenix_4_{best_res_key}.csv"
    ts_res_fbk = OUT_DIR / "timeseries" / f"ts_building_train_1_fairbanks_1_{best_res_key}.csv"
    if ts_res_phx.is_file() and ts_res_fbk.is_file():
        fig, axes = plt.subplots(2, 1, figsize=(13, 7.6), dpi=300)

        # Panel A: Damper trên Phoenix Unseen (48h: bước 260 -> 836)
        dp = pd.read_csv(ts_res_phx).iloc[260:836]
        hp = dp["hours"].to_numpy()
        axes[0].fill_between(hp, 0, 105, where=(dp["comfort_soon"] > 0.5) & (dp["comfort_now"] < 0.5), color="#d4edda", alpha=0.8, label="Báo trước giờ làm việc (comfort_mode_soon = 1)")
        axes[0].fill_between(hp, 0, 105, where=(dp["comfort_now"] > 0.5), color="#fff3cd", alpha=0.45, label="Đang giờ làm việc (comfort_mode_now = 1)")
        axes[0].plot(hp, dp["base_damper_pct"], "--", color="#ff7f0e", lw=1.6, label="Lệnh Damper của PID nền (%)")
        axes[0].plot(hp, dp["final_damper_pct"], "-", color="#1f77b4", lw=1.9, label="Lệnh Damper sau cộng Residual PPO (%)")
        ax0_r = axes[0].twinx()
        ax0_r.plot(hp, dp["mean_residual_damper"] * 0.2, ":", color="#2ca02c", lw=1.3, label="Hiệu chỉnh dư delta_scale * delta_damper")
        ax0_r.set_ylabel("Độ lệch Residual [-0.2, +0.2]", color="#2ca02c")
        ax0_r.set_ylim(-0.25, 0.25)
        axes[0].set_ylim(0, 105)
        axes[0].set_title("(a) Điều tiết Van gió cấp VAV Damper trên Tòa Unseen Nóng (building_train_8/phoenix_4, 48h)")
        axes[0].set_ylabel("Độ mở Damper TB (%)")
        axes[0].grid(True, alpha=0.3)
        lines1, labels1 = axes[0].get_legend_handles_labels()
        lines2, labels2 = ax0_r.get_legend_handles_labels()
        axes[0].legend(lines1 + lines2, labels1 + labels2, loc="upper right", ncol=3, fontsize=8)

        # Panel B: Reheat Valve trên Fairbanks (48h: bước 260 -> 836)
        df_f = pd.read_csv(ts_res_fbk).iloc[260:836]
        hf = df_f["hours"].to_numpy()
        axes[1].fill_between(hf, 0, 105, where=(df_f["comfort_soon"] > 0.5) & (df_f["comfort_now"] < 0.5), color="#d4edda", alpha=0.8, label="Báo trước giờ làm việc (comfort_mode_soon = 1)")
        axes[1].fill_between(hf, 0, 105, where=(df_f["comfort_now"] > 0.5), color="#fff3cd", alpha=0.45, label="Đang giờ làm việc (comfort_mode_now = 1)")
        axes[1].plot(hf, df_f["base_reheat_pct"], "--", color="#d62728", lw=1.6, label="Lệnh Van Reheat của PID nền (%)")
        axes[1].plot(hf, df_f["final_reheat_pct"], "-", color="#9467bd", lw=1.9, label="Lệnh Van Reheat sau cộng Residual PPO (%)")
        ax1_r = axes[1].twinx()
        ax1_r.plot(hf, df_f["mean_residual_reheat"] * 0.2, ":", color="#2ca02c", lw=1.3, label="Hiệu chỉnh dư delta_scale * delta_reheat")
        ax1_r.set_ylabel("Độ lệch Residual [-0.2, +0.2]", color="#2ca02c")
        ax1_r.set_ylim(-0.25, 0.25)
        axes[1].set_ylim(0, 105)
        axes[1].set_title("(b) Điều tiết Van sưởi VAV Reheat trên Tòa Lạnh (building_train_1/fairbanks_1, 48h)")
        axes[1].set_xlabel("Thời gian mô phỏng (Giờ)")
        axes[1].set_ylabel("Độ mở Reheat TB (%)")
        axes[1].grid(True, alpha=0.3)
        lines1, labels1 = axes[1].get_legend_handles_labels()
        lines2, labels2 = ax1_r.get_legend_handles_labels()
        axes[1].legend(lines1 + lines2, labels1 + labels2, loc="upper right", ncol=3, fontsize=8)

        fig.suptitle("Biểu đồ 3: Hành vi Điều khiển Van VAV (PID Nền vs Hiệu chỉnh Dư Per-Zone Residual PPO)", fontweight="bold", y=1.01)
        fig.tight_layout()
        fig.savefig(charts_dir / "fig3_valve_commands_residual.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # --- BIỂU ĐỒ 4: So sánh hiệu năng Seen vs Unseen ở các vùng khí hậu ---
    target_scenarios = [
        ("building_train_1/fairbanks_1", "Seen\nFairbanks (39z)\n[Cực lạnh]"),
        ("building_train_2/phoenix_6", "Seen\nPhoenix (85z)\n[Nóng khô]"),
        ("building_train_8/fairbanks_8", "Unseen\nFairbanks (30z)\n[Cực lạnh]"),
        ("building_train_8/phoenix_4", "Unseen\nPhoenix (30z)\n[Nóng khô]"),
        ("building_train_7/denver_5", "Unseen\nDenver (36z)\n[Lạnh khô]"),
        ("building_train_7/atlanta_8", "Unseen\nAtlanta (36z)\n[Ôn hòa]"),
    ]
    models_to_plot = [
        ("default_pid", "Default PID (BTC)", "#7f7f7f"),
        ("optuna_pid", "Optuna-Tuned PID (Chiến)", "#ff7f0e"),
        ("pure_ppo_multi", "Pure PPO (Không PID nền)", "#d62728"),
        (best_res_key, "Residual PPO v1 (Nhóm)", "#1f77b4"),
    ]
    # Kiểm tra biểu đồ có biến thiên lớn của Pure PPO thì vẽ thêm inset/cap rõ ràng
    fig, ax = plt.subplots(figsize=(13, 5.5), dpi=300)
    x = np.arange(len(target_scenarios))
    width = 0.20

    max_pid_like = 0.0
    for idx_m, (m_key, m_label, color) in enumerate(models_to_plot):
        vals = []
        for scen_key, _ in target_scenarios:
            sub = df_res[(df_res["model"] == m_key) & (df_res["scenario"] == scen_key)]
            v = float(sub["leaderboard_score"].iloc[0]) if len(sub) > 0 else 0.0
            vals.append(v)
            if m_key != "pure_ppo_multi":
                max_pid_like = max(max_pid_like, v)
        bars = ax.bar(x + (idx_m - 1.5) * width, vals, width, label=m_label, color=color, edgecolor="black", linewidth=0.5)
        for bar, v in zip(bars, vals):
            y_pos = min(v, max_pid_like * 1.32) if max_pid_like > 0 else v
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos + 0.001,
                f"{v:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=45 if v > max_pid_like * 1.2 else 0,
            )

    if max_pid_like > 0:
        ax.set_ylim(0, max_pid_like * 1.48)
    ax.axvline(1.5, color="black", linestyle="--", lw=1.2, alpha=0.7)
    ax.text(0.5, ax.get_ylim()[1] * 0.93, "TẬP HUẤN LUYỆN (SEEN)", ha="center", fontweight="bold", color="#333333")
    ax.text(3.5, ax.get_ylim()[1] * 0.93, "TẬP KIỂM ĐỊNH ĐỘC LẬP (UNSEEN VALIDATION)", ha="center", fontweight="bold", color="#1f77b4")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in target_scenarios])
    ax.set_ylabel("Leaderboard Score = |Mean Step Reward| (Thấp hơn là Tốt hơn ↓)")
    ax.set_title("Biểu đồ 4: Đánh giá Tổng quát hóa (Generalization) từ Tòa nhà Đã học sang Tòa nhà Lạ Đa khí hậu", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(charts_dir / "fig4_generalization_seen_unseen.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"--> Đã xuất đủ 4 biểu đồ 300 DPI tại: {charts_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2016)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    optuna_file = OUT_DIR / "best_optuna_params.json"
    tuned_params = json.loads(optuna_file.read_text(encoding="utf-8"))["best_params"] if optuna_file.is_file() else {}

    models = [
        {
            "model_key": "default_pid",
            "tuned_params": {},
            "ckpt_path": None,
            "delta_scale": 0.2,
            "use_zero_base": False,
        },
        {
            "model_key": "optuna_pid",
            "tuned_params": tuned_params,
            "ckpt_path": None,
            "delta_scale": 0.2,
            "use_zero_base": False,
        },
        {
            "model_key": "pure_ppo_multi",
            "tuned_params": {},
            "ckpt_path": str(OUT_DIR / "pure_ppo_v1_multi.pt"),
            "delta_scale": 1.0,
            "use_zero_base": True,
        },
        {
            "model_key": "residual_ppo_v1_single",
            "tuned_params": tuned_params,
            "ckpt_path": str(OUT_DIR / "residual_ppo_v1.pt"),
            "delta_scale": 0.2,
            "use_zero_base": False,
        },
        {
            "model_key": "residual_ppo_v1_multi",
            "tuned_params": tuned_params,
            "ckpt_path": str(OUT_DIR / "residual_ppo_best.pt"),
            "delta_scale": 0.2,
            "use_zero_base": False,
        },
    ]

    all_scenarios = [
        *((b, w, "Seen (Train)") for b, w in TRAIN_SCENARIOS),
        *((b, w, "Unseen (Val)") for b, w in VAL_SCENARIOS),
    ]
    ts_targets = {
        ("building_train_1", "fairbanks_1"),
        ("building_train_8", "phoenix_4"),
        ("building_train_8", "fairbanks_8"),
    }

    tasks = []
    for m in models:
        if m["ckpt_path"] and not Path(m["ckpt_path"]).is_file():
            print(f"[Cảnh báo] Bỏ qua {m['model_key']} vì chưa có file {m['ckpt_path']}")
            continue
        for bld, w, split in all_scenarios:
            tasks.append({
                **m,
                "building": bld,
                "weather": w,
                "split": split,
                "max_steps": args.steps,
                "seed": 42,
                "save_timeseries": (bld, w) in ts_targets,
            })

    print(f"=== [CHÂU v1] Chấm điểm độc lập {len(tasks)} lượt (models x scenarios) với {args.workers} workers ===", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_eval_worker, t) for t in tasks]
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            print(
                f"  [{res['split']}] {res['model']:<22} | {res['scenario']:<28} | "
                f"Rew={res['total_reward']:>9.3f} | LB={res['leaderboard_score']:.5f} | "
                f"Energy=${res['energy_cost_usd']:>7.1f} | Viol={res['temp_violation_pct']:>5.2f}% ({res['seconds']:.1f}s)",
                flush=True,
            )

    results.sort(key=lambda r: (r["split"], r["scenario"], r["model"]))
    (OUT_DIR / "chau_validation_summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    df_res = pd.DataFrame(results)
    df_res.to_csv(OUT_DIR / "chau_validation_summary.csv", index=False)

    # Chọn mô hình Residual có điểm trung bình Unseen Validation tốt nhất (LB thấp nhất)
    val_df = df_res[df_res["split"] == "Unseen (Val)"]
    res_candidates = [k for k in ("residual_ppo_v1_single", "residual_ppo_v1_multi") if k in val_df["model"].values]
    best_res_key = "residual_ppo_v1_multi"
    if res_candidates:
        best_res_key = min(
            res_candidates,
            key=lambda k: float(val_df[val_df["model"] == k]["leaderboard_score"].mean()),
        )
    print(f"\n--> Mô hình Residual PPO đạt điểm Validation Unseen tốt nhất: {best_res_key}", flush=True)

    generate_plots(df_res, best_res_key)


if __name__ == "__main__":
    main()
