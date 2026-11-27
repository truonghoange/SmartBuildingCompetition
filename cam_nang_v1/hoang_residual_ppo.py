"""Nhiệm vụ v1 của Hoàng (Nhóm trưởng):
1. Tích hợp best_optuna_params.json của Chiến làm tầng điều khiển nền PIDWaterResetPolicy.
2. Huấn luyện Per-Zone Residual PPO (delta_scale=0.2, khởi tạo sát 0 gain=0.01):
   - Bản v1 Single (Code 2 Mục 4.2): 16 updates (4,096 bước) trên building_train_1/fairbanks_1 -> residual_ppo_v1.pt.
   - Bản v1 Multi (Mục 3.2 Bước 2): 32 updates (8,192 bước) luân phiên trên 2 tòa Lạnh/Nóng (fairbanks_1 & phoenix_6) -> residual_ppo_best.pt.
3. Đóng gói Notebook nộp bài offline Hoang_Submission_v1.ipynb và kiểm thử suy luận.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import nbformat
import numpy as np
import torch
import torch.nn as nn

from cam_nang_v1.core import (
    OUT_DIR,
    ROOT,
    STARTER_KIT,
    TRAIN_SCENARIOS,
    PerZoneActorCritic,
    ResidualEnv,
    make_tuned_pid_factory,
    scenario_context,
)


def train_residual_ppo(
    run_name: str,
    ckpt_filename: str,
    scenarios: list[tuple[str, str]],
    tuned_params: dict[str, float],
    total_updates: int,
    updates_per_chunk: int,
    delta_scale: float = 0.2,
    rollout_steps: int = 256,
    seed: int = 42,
):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctrl_factory = make_tuned_pid_factory(tuned_params)
    agent = PerZoneActorCritic(obs_dim=14, act_dim=2, hidden_dim=64, near_zero_init=True).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=3e-4, eps=1e-5)
    gamma, gae_lambda = 0.99, 0.95

    csv_path = OUT_DIR / f"{run_name}_training.csv"
    ckpt_path = OUT_DIR / ckpt_filename
    t_run = perf_counter()

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["update", "scenario", "steps", "mean_step_reward", "mean_ppo_loss", "seconds"])

        for start_u in range(0, total_updates, updates_per_chunk):
            bld, weather = scenarios[(start_u // updates_per_chunk) % len(scenarios)]
            scen_key = f"{bld}/{weather}"
            end_u = min(start_u + updates_per_chunk, total_updates)
            with scenario_context(bld, weather) as (raw_env, meta):
                env = ResidualEnv(raw_env, meta, controller_factory=ctrl_factory, delta_scale=delta_scale)
                obs_np, _ = env.reset(seed=seed + start_u)
                obs = torch.tensor(obs_np, dtype=torch.float32, device=device)

                for update in range(start_u + 1, end_u + 1):
                    t0 = perf_counter()
                    b_obs, b_act, b_logp, b_rew, b_done, b_val = [], [], [], [], [], []
                    for _ in range(rollout_steps):
                        with torch.no_grad():
                            act, logp, _, val = agent.get_action_and_value(obs)
                        act_clipped = np.clip(act.cpu().numpy(), -1.0, 1.0)
                        next_obs_np, r, term, trunc, _ = env.step(act_clipped)
                        done = term or trunc
                        b_obs.append(obs)
                        b_act.append(act)
                        b_logp.append(logp)
                        b_rew.append(float(r))
                        b_done.append(float(done))
                        b_val.append(val.item())
                        if done:
                            next_obs_np, _ = env.reset()
                        obs = torch.tensor(next_obs_np, dtype=torch.float32, device=device)

                    with torch.no_grad():
                        next_val = agent.get_value(obs).item()
                    adv = np.zeros(rollout_steps, dtype=np.float32)
                    lastgaelam = 0.0
                    for t in reversed(range(rollout_steps)):
                        mask = 1.0 - b_done[t]
                        next_v = next_val if t == rollout_steps - 1 else b_val[t + 1]
                        delta = b_rew[t] + gamma * next_v * mask - b_val[t]
                        adv[t] = lastgaelam = delta + gamma * gae_lambda * mask * lastgaelam
                    ret = adv + np.array(b_val, dtype=np.float32)

                    t_obs = torch.stack(b_obs)
                    t_act = torch.stack(b_act)
                    t_logp = torch.stack(b_logp)
                    t_adv = torch.tensor(adv, device=device)
                    t_adv = (t_adv - t_adv.mean()) / (t_adv.std() + 1e-8)
                    t_ret = torch.tensor(ret, device=device)

                    losses = []
                    for _ in range(4):
                        idx = torch.randperm(rollout_steps, device=device)
                        for s in range(0, rollout_steps, 64):
                            mb = idx[s : s + 64]
                            _, new_logp, ent, new_val = agent.get_action_and_value(t_obs[mb], t_act[mb])
                            ratio = (new_logp - t_logp[mb]).exp()
                            pg_loss = torch.max(
                                -t_adv[mb] * ratio,
                                -t_adv[mb] * torch.clamp(ratio, 0.8, 1.2),
                            ).mean()
                            v_loss = 0.5 * ((new_val - t_ret[mb]) ** 2).mean()
                            loss = pg_loss + 0.5 * v_loss - 0.01 * ent.mean()
                            optimizer.zero_grad()
                            loss.backward()
                            nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                            optimizer.step()
                            losses.append(loss.item())

                    dt = perf_counter() - t0
                    mean_r = float(np.mean(b_rew))
                    mean_l = float(np.mean(losses))
                    writer.writerow([update, scen_key, update * rollout_steps, mean_r, mean_l, round(dt, 2)])
                    f.flush()
                    print(
                        f"  [{run_name}] Update {update:02d}/{total_updates} ({scen_key}) | "
                        f"Mean step reward: {mean_r:.5f} | Time: {dt:.1f}s",
                        flush=True,
                    )

    layers = [
        [layer.weight.detach().cpu().tolist(), layer.bias.detach().cpu().tolist()]
        for layer in agent.actor_net
        if isinstance(layer, nn.Linear)
    ]
    payload = {
        "state_dict": agent.state_dict(),
        "layers": layers,
        "tuned_params": tuned_params,
        "delta_scale": delta_scale,
        "total_updates": total_updates,
        "rollout_steps": rollout_steps,
        "scenarios": [f"{b}/{w}" for b, w in scenarios],
        "elapsed_seconds": round(perf_counter() - t_run, 2),
    }
    torch.save(payload, ckpt_path)
    # Lưu thêm bản state_dict thuần tương thích dòng torch.save(agent.state_dict(), ...) trong Code 2
    torch.save(agent.state_dict(), ckpt_path.with_name(ckpt_path.stem + "_state_dict.pt"))
    print(f"--> Đã xuất checkpoint Residual PPO: {ckpt_path} ({perf_counter() - t_run:.1f}s)\n", flush=True)
    return payload


def build_offline_submission_notebook(payload: dict, output_ipynb: Path):
    """Đóng gói Notebook nộp bài Kaggle chạy 100% offline theo kiến trúc Cẩm nang."""
    baselines = STARTER_KIT / "smart_buildings" / "baselines"
    pid_src = (baselines / "pid.py").read_text(encoding="utf-8")
    pid_plus_src = (baselines / "pid_plus.py").read_text(encoding="utf-8").replace(
        "from smart_buildings.baselines.pid import PIDPolicy\n", ""
    )

    wrapper_cell = '''ZONE_ACTION_FIELDS = (
    "supply_air_damper_percentage_command",
    "reheat_valve_percentage_command",
)


class ZoneFeatures:
    TEMPERATURE = "zone_air_temperature_sensor"
    HEATING = "zone_air_heating_temperature_setpoint_sensor"
    COOLING = "zone_air_cooling_temperature_setpoint_sensor"
    GLOBAL_FIELDS = (
        "comfort_mode_now", "comfort_mode_soon",
        "hod_sin_000", "hod_cos_000", "dow_sin_000", "dow_cos_000",
    )

    def __init__(self, metadata):
        fields = {name: i for i, name in enumerate(metadata["observation_field_names"])}
        zone_actions = metadata["zone_action_indices"]
        self.zone_ids = tuple(sorted(zone_actions))
        self.action_indices = np.array([
            [zone_actions[zone][field] for field in ZONE_ACTION_FIELDS]
            for zone in self.zone_ids
        ])
        self.temperature_indices = np.array([
            [fields[f"{zone}_{field}"] for field in (self.TEMPERATURE, self.HEATING, self.COOLING)]
            for zone in self.zone_ids
        ])
        normalizers = metadata["observation_normalization_metadata"]
        temp_stats = [
            normalizers.get(field, {"sample_mean": 0.0, "sample_std": 1.0})
            for field in (self.TEMPERATURE, self.HEATING, self.COOLING)
        ]
        self.temperature_means = np.array([s["sample_mean"] for s in temp_stats], dtype=np.float32)
        self.temperature_stds = np.array([s["sample_std"] for s in temp_stats], dtype=np.float32)
        self.position_indices = np.array([
            [fields[f"{zone}_{field}"] for field in ZONE_ACTION_FIELDS]
            for zone in self.zone_ids
        ])
        zone_to_ahu = {
            room.replace("room_", "VAV_", 1): ahu
            for ahu, rooms in metadata["ahu_zone_assignments"].items()
            for room in rooms
        }
        self.ahu_indices = np.array([
            [
                fields[f"ahs_{zone_to_ahu[zone]}_outside_air_temperature_sensor"],
                fields[f"ahs_{zone_to_ahu[zone]}_supervisor_run_command"],
            ]
            for zone in self.zone_ids
        ])
        self.global_indices = np.array([fields[field] for field in self.GLOBAL_FIELDS])

    def encode(self, obs, base_action):
        temperatures = obs[self.temperature_indices] * self.temperature_stds + self.temperature_means
        zone, heating, cooling = temperatures.T
        gaps = np.column_stack(((heating - zone) / 5.0, (zone - cooling) / 5.0))
        schedule = np.broadcast_to(
            obs[self.global_indices], (len(self.zone_ids), len(self.GLOBAL_FIELDS))
        )
        return np.concatenate((
            gaps,
            obs[self.position_indices],
            obs[self.ahu_indices],
            base_action["continuous_action"][self.action_indices],
            schedule,
        ), axis=1).astype(np.float32, copy=False)


class NumpyPerZoneActor:
    def __init__(self, layers):
        self.layers = [
            (np.asarray(w, dtype=np.float32), np.asarray(b, dtype=np.float32))
            for w, b in layers
        ]

    def __call__(self, feats):
        x = feats
        for w, b in self.layers[:-1]:
            x = np.tanh(x @ w.T + b)
        w, b = self.layers[-1]
        return np.clip(x @ w.T + b, -1.0, 1.0)


class CamNangResidualController:
    def __init__(self, building_meta_data, action_spec, tuned_params, delta_scale, layers):
        self.base_policy = PIDWaterResetPolicy(building_meta_data=building_meta_data, action_spec=action_spec)
        for k, v in (tuned_params or {}).items():
            if hasattr(self.base_policy, k):
                setattr(self.base_policy, k, float(v))
        self.features = ZoneFeatures(building_meta_data)
        self.delta_scale = float(delta_scale)
        self.actor = NumpyPerZoneActor(layers)

    def get_action(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        base_action = self.base_policy.get_action(obs)
        feats = self.features.encode(obs, base_action)
        residual = self.actor(feats)
        continuous = base_action["continuous_action"].copy()
        idx = self.features.action_indices
        continuous[idx] = np.clip(continuous[idx] + self.delta_scale * residual, -1.0, 1.0)
        return {
            "continuous_action": continuous,
            "discrete_action": base_action["discrete_action"].copy(),
        }
'''

    model_dict = {
        "tuned_params": payload["tuned_params"],
        "delta_scale": payload["delta_scale"],
        "layers": payload["layers"],
    }

    gateway_cell = '''from pathlib import Path
import sys

input_dir = Path("/kaggle/input")
slug = "neurips-2026-smart-buildings"
data_root = None
for root in (input_dir / "competitions" / slug, input_dir / slug):
    if (root / "kaggle_evaluation" / "smart_buildings_inference_server.py").is_file():
        sys.path.insert(0, str(root))
        data_root = root
        break

from kaggle_evaluation import smart_buildings_inference_server


class Policy(smart_buildings_inference_server.Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.controller = CamNangResidualController(
            building_meta_data,
            action_spec,
            MODEL["tuned_params"],
            MODEL["delta_scale"],
            MODEL["layers"],
        )

    def get_action(self, obs):
        return self.controller.get_action(obs)


server = smart_buildings_inference_server.SmartBuildingsInferenceServer(Policy)
server.run(competition_data_folder=data_root)
'''

    nb = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_markdown_cell(
                "# Hoàng · Chiến · Châu — Per-Zone Residual PPO Submission (v1)\n\n"
                "Notebook nộp bài offline 100% theo kiến trúc Cẩm nang BTL: "
                "`Optuna-Tuned PIDWaterResetPolicy` + `PerZoneActorCritic` (`delta_scale = 0.2`)."
            ),
            nbformat.v4.new_code_cell(pid_src),
            nbformat.v4.new_code_cell(pid_plus_src),
            nbformat.v4.new_code_cell(wrapper_cell),
            nbformat.v4.new_code_cell("MODEL = " + repr(model_dict)),
            nbformat.v4.new_code_cell(gateway_cell),
        ],
        metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    )
    nbformat.validate(nb)
    output_ipynb.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, output_ipynb)
    print(f"--> Đã đóng gói Notebook Submit offline: {output_ipynb}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optuna-json", type=Path, default=OUT_DIR / "best_optuna_params.json")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.optuna_json.is_file():
        tuned_params = json.loads(args.optuna_json.read_text(encoding="utf-8"))["best_params"]
        print(f"=== [HOÀNG v1] Đã nạp tham số Optuna từ Chiến: {tuned_params} ===", flush=True)
    else:
        tuned_params = {}
        print("=== [HOÀNG v1] Chưa có file Optuna JSON, dùng PIDWaterResetPolicy mặc định ===", flush=True)

    print("\n=== [HOÀNG v1 - GIAI ĐOẠN 1 (Code 2)] Train 16 updates trên building_train_1/fairbanks_1 ===", flush=True)
    single_payload = train_residual_ppo(
        run_name="hoang_ppo_v1_single",
        ckpt_filename="residual_ppo_v1.pt",
        scenarios=[("building_train_1", "fairbanks_1")],
        tuned_params=tuned_params,
        total_updates=16,
        updates_per_chunk=16,
        delta_scale=0.2,
    )

    print("=== [HOÀNG v1 - PIPELINE BƯỚC 2] Train 32 updates đa tòa nhà (fairbanks_1 & phoenix_6) ===", flush=True)
    multi_payload = train_residual_ppo(
        run_name="hoang_ppo_v1_multi",
        ckpt_filename="residual_ppo_best.pt",
        scenarios=list(TRAIN_SCENARIOS),
        tuned_params=tuned_params,
        total_updates=32,
        updates_per_chunk=8,
        delta_scale=0.2,
    )

    build_offline_submission_notebook(multi_payload, OUT_DIR / "Hoang_Submission_v1.ipynb")


if __name__ == "__main__":
    main()
