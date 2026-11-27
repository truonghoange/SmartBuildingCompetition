"""Nhiệm vụ v1 của Chiến (Thành viên A - CPU):
1. Đo đường cơ sở Default PIDWaterResetPolicy trên 2 khí hậu đối lập (fairbanks_1 & phoenix_6, 2016 bước).
2. Tối ưu 5 hằng số vật lý của PIDWaterResetPolicy bằng Optuna (30 trials, TPESampler seed=42) -> xuất best_optuna_params.json.
3. Chạy đối chứng Ablation Pure Per-Zone PPO (không dùng PID nền, delta_scale=1.0) cho cả 16 updates (Single) và 32 updates (Multi).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import optuna
import torch
import torch.nn as nn

from cam_nang_v1.core import (
    OUT_DIR,
    TRAIN_SCENARIOS,
    PerZoneActorCritic,
    ResidualEnv,
    ZeroBaseController,
    make_tuned_pid_factory,
    scenario_context,
)


def _eval_single_scenario(task: tuple[str, str, dict[str, float], int, int]) -> tuple[str, float, float]:
    """Chạy 1 kịch bản PIDWaterResetPolicy trả về (key, total_reward, elapsed_s)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    bld, weather, params, max_steps, seed = task
    t0 = perf_counter()
    with scenario_context(bld, weather) as (env, meta):
        factory = make_tuned_pid_factory(params)
        policy = factory(meta, env.action_spec())
        obs, _ = env.reset(seed=seed)
        if hasattr(policy, "reset"):
            policy.reset()
        ep_rew = 0.0
        for _ in range(max_steps):
            obs, r, term, trunc, _ = env.step(policy.get_action(obs))
            ep_rew += float(r)
            if term or trunc:
                break
    return f"{bld}/{weather}", ep_rew, round(perf_counter() - t0, 2)


def run_optuna_tuning(n_trials: int = 30, max_steps: int = 2016, batch_trials: int = 5, workers: int = 10):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t_start = perf_counter()

    print(f"=== [CHIẾN v1 - BƯỚC 1] Đo Default PIDWaterResetPolicy ({max_steps} bước/kịch bản) ===", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        default_tasks = [(bld, w, {}, max_steps, 42) for bld, w in TRAIN_SCENARIOS]
        default_results = list(pool.map(_eval_single_scenario, default_tasks))

    per_scenario_default = {k: rew for k, rew, _ in default_results}
    default_score = float(np.mean([rew for _, rew, _ in default_results]))
    default_lb_score = float(np.mean([abs(rew) / max_steps for _, rew, _ in default_results]))
    for k, rew, sec in default_results:
        print(f"  Default {k}: total_reward={rew:.4f} | lb_score={abs(rew)/max_steps:.6f} ({sec:.1f}s)", flush=True)
    print(f"--> Điểm PIDWaterResetPolicy mặc định (mean total_reward): {default_score:.4f} (LB={default_lb_score:.6f})", flush=True)

    print(f"\n=== [CHIẾN v1 - BƯỚC 2] Chạy Optuna {n_trials} trials (batch={batch_trials}, workers={workers}) ===", flush=True)
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    trials_log = []
    best_per_scenario = dict(per_scenario_default)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for start in range(0, n_trials, batch_trials):
            cur_batch = min(batch_trials, n_trials - start)
            asked_trials = []
            eval_tasks = []
            for _ in range(cur_batch):
                trial = study.ask()
                params = {
                    "REHEAT_FULL_K": trial.suggest_float("REHEAT_FULL_K", 0.5, 5.0),
                    "RESET_DEADBAND_K": trial.suggest_float("RESET_DEADBAND_K", 0.1, 2.0),
                    "RESET_FULL_K": trial.suggest_float("RESET_FULL_K", 1.0, 6.0),
                    "RESET_INTEGRAL_GAIN": trial.suggest_float("RESET_INTEGRAL_GAIN", 0.0, 0.2),
                    "RESET_INTEGRAL_DECAY": trial.suggest_float("RESET_INTEGRAL_DECAY", 0.85, 0.999),
                }
                asked_trials.append((trial, params))
                for bld, w in TRAIN_SCENARIOS:
                    eval_tasks.append((bld, w, params, max_steps, 42))

            batch_outputs = list(pool.map(_eval_single_scenario, eval_tasks))
            n_scen = len(TRAIN_SCENARIOS)
            for i, (trial, params) in enumerate(asked_trials):
                scen_outs = batch_outputs[i * n_scen : (i + 1) * n_scen]
                scen_map = {k: rew for k, rew, _ in scen_outs}
                mean_rew = float(np.mean([rew for _, rew, _ in scen_outs]))
                lb_score = float(np.mean([abs(rew) / max_steps for _, rew, _ in scen_outs]))
                study.tell(trial, mean_rew)
                trials_log.append({
                    "trial": trial.number,
                    "mean_total_reward": mean_rew,
                    "leaderboard_score": lb_score,
                    **{f"rew_{k.replace('/', '_')}": v for k, v in scen_map.items()},
                    **params,
                })
                if mean_rew >= study.best_value:
                    best_per_scenario = scen_map
                print(
                    f"  Trial {trial.number:02d}/{n_trials - 1:02d} | mean_reward={mean_rew:.4f} "
                    f"(LB={lb_score:.6f}) | best_so_far={study.best_value:.4f}",
                    flush=True,
                )

            # Lưu tạm sau mỗi batch theo chuẩn Code 3 Cẩm nang
            use_best = study.best_value > default_score
            chosen_params = study.best_params if use_best else {
                "REHEAT_FULL_K": 2.0,
                "RESET_DEADBAND_K": 0.25,
                "RESET_FULL_K": 4.0,
                "RESET_INTEGRAL_GAIN": 0.0,
                "RESET_INTEGRAL_DECAY": 0.99,
            }
            chosen_score = max(study.best_value, default_score)
            out_payload = {
                "default_score": default_score,
                "best_score": chosen_score,
                "raw_optuna_best_score": study.best_value,
                "best_params": chosen_params,
                "raw_optuna_best_params": study.best_params,
                "default_leaderboard_score": default_lb_score,
                "best_leaderboard_score": abs(chosen_score) / max_steps,
                "per_scenario_default": per_scenario_default,
                "per_scenario_best": best_per_scenario if use_best else per_scenario_default,
                "max_steps": max_steps,
                "n_trials_completed": len(trials_log),
                "elapsed_seconds": round(perf_counter() - t_start, 2),
            }
            (OUT_DIR / "best_optuna_params.json").write_text(
                json.dumps(out_payload, indent=2), encoding="utf-8"
            )

    # Xuất CSV lịch sử 30 trials
    if trials_log:
        with (OUT_DIR / "chien_optuna_trials.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(trials_log[0].keys()))
            writer.writeheader()
            writer.writerows(trials_log)

    print(f"\n[HOÀN TẤT OPTUNA] Đã xuất {OUT_DIR / 'best_optuna_params.json'}")
    print(f"  Default Score : {default_score:.4f} (LB={default_lb_score:.6f})")
    print(f"  Best Score    : {out_payload['best_score']:.4f} (LB={out_payload['best_leaderboard_score']:.6f})")
    print(f"  Best Params   : {json.dumps(out_payload['best_params'])}", flush=True)


def _train_pure_ppo_run(
    run_name: str,
    scenarios: list[tuple[str, str]],
    total_updates: int,
    updates_per_chunk: int,
    rollout_steps: int = 256,
    seed: int = 42,
):
    """Huấn luyện Pure Per-Zone PPO (không PID nền, delta_scale=1.0) theo Mục 3.1B Cẩm nang."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    device = torch.device("cpu")
    # Không khởi tạo sát 0 vì không có PID nền dẫn đường (học từ con số 0)
    agent = PerZoneActorCritic(obs_dim=14, act_dim=2, hidden_dim=64, near_zero_init=False).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=3e-4, eps=1e-5)
    gamma, gae_lambda = 0.99, 0.95

    csv_path = OUT_DIR / f"{run_name}_training.csv"
    ckpt_path = OUT_DIR / f"{run_name}.pt"
    t_run = perf_counter()

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["update", "scenario", "steps", "mean_step_reward", "mean_ppo_loss", "seconds"])

        for start_u in range(0, total_updates, updates_per_chunk):
            bld, weather = scenarios[(start_u // updates_per_chunk) % len(scenarios)]
            scen_key = f"{bld}/{weather}"
            end_u = min(start_u + updates_per_chunk, total_updates)
            with scenario_context(bld, weather) as (raw_env, meta):
                env = ResidualEnv(raw_env, meta, controller_factory=ZeroBaseController, delta_scale=1.0)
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
                        f"mean_step_reward={mean_r:.5f} | loss={mean_l:.4f} | {dt:.1f}s",
                        flush=True,
                    )

    torch.save(
        {
            "state_dict": agent.state_dict(),
            "mode": "pure_per_zone_ppo",
            "delta_scale": 1.0,
            "total_updates": total_updates,
            "rollout_steps": rollout_steps,
            "scenarios": [f"{b}/{w}" for b, w in scenarios],
            "elapsed_seconds": round(perf_counter() - t_run, 2),
        },
        ckpt_path,
    )
    print(f"--> Đã lưu checkpoint Pure PPO: {ckpt_path} ({perf_counter() - t_run:.1f}s)\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--steps", type=int, default=2016)
    parser.add_argument("--batch-trials", type=int, default=5)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--skip-optuna", action="store_true")
    parser.add_argument("--skip-pure", action="store_true")
    args = parser.parse_args()

    if not args.skip_optuna:
        run_optuna_tuning(
            n_trials=args.trials,
            max_steps=args.steps,
            batch_trials=args.batch_trials,
            workers=args.workers,
        )

    if not args.skip_pure:
        print("=== [CHIẾN v1 - BƯỚC 3] Huấn luyện đối chứng Pure Per-Zone PPO (delta_scale=1.0) ===", flush=True)
        # Bản 16 updates trên fairbanks_1 để vẽ đường cong học đối sánh 1-1 với Code 2 của Hoàng
        _train_pure_ppo_run(
            run_name="pure_ppo_v1_single",
            scenarios=[("building_train_1", "fairbanks_1")],
            total_updates=16,
            updates_per_chunk=16,
        )
        # Bản 32 updates đa tòa nhà (fairbanks_1 + phoenix_6) đối sánh 1-1 với bản Multi của Hoàng
        _train_pure_ppo_run(
            run_name="pure_ppo_v1_multi",
            scenarios=list(TRAIN_SCENARIOS),
            total_updates=32,
            updates_per_chunk=8,
        )


if __name__ == "__main__":
    main()
