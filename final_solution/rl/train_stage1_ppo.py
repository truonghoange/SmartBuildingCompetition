"""Giai đoạn 1: Huấn luyện Multi-Building PPO trên Kaggle Cloud (`ppo18 = 0.00918`) (PHẦN 2 — HOÀNG).

LƯU Ý: Chỉ dùng để chạy trên Kaggle CPU Cloud (không chạy train nặng trên máy cá nhân).
Persistent multi-worker PPO trainer for Physics v10 + Context-Aware AHU-PPO.

Uses pure-NumPy policy/value rollouts inside persistent worker processes (zero
PyTorch RAM overhead per worker) and PyTorch Adam/PPO updates in the main
process. Trains strictly on DEV-10 (building_train_1 & building_train_2 across
all 5 climates), supporting both residual modes:
  - mode="hierarchical" (Variant A): zone margins + AHU MPC wait / precond lead / hyst
  - mode="actuator"     (Variant B): VAV damper/reheat + AHU SAT/pressure with 3-node sync
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SK = ROOT / "starter-kit"
TEMP = ROOT / "temp"
for _p in (str(TEMP), str(SK)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

FEATURE_DIM = 12
HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
LOG_2 = math.log(2.0)

DEV10_SCENARIOS = (
    "building_train_1/fairbanks_1",
    "building_train_1/phoenix_5",
    "building_train_1/singapore_8",
    "building_train_1/denver_7",
    "building_train_1/atlanta_2",
    "building_train_2/fairbanks_2",
    "building_train_2/phoenix_6",
    "building_train_2/singapore_1",
    "building_train_2/denver_8",
    "building_train_2/atlanta_3",
)


@dataclass(frozen=True)
class TrainConfig:
    mode: str = "hierarchical"
    updates: int = 50
    rollout_steps: int = 144
    checkpoint_every: int = 10
    seed: int = 42
    hidden_size: int = 64
    zone_init_log_std: float = -1.8
    ahu_init_log_std: float = -1.2
    learning_rate: float = 3e-4
    min_learning_rate: float = 5e-5
    critic_learning_rate: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    target_kl: float = 0.025
    value_coef: float = 0.5
    entropy_coef: float = 0.002
    max_grad_norm: float = 0.5
    epochs: int = 4
    minibatch_size: int = 128
    log_ratio_reduction: str = "balanced"
    per_scenario_adv_norm: bool = False
    weight_decay: float = 0.0
    reward_scale: float = 10.0
    stagger_warmup: bool = True
    zone_margin_scale_k: float = 0.22
    ahu_wait_bias_scale: float = 0.16
    ahu_wait_dev_scale_k: float = 0.12
    ahu_lead_scale_hr: float = 0.60
    ahu_hyst_log_scale: float = 0.35
    ahu_eod_bias_scale: float = 0.08
    actuator_vav_scale: float = 0.12
    actuator_ahu_scale: float = 0.08
    workers: int = 5
    phase_weights: dict[str, float] | None = None


def decision_phase(controller) -> str:
    """Identify windows using only information already available to the policy."""
    state = controller._pending["st"]
    hour = state["hour_next"]
    if state["in_precond_window"] and 0 < state["hrs_to_open"] <= 1.5:
        return "preopening"
    if state["in_occupied_window"]:
        if hour < controller.morning_start_hour + 1.5:
            return "opening"
        if hour >= state["depart_start_hr"]:
            return "afternoon"
        return "daytime"
    return "other"


def _controller_kwargs_from_cfg(cfg: TrainConfig) -> dict[str, Any]:
    return {
        "mode": cfg.mode,
        "zone_margin_scale_k": cfg.zone_margin_scale_k,
        "ahu_wait_bias_scale": cfg.ahu_wait_bias_scale,
        "ahu_wait_dev_scale_k": cfg.ahu_wait_dev_scale_k,
        "ahu_lead_scale_hr": cfg.ahu_lead_scale_hr,
        "ahu_hyst_log_scale": cfg.ahu_hyst_log_scale,
        "ahu_eod_bias_scale": cfg.ahu_eod_bias_scale,
        "actuator_vav_scale": cfg.actuator_vav_scale,
        "actuator_ahu_scale": cfg.actuator_ahu_scale,
    }


def _np_forward_ac(feats: np.ndarray, weights: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
    """Pure-NumPy forward matching ContextAHUActorCritic to < 1e-6."""
    is_ahu = feats[:, FEATURE_DIM + 1] > 0.5
    zones = ~is_ahu
    groups = feats[:, FEATURE_DIM].astype(np.intp)

    x_in = feats[zones, :FEATURE_DIM]
    x = np.tanh(x_in @ weights["e0_w"].T + weights["e0_b"])
    x = np.tanh(x @ weights["e1_w"].T + weights["e1_b"])

    means = np.zeros((len(feats), 2), dtype=np.float32)
    means[zones] = x @ weights["za_w"].T + weights["za_b"]

    z_groups = groups[zones]
    for row in np.flatnonzero(is_ahu):
        g = groups[row]
        rooms = x[z_groups == g]
        if rooms.size:
            pooled = np.concatenate((rooms.mean(axis=0), rooms.max(axis=0)))
            means[row] = weights["aa_w"] @ pooled + weights["aa_b"]

    z_std = np.exp(np.clip(weights["z_ls"], -5.0, 0.5)).astype(np.float32)
    a_std = np.exp(np.clip(weights["a_ls"], -5.0, 0.5)).astype(np.float32)
    stds = np.where(is_ahu[:, None], a_std[None, :], z_std[None, :]).astype(np.float32)

    cx = np.tanh(x_in @ weights["ce0_w"].T + weights["ce0_b"])
    cx = np.tanh(cx @ weights["ce1_w"].T + weights["ce1_b"])
    g_pooled = np.concatenate((cx.mean(axis=0), cx.max(axis=0)))
    h_c = np.tanh(g_pooled @ weights["c0_w"].T + weights["c0_b"])
    val = float((h_c @ weights["c1_w"].T + weights["c1_b"])[0])
    return means, stds, val


def _np_squashed_lp(raw: np.ndarray, mean: np.ndarray, std: np.ndarray, mask: np.ndarray) -> np.ndarray:
    z = (raw - mean) / std
    lp = -0.5 * (z * z) - np.log(std) - HALF_LOG_2PI
    # Numerically stable softplus(-2 * raw)
    neg2 = -2.0 * raw
    sp = np.where(neg2 > 20.0, neg2, np.log1p(np.exp(np.clip(neg2, -40.0, 20.0))))
    log_jac = 2.0 * (LOG_2 - raw - sp)
    return np.where(mask, (lp - log_jac), 0.0).astype(np.float32)


def _np_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    next_values: np.ndarray,
    terminated: np.ndarray,
    truncated: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    nv = np.where(terminated, 0.0, next_values)
    deltas = rewards + gamma * nv - values
    cont = (~(terminated | truncated)).astype(np.float32)
    adv = np.empty_like(rewards, dtype=np.float32)
    trace = 0.0
    for step in range(len(rewards) - 1, -1, -1):
        trace = float(deltas[step]) + gamma * gae_lambda * float(cont[step]) * trace
        adv[step] = trace
    return adv, adv + values


def _worker_main(conn: Any, scenarios: list[str], cfg_dict: dict[str, Any], worker_id: int) -> None:
    """Persistent zero-PyTorch worker owning 1+ DEV environments."""
    os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".numba-cache"))
    os.chdir(SK)
    from final_solution.rl.env_wrapper import RLV10EnvWrapper
    from final_solution.rl.hierarchical_wrapper import HierarchicalRLPhysicsV10
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

    cfg = TrainConfig(**cfg_dict)
    ctrl_kwargs = _controller_kwargs_from_cfg(cfg)

    envs: dict[str, RLV10EnvWrapper] = {}
    obs_map: dict[str, np.ndarray] = {}
    try:
        for i, sc in enumerate(scenarios):
            folder = SK / "smart_buildings/training_scenarios" / sc
            env = load_hybrid_environment(folder / "config.gin")
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.0
            meta = create_building_meta_data(env, folder)
            spec = env.action_spec()
            ctrl = HierarchicalRLPhysicsV10(meta, spec, **ctrl_kwargs)
            wrap = RLV10EnvWrapper(env, ctrl, reward_scale=cfg.reward_scale)
            obs0, _ = wrap.reset(seed=cfg.seed + worker_id * 31 + i)
            if cfg.stagger_warmup:
                # Advance past Sunday sleep with exact zero-residual v10 at staggered day phases
                warm_steps = 288 + ((worker_id + i) % 3) * 144
                for _ in range(warm_steps):
                    obs0, _, term_w, trunc_w, _ = wrap.step(None)
                    if term_w or trunc_w:
                        obs0, _ = wrap.reset()
            obs_map[sc] = obs0
            envs[sc] = wrap

        conn.send(("ready", list(envs.keys())))

        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "close":
                break
            if cmd == "rollout":
                _, weights, update_idx = msg
                rng = np.random.default_rng(cfg.seed * 1009 + update_idx * 37 + worker_id)
                out_rollouts = []
                for sc, wrap in envs.items():
                    obs = obs_map[sc]
                    T = cfg.rollout_steps
                    n_rows = wrap.observation_space.shape[0]
                    f_buf = np.zeros((T, n_rows, FEATURE_DIM + 2), dtype=np.float32)
                    a_buf = np.zeros((T, n_rows, 2), dtype=np.float32)
                    m_buf = np.zeros((T, n_rows, 2), dtype=bool)
                    lp_buf = np.zeros((T, n_rows, 2), dtype=np.float32)
                    r_buf = np.zeros(T, dtype=np.float32)
                    off_r_buf = np.zeros(T, dtype=np.float32)
                    v_buf = np.zeros(T, dtype=np.float32)
                    nv_buf = np.zeros(T, dtype=np.float32)
                    priority_buf = np.ones(T, dtype=np.float32)
                    term_buf = np.zeros(T, dtype=bool)
                    trunc_buf = np.zeros(T, dtype=bool)
                    diag_sum = {
                        "available_channels": 0,
                        "attempted_channels": 0,
                        "saturation_masked_channels": 0,
                        "total_abs_action_diff": 0.0,
                        "mpc_wait_calls": 0,
                        "mpc_wait_offs": 0,
                        "active_steps": 0,
                    }

                    for t in range(T):
                        mask_np = wrap.current_action_mask
                        if cfg.phase_weights:
                            priority_buf[t] = cfg.phase_weights.get(decision_phase(wrap.controller), 1.0)
                        mean, std, val = _np_forward_ac(obs, weights)
                        raw = (mean + std * rng.standard_normal(mean.shape)).astype(np.float32)
                        lp_ch = _np_squashed_lp(raw, mean, std, mask_np)
                        residual = np.tanh(raw)

                        next_obs, r_scaled, terminated, truncated, info = wrap.step(residual)
                        if not np.isfinite(r_scaled):
                            raise ValueError(f"Non-finite reward in {sc}: {r_scaled}")
                        _, _, next_val = _np_forward_ac(next_obs, weights) if not (terminated or truncated) else (None, None, 0.0)

                        f_buf[t] = obs
                        a_buf[t] = raw
                        m_buf[t] = mask_np
                        lp_buf[t] = lp_ch
                        r_buf[t] = r_scaled
                        off_r_buf[t] = info["official_reward"]
                        v_buf[t] = val
                        nv_buf[t] = next_val
                        term_buf[t] = terminated
                        trunc_buf[t] = truncated

                        d = info["residual_diagnostics"]
                        for k in ("available_channels", "attempted_channels", "saturation_masked_channels", "mpc_wait_calls", "mpc_wait_offs"):
                            diag_sum[k] += int(d[k])
                        diag_sum["total_abs_action_diff"] += float(d["total_abs_action_diff"])
                        if d["available_channels"] > 0:
                            diag_sum["active_steps"] += 1

                        if terminated or truncated:
                            obs, _ = wrap.reset()
                        else:
                            obs = next_obs
                    obs_map[sc] = obs

                    adv, ret = _np_gae(r_buf, v_buf, nv_buf, term_buf, trunc_buf, cfg.gamma, cfg.gae_lambda)
                    out_rollouts.append(
                        {
                            "scenario": sc,
                            "features": f_buf,
                            "raw_actions": a_buf,
                            "action_mask": m_buf,
                            "old_log_probs_ch": lp_buf,
                            "advantages": adv,
                            "returns": ret,
                            "policy_weights": priority_buf,
                            "official_rewards": off_r_buf,
                            "diagnostics": diag_sum,
                        }
                    )
                conn.send(("rollout", out_rollouts))
    finally:
        for wrap in envs.values():
            try:
                wrap.close()
            except Exception:
                pass
        conn.close()


def _export_np_weights(model: Any) -> dict[str, np.ndarray]:
    return {
        "e0_w": model.zone_encoder[0].weight.detach().cpu().numpy().copy(),
        "e0_b": model.zone_encoder[0].bias.detach().cpu().numpy().copy(),
        "e1_w": model.zone_encoder[2].weight.detach().cpu().numpy().copy(),
        "e1_b": model.zone_encoder[2].bias.detach().cpu().numpy().copy(),
        "za_w": model.zone_actor.weight.detach().cpu().numpy().copy(),
        "za_b": model.zone_actor.bias.detach().cpu().numpy().copy(),
        "aa_w": model.ahu_actor.weight.detach().cpu().numpy().copy(),
        "aa_b": model.ahu_actor.bias.detach().cpu().numpy().copy(),
        "z_ls": model.zone_log_std.detach().cpu().numpy().copy(),
        "a_ls": model.ahu_log_std.detach().cpu().numpy().copy(),
        "ce0_w": model.critic_encoder[0].weight.detach().cpu().numpy().copy(),
        "ce0_b": model.critic_encoder[0].bias.detach().cpu().numpy().copy(),
        "ce1_w": model.critic_encoder[2].weight.detach().cpu().numpy().copy(),
        "ce1_b": model.critic_encoder[2].bias.detach().cpu().numpy().copy(),
        "c0_w": model.critic[0].weight.detach().cpu().numpy().copy(),
        "c0_b": model.critic[0].bias.detach().cpu().numpy().copy(),
        "c1_w": model.critic[2].weight.detach().cpu().numpy().copy(),
        "c1_b": model.critic[2].bias.detach().cpu().numpy().copy(),
    }


def train_main(
    cfg: TrainConfig,
    out_dir: Path,
    scenarios: tuple[str, ...] = DEV10_SCENARIOS,
    *,
    initial_model: Path | None = None,
) -> None:
    import torch
    from torch.nn.functional import pad, smooth_l1_loss
    from final_solution.rl.deepsets_policy import (
        ContextAHUActorCritic,
        reduce_policy_terms,
        squashed_log_prob_channels,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n", encoding="utf-8")

    torch.set_num_threads(4)
    torch.manual_seed(cfg.seed)
    model = ContextAHUActorCritic(
        feature_dim=FEATURE_DIM,
        hidden_size=cfg.hidden_size,
        zone_init_log_std=cfg.zone_init_log_std,
        ahu_init_log_std=cfg.ahu_init_log_std,
    )
    if initial_model is not None:
        model.load_state_dict(torch.load(initial_model, map_location="cpu", weights_only=True))
    actor_params = model.actor_parameters()
    critic_params = model.critic_parameters()
    actor_opt = torch.optim.AdamW(actor_params, lr=cfg.learning_rate, eps=1e-5, weight_decay=cfg.weight_decay)
    critic_opt = torch.optim.Adam(critic_params, lr=cfg.critic_learning_rate, eps=1e-5)

    def save_ckpt(update: int) -> Path:
        path = out_dir / f"actor_{update:04d}.json"
        art = model.artifact(
            mode=cfg.mode,
            controller_cfg=_controller_kwargs_from_cfg(cfg),
            meta={"update": update, "seed": cfg.seed, "log_ratio_reduction": cfg.log_ratio_reduction},
        )
        path.write_text(json.dumps(art, allow_nan=False) + "\n", encoding="utf-8")
        return path

    def pack_rollouts(rollouts: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        row_counts = [r["features"].shape[1] for r in rollouts]
        max_rows = max(row_counts)
        batch: dict[str, torch.Tensor] = {}
        for field in ("features", "raw_actions", "action_mask", "old_log_probs_ch"):
            batch[field] = torch.cat(
                [
                    pad(torch.from_numpy(r[field]), (0, 0, 0, max_rows - n_r))
                    for r, n_r in zip(rollouts, row_counts, strict=True)
                ],
                dim=0,
            )
        counts = torch.cat(
            [torch.full((len(r["features"]),), n_r, dtype=torch.long) for r, n_r in zip(rollouts, row_counts, strict=True)]
        )
        batch["zone_mask"] = torch.arange(max_rows).unsqueeze(0) < counts.unsqueeze(1)
        batch["returns"] = torch.cat([torch.from_numpy(r["returns"]) for r in rollouts], dim=0)
        if cfg.phase_weights:
            batch["policy_weights"] = torch.cat([torch.from_numpy(r["policy_weights"]) for r in rollouts])

        if cfg.per_scenario_adv_norm:
            # Multi-task normalization: every climate/building gets equal advantage scale
            norm_advs = []
            for r in rollouts:
                adv_r = torch.from_numpy(r["advantages"])
                act_r = torch.from_numpy(r["action_mask"]).any(dim=(-2, -1))
                if int(act_r.sum().item()) >= 4:
                    a_sub = adv_r[act_r]
                    m = a_sub.mean()
                    s = a_sub.std(unbiased=False).clamp_min(1e-6)
                    norm_advs.append(torch.where(act_r, (adv_r - m) / s, torch.zeros_like(adv_r)))
                else:
                    norm_advs.append(torch.zeros_like(adv_r))
            batch["advantages"] = torch.cat(norm_advs, dim=0)
        else:
            batch["advantages"] = torch.cat([torch.from_numpy(r["advantages"]) for r in rollouts], dim=0)
            has_active = batch["action_mask"].any(dim=(-2, -1))
            adv = batch["advantages"]
            if has_active.any():
                act_adv = adv[has_active]
                mean = act_adv.mean()
                std = act_adv.std(unbiased=False).clamp_min(1e-8)
                batch["advantages"] = torch.where(has_active, (adv - mean) / std, torch.zeros_like(adv))
            else:
                batch["advantages"] = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
        return batch

    def ppo_terms(batch: dict[str, torch.Tensor], rows: Any):
        feats = batch["features"][rows]
        zmask = batch["zone_mask"][rows]
        amask = batch["action_mask"][rows]
        dist, value = model(feats, zmask)
        new_lp_ch = squashed_log_prob_channels(dist, batch["raw_actions"][rows], amask)
        per_ch_lr = new_lp_ch - batch["old_log_probs_ch"][rows]
        is_ahu = feats[..., FEATURE_DIM + 1] > 0.5
        log_ratio, joint_log_ratio, entropy = reduce_policy_terms(
            per_ch_lr, dist.entropy(), amask, is_ahu, cfg.log_ratio_reduction
        )
        has_active = amask.any(dim=(-2, -1))
        ratio = log_ratio.clamp(-10.0, 10.0).exp()
        clipped = ratio.clamp(1.0 - cfg.clip_range, 1.0 + cfg.clip_range)
        adv = batch["advantages"][rows]
        pg_per_step = -torch.minimum(ratio * adv, clipped * adv)
        if has_active.any() and cfg.phase_weights:
            weights = batch["policy_weights"][rows][has_active]
            pg_loss = (pg_per_step[has_active] * weights).sum() / weights.sum()
            ent_mean = entropy[has_active].mean()
        elif has_active.any():
            pg_loss = pg_per_step[has_active].mean()
            ent_mean = entropy[has_active].mean()
        else:
            pg_loss = pg_per_step.mean() * 0.0
            ent_mean = entropy.mean() * 0.0
        value_loss = smooth_l1_loss(value, batch["returns"][rows], beta=2.0)
        return pg_loss, value_loss, ent_mean, log_ratio, joint_log_ratio, has_active

    def ppo_update(batch: dict[str, torch.Tensor]) -> dict[str, float]:
        previous_actor = [p.detach().clone() for p in actor_params]
        size = len(batch["returns"])
        actor_gn: list[float] = []
        critic_gn: list[float] = []
        epochs_done = 0
        for _ in range(cfg.epochs):
            epochs_done += 1
            epoch_kls: list[float] = []
            for rows in torch.randperm(size).split(cfg.minibatch_size):
                pg_loss, v_loss, ent, log_ratio, _, has_active = ppo_terms(batch, rows)
                actor_loss = pg_loss - cfg.entropy_coef * ent
                if not (torch.isfinite(actor_loss) and torch.isfinite(v_loss)):
                    raise ValueError("Non-finite PPO loss")
                actor_opt.zero_grad()
                critic_opt.zero_grad()
                actor_loss.backward()
                v_loss.backward()
                gn_a = torch.nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm, error_if_nonfinite=True)
                gn_c = torch.nn.utils.clip_grad_norm_(critic_params, cfg.max_grad_norm, error_if_nonfinite=True)
                actor_gn.append(float(gn_a.item()))
                critic_gn.append(float(gn_c.item()))
                actor_opt.step()
                critic_opt.step()
                with torch.no_grad():
                    if has_active.any():
                        lr_a = log_ratio[has_active].clamp(-10.0, 10.0)
                        epoch_kls.append(float((lr_a.expm1() - lr_a).mean().item()))
            if epoch_kls and (sum(epoch_kls) / len(epoch_kls)) > cfg.target_kl:
                break

        with torch.no_grad():
            pg_loss, v_loss, ent, log_ratio, joint_log_ratio, has_active = ppo_terms(batch, slice(None))
            if has_active.any():
                lr_a = log_ratio[has_active].to(torch.float64).clamp(-10.0, 10.0)
                jlr_a = joint_log_ratio[has_active].to(torch.float64).clamp(-20.0, 20.0)
                clip_frac = float((lr_a.expm1().abs() > cfg.clip_range).float().mean().item())
                approx_kl = float((lr_a.expm1() - lr_a).mean().item())
                j_clip = float((jlr_a.expm1().abs() > cfg.clip_range).float().mean().item())
                j_kl = float((jlr_a.expm1() - jlr_a).mean().item())
            else:
                clip_frac = approx_kl = j_clip = j_kl = 0.0
            delta = torch.cat([(p - old).flatten() for p, old in zip(actor_params, previous_actor, strict=True)])
            return {
                "pg_loss": float(pg_loss.item()),
                "v_loss": float(v_loss.item()),
                "entropy": float(ent.item()),
                "grad_norm": sum(actor_gn) / max(len(actor_gn), 1),
                "critic_grad_norm": sum(critic_gn) / max(len(critic_gn), 1),
                "param_delta_norm": float(delta.norm().item()),
                "clip_fraction": clip_frac,
                "approx_kl": approx_kl,
                "joint_clip_fraction": j_clip,
                "joint_approx_kl": j_kl,
                "epochs_done": float(epochs_done),
                "zone_std_0": float(model.zone_log_std[0].clamp(-5.0, 0.5).exp().item()),
                "zone_std_1": float(model.zone_log_std[1].clamp(-5.0, 0.5).exp().item()),
                "ahu_std_0": float(model.ahu_log_std[0].clamp(-5.0, 0.5).exp().item()),
                "ahu_std_1": float(model.ahu_log_std[1].clamp(-5.0, 0.5).exp().item()),
            }

    save_ckpt(0)

    n_workers = min(cfg.workers, len(scenarios))
    buckets: list[list[str]] = [[] for _ in range(n_workers)]
    for idx, sc in enumerate(scenarios):
        buckets[idx % n_workers].append(sc)

    ctx = mp.get_context("spawn")
    procs = []
    conns = []
    t0 = time.monotonic()
    print(f"Spawning {n_workers} zero-PyTorch workers for {len(scenarios)} DEV scenarios (mode={cfg.mode})...", flush=True)
    for wid, sc_list in enumerate(buckets):
        parent_conn, child_conn = ctx.Pipe()
        p = ctx.Process(target=_worker_main, args=(child_conn, sc_list, asdict(cfg), wid))
        p.start()
        child_conn.close()
        procs.append(p)
        conns.append(parent_conn)

    try:
        for conn in conns:
            tag, _ = conn.recv()
            assert tag == "ready"
        print(f"All {len(scenarios)} DEV environments loaded in {time.monotonic() - t0:.1f}s.", flush=True)

        history_path = out_dir / "train_history.jsonl"
        history_path.write_text("", encoding="utf-8")
        t_train = time.monotonic()

        for update in range(1, cfg.updates + 1):
            frac = 1.0 - (update - 1) / max(cfg.updates, 1)
            lr_now = cfg.min_learning_rate + frac * (cfg.learning_rate - cfg.min_learning_rate)
            for pg in actor_opt.param_groups:
                pg["lr"] = lr_now
            for pg in critic_opt.param_groups:
                pg["lr"] = 0.2 * cfg.critic_learning_rate + 0.8 * frac * cfg.critic_learning_rate

            weights = _export_np_weights(model)
            for conn in conns:
                conn.send(("rollout", weights, update))

            rollouts: list[dict[str, Any]] = []
            for conn in conns:
                tag, part = conn.recv()
                assert tag == "rollout"
                rollouts.extend(part)

            batch = pack_rollouts(rollouts)
            row = ppo_update(batch)

            all_off_r = np.concatenate([r["official_rewards"] for r in rollouts])
            mean_off_r = float(all_off_r.mean())
            tot_steps = len(all_off_r)
            d_tot = {k: sum(r["diagnostics"][k] for r in rollouts) for k in rollouts[0]["diagnostics"]}

            row.update(
                {
                    "update": update,
                    "lr": lr_now,
                    "simulator_steps": update * tot_steps,
                    "official_step_reward": mean_off_r,
                    "mean_loss_step": -mean_off_r,
                    "active_step_frac": d_tot["active_steps"] / max(tot_steps, 1),
                    "saturation_masked_frac": d_tot["saturation_masked_channels"] / max(d_tot["attempted_channels"], 1),
                    "effective_action_diff": d_tot["total_abs_action_diff"] / max(d_tot["available_channels"], 1),
                    "mpc_wait_calls": int(d_tot["mpc_wait_calls"]),
                    "mpc_wait_offs": int(d_tot["mpc_wait_offs"]),
                    "elapsed_s": round(time.monotonic() - t_train, 1),
                }
            )
            if cfg.phase_weights:
                active = batch["action_mask"].any(dim=(-2, -1))
                weights = batch["policy_weights"][active]
                row["priority_steps"] = int((weights > 1).sum().item())
                row["priority_policy_weight_fraction"] = float(
                    weights[weights > 1].sum().item() / max(weights.sum().item(), 1.0)
                )
            with history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, allow_nan=False) + "\n")

            if update == 1 or update % 5 == 0 or update == cfg.updates:
                print(
                    f"[u={update:03d}/{cfg.updates:03d} | {row['elapsed_s']:5.1f}s] "
                    f"loss={row['mean_loss_step']:.5f} kl={row['approx_kl']:.4f} clip={row['clip_fraction']:.3f} "
                    f"diff={row['effective_action_diff']:.4f} sat={row['saturation_masked_frac']:.3f} "
                    f"mpc_off={row['mpc_wait_offs']}/{row['mpc_wait_calls']} "
                    f"std=({row['zone_std_0']:.2f},{row['ahu_std_0']:.2f})",
                    flush=True,
                )

            if update % cfg.checkpoint_every == 0 or update == cfg.updates:
                save_ckpt(update)
                torch.save(model.state_dict(), out_dir / f"model_{update:04d}.pt")
    finally:
        for conn in conns:
            try:
                conn.send(("close",))
            except Exception:
                pass
            conn.close()
        for p in procs:
            p.join(timeout=15)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("hierarchical", "actuator"), required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--updates", type=int, default=50)
    p.add_argument("--rollout-steps", type=int, default=144)
    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=5e-5)
    p.add_argument("--reduction", choices=("balanced", "mean", "sum"), default="balanced")
    p.add_argument("--per-scenario-norm", action="store_true")
    p.add_argument("--entropy-coef", type=float, default=0.002)
    p.add_argument("--target-kl", type=float, default=0.025)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--zone-log-std", type=float, default=-1.8)
    p.add_argument("--ahu-log-std", type=float, default=-1.2)
    p.add_argument("--zone-scale", type=float, default=0.22)
    p.add_argument("--ahu-dev-scale", type=float, default=0.12)
    args = p.parse_args()

    cfg = TrainConfig(
        mode=args.mode,
        updates=args.updates,
        rollout_steps=args.rollout_steps,
        checkpoint_every=args.checkpoint_every,
        workers=args.workers,
        seed=args.seed,
        learning_rate=args.lr,
        min_learning_rate=args.min_lr,
        log_ratio_reduction=args.reduction,
        per_scenario_adv_norm=args.per_scenario_norm,
        entropy_coef=args.entropy_coef,
        target_kl=args.target_kl,
        weight_decay=args.weight_decay,
        zone_init_log_std=args.zone_log_std,
        ahu_init_log_std=args.ahu_log_std,
        zone_margin_scale_k=args.zone_scale,
        ahu_wait_dev_scale_k=args.ahu_dev_scale,
    )
    train_main(cfg, args.out_dir)


if __name__ == "__main__":
    main()
