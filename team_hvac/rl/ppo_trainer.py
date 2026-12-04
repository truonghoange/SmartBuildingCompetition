"""Collect per-building rollouts and train a shared residual policy with PPO."""

import argparse
import json
import sys
from contextlib import ExitStack, chdir, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import torch
from torch.nn.functional import pad

from .per_zone_actor_critic import PerZoneActorCritic, squashed_log_prob
from .wrapper import ResidualEnvWrapper


@dataclass(frozen=True)
class PPOConfig:
    updates: int = 4
    rollout_steps: int = 128
    seed: int = 42
    delta_scale: float = 0.2
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.001
    max_grad_norm: float = 0.5
    epochs: int = 4
    minibatch_size: int = 64
    log_ratio_reduction: str = "sum"


def compute_gae(rewards, values, next_values, terminated, truncated, gamma, gae_lambda):
    """Bootstrap at a time limit and stop advantage propagation across resets."""
    deltas = rewards + gamma * next_values.masked_fill(terminated, 0.0) - values
    continuation = ~(terminated | truncated)
    advantages = torch.empty_like(rewards)
    trace = 0.0
    for step in range(len(rewards) - 1, -1, -1):
        trace = deltas[step] + gamma * gae_lambda * continuation[step] * trace
        advantages[step] = trace
    return advantages, advantages + values


@torch.no_grad()
def collect_rollout(env, model, obs, config):
    """Collect one unpadded trajectory and preserve its last observation."""
    action_mask = torch.from_numpy(env.available_actions)
    observations, actions, log_probs = [], [], []
    rewards, values, next_values = [], [], []
    terminals, time_limits = [], []
    diagnostics = {
        "available_channels": 0,
        "attempted_channels": 0,
        "saturation_masked_channels": 0,
        "total_abs_action_diff": 0.0,
    }

    for _ in range(config.rollout_steps):
        features = torch.from_numpy(obs)
        distribution, value = model(features.unsqueeze(0))
        raw_action = distribution.sample()
        log_prob = squashed_log_prob(distribution, raw_action, action_mask.unsqueeze(0))
        residual = raw_action[0].tanh().numpy()
        next_obs, reward, terminated, truncated, info = env.step(residual)
        if not torch.isfinite(torch.tensor(reward)):
            raise ValueError(f"Simulator returned a non-finite reward: {reward}")

        observations.append(features)
        actions.append(raw_action[0])
        log_probs.append(log_prob.item())
        rewards.append(reward)
        values.append(value.item())
        next_values.append(model(torch.from_numpy(next_obs).unsqueeze(0))[1].item())
        terminals.append(terminated)
        time_limits.append(truncated)
        for key in diagnostics:
            diagnostics[key] += info["residual_diagnostics"][key]
        obs = env.reset()[0] if terminated or truncated else next_obs

    reward_tensor = torch.tensor(rewards, dtype=torch.float32)
    advantages, returns = compute_gae(
        reward_tensor, torch.tensor(values), torch.tensor(next_values),
        torch.tensor(terminals, dtype=torch.bool), torch.tensor(time_limits, dtype=torch.bool),
        config.gamma, config.gae_lambda,
    )
    return {
        "features": torch.stack(observations),
        "raw_actions": torch.stack(actions),
        "action_mask": action_mask.expand(config.rollout_steps, -1, -1),
        "old_log_probs": torch.tensor(log_probs),
        "advantages": advantages,
        "returns": returns,
        "rewards": reward_tensor,
        "diagnostics": diagnostics,
    }, obs


def pack_rollouts(rollouts):
    """Pad zones for mixed-size minibatches while keeping masks for both heads."""
    zone_counts = [rollout["features"].shape[1] for rollout in rollouts]
    max_zones = max(zone_counts)
    batch = {}
    for field in ("features", "raw_actions", "action_mask"):
        batch[field] = torch.cat([
            pad(rollout[field], (0, 0, 0, max_zones - zones))
            for rollout, zones in zip(rollouts, zone_counts, strict=True)
        ])
    counts = torch.cat([
        torch.full((len(rollout["features"]),), zones) for rollout, zones
        in zip(rollouts, zone_counts, strict=True)
    ])
    batch["zone_mask"] = torch.arange(max_zones).unsqueeze(0) < counts.unsqueeze(1)
    for field in ("old_log_probs", "advantages", "returns"):
        batch[field] = torch.cat([rollout[field] for rollout in rollouts])
    advantages = batch["advantages"]
    batch["advantages"] = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)
    return batch


def reduce_log_ratio(joint_log_ratio, action_mask, reduction):
    """Return the joint log ratio or its mean per active action channel."""
    if reduction == "sum":
        return joint_log_ratio
    if reduction == "mean":
        return joint_log_ratio / action_mask.sum(dim=(-2, -1)).clamp_min(1)
    raise ValueError(f"Unknown log ratio reduction: {reduction}")


def ppo_terms(model, batch, rows, config):
    distribution, value = model(batch["features"][rows], batch["zone_mask"][rows])
    action_mask = batch["action_mask"][rows]
    new_log_prob = squashed_log_prob(distribution, batch["raw_actions"][rows], action_mask)
    joint_log_ratio = new_log_prob - batch["old_log_probs"][rows]
    log_ratio = reduce_log_ratio(joint_log_ratio, action_mask, config.log_ratio_reduction)
    ratio = log_ratio.exp()
    clipped_ratio = ratio.clamp(1.0 - config.clip_range, 1.0 + config.clip_range)
    advantages = batch["advantages"][rows]
    pg_loss = -torch.minimum(ratio * advantages, clipped_ratio * advantages).mean()
    value_loss = (value - batch["returns"][rows]).square().mean()
    latent_entropy = distribution.entropy().masked_fill(~action_mask, 0.0).sum(dim=(-2, -1))
    return pg_loss, value_loss, latent_entropy.mean(), log_ratio, joint_log_ratio


def ppo_update(model, optimizer, batch, config):
    previous = [param.detach().clone() for param in model.parameters()]
    size = len(batch["returns"])
    grad_norms = []
    for _ in range(config.epochs):
        for rows in torch.randperm(size).split(config.minibatch_size):
            pg_loss, value_loss, entropy, _, _ = ppo_terms(model, batch, rows, config)
            loss = pg_loss + config.value_coef * value_loss - config.entropy_coef * entropy
            if not torch.isfinite(loss):
                raise ValueError("Non-finite PPO loss")
            optimizer.zero_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.max_grad_norm, error_if_nonfinite=True
            )
            grad_norms.append(norm.item())
            optimizer.step()

    with torch.no_grad():
        pg_loss, value_loss, entropy, log_ratio, joint_log_ratio = ppo_terms(model, batch, slice(None), config)
        joint_log_ratio = joint_log_ratio.to(torch.float64)
        delta = torch.cat([
            (param - old).flatten() for param, old in zip(model.parameters(), previous, strict=True)
        ])
        return {
            "pg_loss": pg_loss.item(),
            "v_loss": value_loss.item(),
            "entropy": entropy.item(),
            "grad_norm": sum(grad_norms) / len(grad_norms),
            "param_delta_norm": delta.norm().item(),
            "clip_fraction": (log_ratio.expm1().abs() > config.clip_range).float().mean().item(),
            "approx_kl": (log_ratio.expm1() - log_ratio).mean().item(),
            "joint_clip_fraction": (joint_log_ratio.expm1().abs() > config.clip_range).float().mean().item(),
            "joint_approx_kl": (joint_log_ratio.expm1() - joint_log_ratio).mean().item(),
        }


def train(envs, config, *, on_update=None, model_factory=PerZoneActorCritic):
    torch.manual_seed(config.seed)
    model = model_factory()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    observations = {name: env.reset(seed=config.seed)[0] for name, env in envs.items()}
    history = []
    if on_update is not None:
        on_update(0, model)
    for update in range(1, config.updates + 1):
        rollouts = []
        for name, env in envs.items():
            rollout, observations[name] = collect_rollout(env, model, observations[name], config)
            rollouts.append(rollout)

        row = ppo_update(model, optimizer, pack_rollouts(rollouts), config)
        rewards = torch.cat([rollout["rewards"] for rollout in rollouts])
        reward = rewards.mean().item()
        signals = {
            key: sum(rollout["diagnostics"][key] for rollout in rollouts)
            for key in rollouts[0]["diagnostics"]
        }
        row.update(
            update=update,
            simulator_steps=update * len(rewards),
            official_step_reward=reward,
            train_reward=reward,
            scenario_mean_reward={
                name: rollout["rewards"].mean().item()
                for name, rollout in zip(envs, rollouts, strict=True)
            },
            saturation_masked_frac=signals["saturation_masked_channels"] / max(signals["attempted_channels"], 1),
            effective_action_diff=signals["total_abs_action_diff"] / max(signals["available_channels"], 1),
        )
        history.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
        if on_update is not None and on_update(update, model) is False:
            break
    return model, history


DEV_SCENARIOS = ("building_train_1/fairbanks_1", "building_train_2/phoenix_6")


@contextmanager
def open_scenarios(scenarios, delta_scale, controller_factory=None, *, wrapper_factory=ResidualEnvWrapper):
    """Load independent simulator instances with a fresh controller per building."""
    kit = Path(__file__).resolve().parents[2] / "starter-kit"
    if str(kit) not in sys.path:
        sys.path.insert(0, str(kit))
    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

    if controller_factory is None:
        controller_factory = PIDWaterResetPolicy

    with chdir(kit), ExitStack() as stack:
        envs = {}
        for scenario in scenarios:
            folder = Path("smart_buildings/training_scenarios") / scenario
            env = load_hybrid_environment(folder / "config.gin")
            stack.callback(env.close)
            env.metrics_path = None
            metadata = create_building_meta_data(env, folder)
            metadata["occupancy_normalization_constant"] = env.occupancy_normalization_constant
            controller = controller_factory(metadata, env.action_spec())
            envs[scenario] = wrapper_factory(env, controller, metadata, delta_scale=delta_scale)
        yield envs


def main():
    parser = argparse.ArgumentParser(description="Run the Day 4 local PPO smoke test.")
    parser.add_argument("--updates", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=128, help="Steps per building per update")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("team_hvac/results/day4_ppo_smoke.json"))
    args = parser.parse_args()
    if args.updates < 1 or args.rollout_steps < 1:
        parser.error("--updates and --rollout-steps must be positive")
    config = PPOConfig(updates=args.updates, rollout_steps=args.rollout_steps, seed=args.seed)
    output = args.output.resolve()

    torch.set_num_threads(1)
    started = perf_counter()
    with open_scenarios(DEV_SCENARIOS, config.delta_scale) as envs:
        _, history = train(envs, config)

    report = {
        "purpose": "Day 4 PPO smoke test",
        "base_controller": "starter-kit pid_water",
        "device": "cpu",
        "torch_version": str(torch.__version__),
        "scenarios": {name: env.observation_space.shape[0] for name, env in envs.items()},
        "config": asdict(config),
        "elapsed_seconds": round(perf_counter() - started, 2),
        "updates": history,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
