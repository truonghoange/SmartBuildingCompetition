"""Train a shared per-zone residual PPO policy and export deterministic weights."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Normal

from residual_hvac.experiment import TRAIN, open_scenario, save_json
from residual_hvac.policy import NumpyActor, ResidualEnv, ZONE_ACTION_FIELDS, ZoneFeatures
from residual_hvac.pure import PURE_FEATURE_NAMES, ZONE_OUTPUTS, PureEnv


class PerZoneActorCritic(nn.Module):
    def __init__(self, obs_dim=14, act_dim=2, hidden_dim=64):
        super().__init__()
        self.actor_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
        )
        nn.init.orthogonal_(self.actor_net[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor_net[-1].bias)
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), -1.0))
        self.critic_enc = nn.Sequential(nn.Linear(obs_dim, hidden_dim), nn.Tanh())
        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1),
        )

    def get_value(self, obs):
        return self.critic_head(self.critic_enc(obs).mean(dim=-2)).squeeze(-1)

    def get_action_and_value(self, obs, action=None):
        mean = self.actor_net(obs)
        dist = Normal(mean, self.actor_logstd.exp().expand_as(mean))
        if action is None:
            action = dist.sample()
        return (action, dist.log_prob(action).sum(dim=(-2, -1)),
                dist.entropy().sum(dim=(-2, -1)), self.get_value(obs))

    @staticmethod
    def decode_sample(action):
        return action.tanh().numpy()


class PureActorCritic(PerZoneActorCritic):
    def __init__(self):
        super().__init__(obs_dim=len(PURE_FEATURE_NAMES), act_dim=ZONE_OUTPUTS)
        self.actor_logstd = nn.Parameter(torch.full((1,), -1.0))

    def set_layout(self, layout):
        self.continuous_projection = torch.from_numpy(layout.continuous_projection)
        self.discrete_projection = torch.from_numpy(layout.discrete_projection)
        self.n_cont = layout.n_cont

    def get_action_and_value(self, obs, action=None):
        logits = self.actor_net(obs).flatten(start_dim=-2)
        continuous = Normal(logits @ self.continuous_projection, self.actor_logstd.exp())
        discrete = Bernoulli(logits=logits @ self.discrete_projection)
        if action is None:
            action = torch.cat((continuous.sample(), discrete.sample()), dim=-1)
        logp = (
            continuous.log_prob(action[..., :self.n_cont]).sum(dim=-1)
            + discrete.log_prob(action[..., self.n_cont:]).sum(dim=-1)
        )
        entropy = continuous.entropy().sum(dim=-1) + discrete.entropy().sum(dim=-1)
        return action, logp, entropy, self.get_value(obs)

    @staticmethod
    def decode_sample(action):
        return action.numpy()


def update_ppo(env, agent, optimizer, obs, rollout_length, gamma=0.99, gae_lambda=0.95):
    observations, actions, old_logp, values = [], [], [], []
    rewards, bootstrap_rewards, episode_ends = [], [], []
    for _ in range(rollout_length):
        with torch.no_grad():
            action, logp, _, value = agent.get_action_and_value(obs)
        features, reward, terminated, truncated, _ = env.step(agent.decode_sample(action))
        if not np.isfinite(reward) or not np.isfinite(features).all():
            raise ValueError("Nonfinite simulator output.")
        adjusted_reward = float(reward)
        if truncated and not terminated:
            with torch.no_grad():
                adjusted_reward += gamma * agent.get_value(torch.from_numpy(features)).item()
        observations.append(obs)
        actions.append(action)
        old_logp.append(logp)
        values.append(value.item())
        rewards.append(reward)
        bootstrap_rewards.append(adjusted_reward)
        episode_ends.append(terminated or truncated)
        if terminated or truncated:
            features, _ = env.reset()
        obs = torch.from_numpy(features)

    with torch.no_grad():
        next_value = agent.get_value(obs).item()
    advantages = torch.empty(rollout_length)
    gae = 0.0
    for step in reversed(range(rollout_length)):
        mask = 1.0 - float(episode_ends[step])
        delta = bootstrap_rewards[step] + gamma * mask * next_value - values[step]
        gae = delta + gamma * gae_lambda * mask * gae
        advantages[step] = gae
        next_value = values[step]

    returns = advantages + torch.tensor(values)
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    observations, actions, old_logp = map(torch.stack, (observations, actions, old_logp))
    losses = []
    for _ in range(4):
        for batch in torch.randperm(rollout_length).split(64):
            _, logp, entropy, value = agent.get_action_and_value(observations[batch], actions[batch])
            ratio = (logp - old_logp[batch]).exp()
            clipped_ratio = ratio.clamp(0.8, 1.2)
            policy_loss = -torch.minimum(ratio * advantages[batch], clipped_ratio * advantages[batch]).mean()
            value_loss = (value - returns[batch]).square().mean()
            loss = policy_loss + 0.25 * value_loss - 0.01 * entropy.mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), max_norm=0.5, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
    return obs, float(np.mean(rewards)), float(np.mean(losses))


def save_actor(directory, agent, obs, args, params, update):
    layers = [
        [layer.weight.detach().tolist(), layer.bias.detach().tolist()]
        for layer in agent.actor_net if isinstance(layer, nn.Linear)
    ]
    with torch.no_grad():
        np.testing.assert_allclose(NumpyActor(layers).logits(obs.numpy()),
                                   agent.actor_net(obs).numpy(), rtol=1e-5, atol=1e-6)
    feature_names = PURE_FEATURE_NAMES if args.mode == "pure" else ZoneFeatures.feature_names
    metadata = dict(
        mode=args.mode, params=params, delta_scale=args.delta_scale, seed=args.seed,
        steps=update * args.rollout, scenarios=args.scenarios, feature_names=feature_names,
    )
    if args.mode == "residual":
        metadata.update(action_fields=ZONE_ACTION_FIELDS, actor_output="tanh")
    checkpoint = directory / f"{args.mode}_ppo.pt"
    temporary = checkpoint.with_suffix(".pt.tmp")
    torch.save(dict(
        model_state_dict=agent.state_dict(), model_args=dict(
            obs_dim=len(feature_names), act_dim=agent.actor_net[-1].out_features, hidden_dim=64,
        ), **metadata,
    ), temporary)
    temporary.replace(checkpoint)
    actor_path = directory / f"{directory.name}.json"
    save_json(actor_path, dict(layers=layers, **metadata))


def train(args):
    params = json.loads(args.params.read_text(encoding="utf-8"))["params"] if args.params else None
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    agent = PureActorCritic() if args.mode == "pure" else PerZoneActorCritic()
    optimizer = torch.optim.Adam(agent.parameters(), lr=3e-4, eps=1e-5)
    with (directory / "training.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["update", "scenario", "steps", "mean_step_reward", "mean_ppo_loss", "seconds"])
        for start in range(0, args.updates, args.updates_per_scenario):
            scenario = args.scenarios[(start // args.updates_per_scenario) % len(args.scenarios)]
            with open_scenario(scenario) as (raw_env, meta):
                if args.mode == "pure":
                    env = PureEnv(raw_env, meta)
                    agent.set_layout(env.layout)
                else:
                    env = ResidualEnv(raw_env, meta, params, args.delta_scale)
                features, _ = env.reset(seed=args.seed + start)
                obs = torch.from_numpy(features)
                end = min(start + args.updates_per_scenario, args.updates)
                for update in range(start + 1, end + 1):
                    started = perf_counter()
                    obs, reward, loss = update_ppo(env, agent, optimizer, obs, args.rollout)
                    seconds = round(perf_counter() - started, 3)
                    writer.writerow([update, scenario, update * args.rollout, reward, loss, seconds])
                    stream.flush()
                    print(f"{update}/{args.updates} {scenario}: reward={reward:.7f} ({seconds:.1f}s)", flush=True)
                save_actor(directory, agent, obs, args, params, end)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("residual", "pure"), default="residual")
    parser.add_argument("--params", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenarios", nargs="+", default=TRAIN)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--updates", type=int, default=68)
    parser.add_argument("--updates-per-scenario", type=int, default=34)
    parser.add_argument("--rollout", type=int, default=256)
    parser.add_argument("--delta-scale", type=float, choices=(0.5, 1.0, 2.0, 4.0), default=2.0)
    args = parser.parse_args()
    if min(args.updates, args.updates_per_scenario, args.rollout) < 1:
        parser.error("Updates and rollout length must be positive.")
    if args.mode == "residual" and args.params is None:
        parser.error("Pass --params with the Optuna result for residual training.")
    train(args)


if __name__ == "__main__":
    main()
