"""Extend the per-zone PPO actor with a shared head for each AHU."""

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn.functional import one_hot

from .ahu_inference import AHULayout
from .numpy_actor import numpy_actor_artifact
from .per_zone_actor_critic import PerZoneActorCritic
from .wrapper import ResidualEnvWrapper


class AHUResidualEnvWrapper(ResidualEnvWrapper):
    def __init__(self, env, base_controller, metadata, *, delta_scale, ahu_scale):
        super().__init__(env, base_controller, metadata, delta_scale=delta_scale)
        if not np.isfinite(ahu_scale) or not 0.0 <= ahu_scale <= 0.2:
            raise ValueError("AHU residual scale must be between 0 and 0.2")
        self.layout = AHULayout(metadata, base_controller)
        original = self.layout.indices[:self.layout.n_zones]
        if not np.array_equal(original[original >= 0], self._action_indices):
            raise ValueError("VAV layout differs from the E2a wrapper")
        self._available = self.layout.indices >= 0
        self._action_indices = self.layout.indices[self._available]
        ahu_rows = self.layout.features[:, 2, None] > 0
        scales = np.where(ahu_rows, ahu_scale, delta_scale)
        self._scales = np.broadcast_to(scales, self._available.shape)[self._available]
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=self._available.shape, dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=self.layout.features.shape, dtype=np.float32)

    def _residual_offsets(self, residual):
        return self._scales * residual[self._available].astype(np.float64)

    def reset(self, **kwargs):
        features, info = super().reset(**kwargs)
        return self.layout.expand(features), info

    def step(self, residual):
        features, reward, terminated, truncated, info = super().step(residual)
        return self.layout.expand(features), reward, terminated, truncated, info


class AHUActorCritic(PerZoneActorCritic):
    def __init__(self, hidden_size=64):
        super().__init__(hidden_size)
        self.ahu_actor = nn.Linear(2 * hidden_size, 2)
        self.ahu_log_std = nn.Parameter(torch.full((2,), -2.0))
        nn.init.zeros_(self.ahu_actor.weight)
        nn.init.zeros_(self.ahu_actor.bias)

    def forward(self, features, zone_mask=None):
        if zone_mask is None:
            zone_mask = torch.ones_like(features[..., 0], dtype=torch.bool)
        zones = zone_mask & (features[..., 2] == 0)
        groups = features[..., 1].long()
        encoded = self.zone_encoder((features[..., :1] - self.temperature_mean) / self.temperature_std)
        members = one_hot(groups).transpose(1, 2).bool() & zones.unsqueeze(1)
        counts = members.sum(dim=2, keepdim=True)
        means_by_group = members.to(encoded.dtype) @ encoded / counts.clamp_min(1)
        maxima = encoded.unsqueeze(1).masked_fill(~members.unsqueeze(-1), -1.0).amax(dim=2)
        maxima = maxima.masked_fill(counts == 0, 0.0)
        ahu_means = self.ahu_actor(torch.cat((means_by_group, maxima), dim=-1))
        ahu_means = ahu_means.masked_fill(counts == 0, 0.0)
        ahu_means = ahu_means.gather(1, groups.unsqueeze(-1).expand(-1, -1, 2))
        means = torch.where(zones.unsqueeze(-1), self.actor(encoded), ahu_means)
        means = means.masked_fill(~zone_mask.unsqueeze(-1), 0.0)
        log_std = torch.where(zones.unsqueeze(-1), self.log_std, self.ahu_log_std)
        std = log_std.clamp(-5.0, 1.0).exp()
        critic_pool = encoded.masked_fill(~zones.unsqueeze(-1), 0.0).sum(dim=1)
        critic_pool = critic_pool / zones.sum(dim=1, keepdim=True).clamp_min(1)
        return Normal(means, std), self.critic(critic_pool).squeeze(-1)

    def artifact(self):
        return {"version": 2, "vav": numpy_actor_artifact(self),
                "ahu_weight": self.ahu_actor.weight.detach().cpu().tolist(),
                "ahu_bias": self.ahu_actor.bias.detach().cpu().tolist()}
