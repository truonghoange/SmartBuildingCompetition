"""Shared actor per zone and a critic with masked mean pooling."""

import math

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn.functional import softplus


class PerZoneActorCritic(nn.Module):
    """Map (batch, zones, 1) Kelvin features to two residuals per zone."""

    temperature_mean = 295.0
    temperature_std = 5.0

    def __init__(self, hidden_size=64):
        super().__init__()
        self.zone_encoder = nn.Sequential(
            nn.Linear(1, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_size, 2)
        self.critic = nn.Linear(hidden_size, 1)
        self.log_std = nn.Parameter(torch.full((2,), -1.0))
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)

    def forward(self, features, zone_mask=None):
        if zone_mask is None:
            zone_mask = torch.ones_like(features[..., 0], dtype=torch.bool)
        mask = zone_mask.unsqueeze(-1)
        normalized = ((features - self.temperature_mean) / self.temperature_std).masked_fill(~mask, 0.0)
        encoded = self.zone_encoder(normalized)
        means = self.actor(encoded).masked_fill(~mask, 0.0)
        pooled = encoded.masked_fill(~mask, 0.0).sum(dim=-2) / mask.sum(dim=-2).clamp_min(1)
        value = self.critic(pooled).squeeze(-1)
        std = self.log_std.clamp(-5.0, 1.0).exp().expand_as(means)
        return Normal(means, std), value


def squashed_log_prob(distribution, raw_actions, action_mask):
    """Sum the log density of tanh(raw_actions) over available channels."""
    log_jacobian = 2.0 * (math.log(2.0) - raw_actions - softplus(-2.0 * raw_actions))
    per_channel = distribution.log_prob(raw_actions) - log_jacobian
    return per_channel.masked_fill(~action_mask, 0.0).sum(dim=(-2, -1))
