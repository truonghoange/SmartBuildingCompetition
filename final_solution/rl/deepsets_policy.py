"""Mạng DeepSets Bất biến Thứ tự Phòng (`ContextAHUActorCritic`) cho Tầng RL (PHẦN 2 — HOÀNG).

Đặc điểm kiến trúc:
  - Input 12 chiều chuẩn hóa không thứ nguyên cho mỗi phòng -> mã hóa qua `zone_encoder` chia sẻ.
  - Đầu Zone (`zone_actor`): `Linear(64 -> 2)` = `130` tham số (`64×2 + 2`).
  - Đầu AHU (`ahu_actor`): gộp đặc trưng các phòng cùng AHU bằng `[mean_pool, max_pool]`
    (`Linear(128 -> 2)` = `258` tham số). Tổng 2 đầu policy = `388` tham số (được ES tinh chỉnh ở Stage 2).
  - Zero-initialized heads: tại bước khởi tạo `update 0`, đầu ra = 0 -> trùng khớp 100% với `v10.1`.
  - Tách riêng `critic_encoder` để gradient của hàm giá trị không làm nhiễu `zone_encoder`.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn.functional import one_hot, softplus

FEATURE_DIM = 12


def _ortho_init(layer: nn.Linear, gain: float) -> None:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)


class ContextAHUActorCritic(nn.Module):
    """DeepSets Actor-Critic bất biến hoán vị phòng & nhóm AHU."""

    def __init__(
        self,
        feature_dim: int = FEATURE_DIM,
        hidden_size: int = 64,
        zone_init_log_std: float = -1.8,
        ahu_init_log_std: float = -1.2,
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.hidden_size = int(hidden_size)
        self.zone_encoder = nn.Sequential(
            nn.Linear(self.feature_dim, self.hidden_size),
            nn.Tanh(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh(),
        )
        _ortho_init(self.zone_encoder[0], math.sqrt(2.0))
        _ortho_init(self.zone_encoder[2], math.sqrt(2.0))

        self.zone_actor = nn.Linear(self.hidden_size, 2)
        self.ahu_actor = nn.Linear(2 * self.hidden_size, 2)
        nn.init.zeros_(self.zone_actor.weight)
        nn.init.zeros_(self.zone_actor.bias)
        nn.init.zeros_(self.ahu_actor.weight)
        nn.init.zeros_(self.ahu_actor.bias)

        self.zone_log_std = nn.Parameter(torch.full((2,), float(zone_init_log_std)))
        self.ahu_log_std = nn.Parameter(torch.full((2,), float(ahu_init_log_std)))

        # Tách riêng Critic Encoder để tránh gradient hàm giá trị lớn làm sụp Actor
        self.critic_encoder = nn.Sequential(
            nn.Linear(self.feature_dim, self.hidden_size),
            nn.Tanh(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh(),
        )
        _ortho_init(self.critic_encoder[0], math.sqrt(2.0))
        _ortho_init(self.critic_encoder[2], math.sqrt(2.0))

        self.critic = nn.Sequential(
            nn.Linear(2 * self.hidden_size, self.hidden_size),
            nn.Tanh(),
            nn.Linear(self.hidden_size, 1),
        )
        _ortho_init(self.critic[0], math.sqrt(2.0))
        _ortho_init(self.critic[2], 1.0)

    def actor_parameters(self):
        return (
            list(self.zone_encoder.parameters())
            + list(self.zone_actor.parameters())
            + list(self.ahu_actor.parameters())
            + [self.zone_log_std, self.ahu_log_std]
        )

    def critic_parameters(self):
        return list(self.critic_encoder.parameters()) + list(self.critic.parameters())

    def forward(
        self, features: torch.Tensor, zone_mask: torch.Tensor | None = None
    ) -> tuple[Normal, torch.Tensor]:
        if zone_mask is None:
            zone_mask = torch.ones_like(features[..., 0], dtype=torch.bool)
        is_ahu = features[..., self.feature_dim + 1] > 0.5
        zones = zone_mask & (~is_ahu)
        groups = features[..., self.feature_dim].long().clamp_min(0)
        x = features[..., : self.feature_dim]
        x = x.masked_fill(~zones.unsqueeze(-1), 0.0)
        encoded = self.zone_encoder(x)

        # Gộp DeepSets [Mean, Max] theo từng nhóm AHU -> bất biến thứ tự phòng
        num_groups = int(groups.max().item()) + 1 if groups.numel() > 0 else 1
        members = one_hot(groups, num_classes=num_groups).transpose(1, 2).bool() & zones.unsqueeze(1)
        counts = members.sum(dim=2, keepdim=True)
        means_by_group = (members.to(encoded.dtype) @ encoded) / counts.clamp_min(1)
        maxima = encoded.unsqueeze(1).masked_fill(~members.unsqueeze(-1), -1e9).amax(dim=2)
        maxima = maxima.masked_fill(counts == 0, 0.0)

        ahu_pooled = torch.cat((means_by_group, maxima), dim=-1)
        ahu_out = self.ahu_actor(ahu_pooled).masked_fill(counts == 0, 0.0)
        ahu_means = ahu_out.gather(1, groups.unsqueeze(-1).expand(-1, -1, 2))

        zone_means = self.zone_actor(encoded)
        means = torch.where(zones.unsqueeze(-1), zone_means, ahu_means)
        means = means.masked_fill(~zone_mask.unsqueeze(-1), 0.0)

        log_std = torch.where(zones.unsqueeze(-1), self.zone_log_std, self.ahu_log_std)
        std = log_std.clamp(-5.0, 0.5).exp()

        # Critic toàn cục dùng DeepSets [Mean, Max] trên toàn bộ các phòng đang hoạt động
        c_enc = self.critic_encoder(x)
        z_counts = zones.sum(dim=1, keepdim=True).clamp_min(1)
        g_mean = c_enc.masked_fill(~zones.unsqueeze(-1), 0.0).sum(dim=1) / z_counts
        g_max = c_enc.masked_fill(~zones.unsqueeze(-1), -1e9).amax(dim=1)
        g_max = g_max.masked_fill(zones.sum(dim=1, keepdim=True) == 0, 0.0)
        value = self.critic(torch.cat((g_mean, g_max), dim=-1)).squeeze(-1)
        return Normal(means, std), value

    def artifact(self, *, mode: str, controller_cfg: dict[str, Any], meta: dict[str, Any] | None = None) -> dict[str, Any]:
        """Xuất trọng số Actor sang JSON thuần để suy luận trên Kaggle không cần PyTorch."""
        return {
            "version": 3,
            "mode": str(mode),
            "feature_dim": self.feature_dim,
            "hidden_size": self.hidden_size,
            "controller_cfg": dict(controller_cfg),
            "meta": dict(meta or {}),
            "encoder": [
                {
                    "weight": self.zone_encoder[0].weight.detach().cpu().tolist(),
                    "bias": self.zone_encoder[0].bias.detach().cpu().tolist(),
                },
                {
                    "weight": self.zone_encoder[2].weight.detach().cpu().tolist(),
                    "bias": self.zone_encoder[2].bias.detach().cpu().tolist(),
                },
            ],
            "zone_actor": {
                "weight": self.zone_actor.weight.detach().cpu().tolist(),
                "bias": self.zone_actor.bias.detach().cpu().tolist(),
            },
            "ahu_actor": {
                "weight": self.ahu_actor.weight.detach().cpu().tolist(),
                "bias": self.ahu_actor.bias.detach().cpu().tolist(),
            },
        }


def squashed_log_prob_channels(
    distribution: Normal, raw_actions: torch.Tensor, action_mask: torch.Tensor
) -> torch.Tensor:
    """Mật độ log của phân phối Normal đã nén qua hàm `tanh` (hiệu chỉnh Jacobian)."""
    log_jacobian = 2.0 * (math.log(2.0) - raw_actions - softplus(-2.0 * raw_actions))
    per_channel = distribution.log_prob(raw_actions) - log_jacobian
    return per_channel.masked_fill(~action_mask, 0.0)


def reduce_policy_terms(
    per_channel_log_ratio: torch.Tensor,
    per_channel_entropy: torch.Tensor,
    action_mask: torch.Tensor,
    is_ahu_row: torch.Tensor,
    reduction: str = "balanced",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chuẩn hóa tỷ số log-prob khi tòa nhà có số phòng khác nhau (39 vs 85 phòng).

    Chế độ `"balanced"` cân bằng trọng số 50% cho trung bình kênh Zone và 50% cho trung bình
    kênh AHU để đầu AHU không bị lấn át bởi số lượng phòng gấp 10 lần.
    """
    joint_log_ratio = per_channel_log_ratio.masked_fill(~action_mask, 0.0).sum(dim=(-2, -1))
    ent_masked = per_channel_entropy.masked_fill(~action_mask, 0.0)
    total_active = action_mask.sum(dim=(-2, -1))

    if reduction == "sum":
        return joint_log_ratio, joint_log_ratio, ent_masked.sum(dim=(-2, -1))
    if reduction == "mean":
        denom = total_active.clamp_min(1).to(joint_log_ratio.dtype)
        return joint_log_ratio / denom, joint_log_ratio, ent_masked.sum(dim=(-2, -1)) / denom
    if reduction == "balanced":
        ahu_mask = action_mask & is_ahu_row.unsqueeze(-1)
        zone_mask = action_mask & (~is_ahu_row.unsqueeze(-1))
        n_z = zone_mask.sum(dim=(-2, -1))
        n_a = ahu_mask.sum(dim=(-2, -1))
        lr_z = per_channel_log_ratio.masked_fill(~zone_mask, 0.0).sum(dim=(-2, -1)) / n_z.clamp_min(1)
        lr_a = per_channel_log_ratio.masked_fill(~ahu_mask, 0.0).sum(dim=(-2, -1)) / n_a.clamp_min(1)
        ent_z = ent_masked.masked_fill(~zone_mask, 0.0).sum(dim=(-2, -1)) / n_z.clamp_min(1)
        ent_a = ent_masked.masked_fill(~ahu_mask, 0.0).sum(dim=(-2, -1)) / n_a.clamp_min(1)
        has_z = n_z > 0
        has_a = n_a > 0
        both = has_z & has_a
        lr = torch.where(both, 0.5 * (lr_z + lr_a), torch.where(has_a, lr_a, torch.where(has_z, lr_z, torch.zeros_like(lr_z))))
        ent = torch.where(both, 0.5 * (ent_z + ent_a), torch.where(has_a, ent_a, torch.where(has_z, ent_z, torch.zeros_like(ent_z))))
        return lr, joint_log_ratio, ent
    raise ValueError(f"Unknown log ratio reduction: {reduction}")
