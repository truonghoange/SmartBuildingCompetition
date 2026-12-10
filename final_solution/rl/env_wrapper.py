"""Gymnasium Wrapper kết nối `HierarchicalRLPhysicsV10` với vòng lặp PPO (PHẦN 2 — HOÀNG)."""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from .hierarchical_wrapper import HierarchicalRLPhysicsV10, PACKED_DIM


class RLV10EnvWrapper(gym.Wrapper):
    """Đưa ra quan sát DeepSets 12-D (+ group_id, is_ahu) và mặt nạ hành động hợp lệ theo từng bước."""

    def __init__(
        self,
        env: gym.Env,
        controller: HierarchicalRLPhysicsV10,
        *,
        reward_scale: float = 100.0,
    ):
        super().__init__(env)
        self.controller = controller
        self.reward_scale = float(reward_scale)
        n_rows = controller.n_rl_rows
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(n_rows, PACKED_DIM), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            -1.0, 1.0, shape=(n_rows, 2), dtype=np.float32
        )
        self.current_action_mask = np.zeros((n_rows, 2), dtype=bool)
        self._ready = False

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        raw_obs, info = self.env.reset(seed=seed, options=options)
        self.controller.reset()
        feats, mask = self.controller.prepare_step(raw_obs)
        self.current_action_mask = mask
        self._ready = True
        return feats, info

    def step(self, residual: np.ndarray | None):
        if not self._ready:
            raise gym.error.ResetNeeded("Call reset() before step()")
        action = self.controller.apply_residual(residual)
        raw_obs, reward, terminated, truncated, info = self.env.step(action)
        official_reward = float(reward)
        scaled_reward = official_reward * self.reward_scale

        if terminated or truncated:
            self._ready = False
            feats = np.zeros(self.observation_space.shape, dtype=np.float32)
            mask = np.zeros(self.action_space.shape, dtype=bool)
        else:
            feats, mask = self.controller.prepare_step(raw_obs)

        self.current_action_mask = mask
        info = {
            **info,
            "official_reward": official_reward,
            "residual_diagnostics": dict(self.controller.last_step_diagnostics),
        }
        return feats, scaled_reward, terminated, truncated, info
