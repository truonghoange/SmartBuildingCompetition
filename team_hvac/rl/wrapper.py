"""Adapt the simulator to a per-zone residual action space."""

import gymnasium as gym
import numpy as np

from .features import ZoneFeatureExtractor


class ResidualEnvWrapper(gym.Wrapper):
    """Expose zone features and apply damper/reheat offsets to a base controller.

    Each row of the residual follows the same zone order as the observation.
    The first column controls the damper and the second controls reheat.
    Controllers can expose reset() to clear their state between episodes.
    """

    def __init__(self, env, base_controller, building_meta_data, *, delta_scale):
        super().__init__(env)
        if not np.isfinite(delta_scale) or delta_scale < 0:
            raise ValueError("delta_scale must be finite and nonnegative")

        self.base_controller = base_controller
        self.delta_scale = float(delta_scale)
        self._features = ZoneFeatureExtractor(building_meta_data)
        self._raw_obs = None

        zone_count = len(self._features.zone_indices)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(zone_count, 1), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            -1.0, 1.0, shape=(zone_count, 2), dtype=np.float32
        )

        fields = building_meta_data["observation_field_names"]
        zone_actions = building_meta_data["zone_action_indices"]
        action_indices = np.full(self.action_space.shape, -1, dtype=np.intp)
        for row, obs_index in enumerate(self._features.zone_indices):
            device = fields[obs_index].removesuffix("_zone_air_temperature_sensor")
            actions = zone_actions.get(device, {})
            action_indices[row, 0] = actions.get("supply_air_damper_percentage_command", -1)
            action_indices[row, 1] = actions.get("reheat_valve_percentage_command", -1)

        self._available = action_indices >= 0
        self._action_indices = action_indices[self._available]

    @property
    def available_actions(self):
        """Mask of controllable channels in the residual action space."""
        return self._available.copy()

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        reset_controller = getattr(self.base_controller, "reset", None)
        if callable(reset_controller):
            reset_controller()
        self._raw_obs = obs
        return self._features.extract(obs).astype(np.float32, copy=False), info

    def step(self, residual):
        if self._raw_obs is None:
            raise gym.error.ResetNeeded("Call reset() before taking a step")

        residual = np.asarray(residual, dtype=np.float32)
        if residual.shape != self.action_space.shape or not np.isfinite(residual).all():
            raise ValueError(f"Expected a finite residual with shape {self.action_space.shape}")

        base_action = self.base_controller.get_action(self._raw_obs)
        offsets = self._residual_offsets(residual)
        action = base_action
        attempted = int(np.count_nonzero(offsets))
        masked = 0
        total_action_diff = 0.0
        if attempted:
            continuous = np.array(base_action["continuous_action"], copy=True)
            indices = self._action_indices
            base_vav = continuous[indices]
            continuous[indices] = np.clip(base_vav + offsets, -1.0, 1.0)
            total_action_diff = float(np.abs(continuous[indices] - base_vav).sum())
            blocked = ((base_vav >= 1.0) & (offsets > 0)) | (
                (base_vav <= -1.0) & (offsets < 0)
            )
            masked = int(np.count_nonzero(blocked))
            action = {**base_action, "continuous_action": continuous}

        obs, reward, terminated, truncated, info = self.env.step(action)
        self._raw_obs = None if terminated or truncated else obs
        features = self._features.extract(obs).astype(np.float32, copy=False)
        info = {**info, "residual_diagnostics": {
            "available_channels": len(self._action_indices),
            "attempted_channels": attempted,
            "saturation_masked_channels": masked,
            "total_abs_action_diff": total_action_diff,
        }}
        return features, reward, terminated, truncated, info

    def _residual_offsets(self, residual):
        return self.delta_scale * residual[self._available].astype(np.float64)
