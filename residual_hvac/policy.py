"""Shared feature extraction and action composition for training and inference."""

import numpy as np

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy


ZONE_ACTION_FIELDS = (
    "supply_air_damper_percentage_command",
    "reheat_valve_percentage_command",
)

BASE_DEFAULTS = {
    "kp": 0.5,
    "ki": 0.02,
    "kd": 0.1,
    "zone_damper_full_k": 2.0,
    "reheat_full_k": 2.0,
    "reset_full_k": 4.0,
}


class BaseOptunaController(PIDWaterResetPolicy):
    """The starter-kit PID and water reset with tunable physical gains."""

    def __init__(self, metadata, action_spec, params=None):
        params = {**BASE_DEFAULTS, **(params or {})}
        self.REHEAT_FULL_K = params.pop("reheat_full_k")
        self.RESET_FULL_K = params.pop("reset_full_k")
        super().__init__(metadata, action_spec, **params)


class ZoneFeatures:
    TEMPERATURE_FIELDS = (
        "zone_air_temperature_sensor",
        "zone_air_heating_temperature_setpoint_sensor",
        "zone_air_cooling_temperature_setpoint_sensor",
    )
    GLOBAL_FIELDS = (
        "comfort_mode_now", "comfort_mode_soon",
        "hod_sin_000", "hod_cos_000", "dow_sin_000", "dow_cos_000",
    )
    feature_names = (
        "heating_gap", "cooling_gap", "damper_position", "reheat_position",
        "outdoor_temperature", "ahu_run", "base_damper", "base_reheat",
        *GLOBAL_FIELDS,
    )

    def __init__(self, metadata):
        fields = {name: i for i, name in enumerate(metadata["observation_field_names"])}
        zone_actions = metadata["zone_action_indices"]
        self.zone_ids = tuple(sorted(zone_actions))
        if not self.zone_ids:
            raise ValueError("Metadata has no zone actuators.")

        self.action_indices = np.array([
            [zone_actions[zone][field] for field in ZONE_ACTION_FIELDS]
            for zone in self.zone_ids
        ])
        self.temperature_indices = np.array([
            [fields[f"{zone}_{field}"] for field in self.TEMPERATURE_FIELDS]
            for zone in self.zone_ids
        ])
        norms = metadata["observation_normalization_metadata"]
        stats = [norms.get(field, {}) for field in self.TEMPERATURE_FIELDS]
        self.temperature_means = np.array(
            [stat.get("sample_mean", 0.0) for stat in stats], dtype=np.float32
        )
        self.temperature_stds = np.array(
            [stat.get("sample_std", 1.0) for stat in stats], dtype=np.float32
        )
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

    def encode(self, obs, base_action=None):
        temperatures = obs[self.temperature_indices]
        temperatures = temperatures * self.temperature_stds + self.temperature_means
        zone, heating, cooling = temperatures.T
        gaps = np.column_stack(((heating - zone) / 5.0, (zone - cooling) / 5.0))
        schedule = np.broadcast_to(
            obs[self.global_indices], (len(self.zone_ids), len(self.GLOBAL_FIELDS))
        )
        features = [gaps, obs[self.position_indices], obs[self.ahu_indices]]
        if base_action is not None:
            features.append(base_action["continuous_action"][self.action_indices])
        features.append(schedule)
        return np.concatenate(features, axis=1).astype(np.float32, copy=False)

    def compose(self, base, residual, scale):
        residual = np.asarray(residual, dtype=np.float32)
        if residual.shape != self.action_indices.shape:
            raise ValueError(f"Invalid residual shape {residual.shape}.")
        if not np.isfinite(residual).all() or (np.abs(residual) > 1.0).any():
            raise ValueError("Residual actions must be finite and in [-1, 1].")
        continuous = base["continuous_action"].copy()
        idx = self.action_indices
        continuous[idx] = np.clip(continuous[idx] + scale * residual, -1.0, 1.0)
        return {
            "continuous_action": continuous,
            "discrete_action": base["discrete_action"].copy(),
        }


class ResidualEnv:
    def __init__(self, env, metadata, params, delta_scale):
        if not np.isfinite(delta_scale) or delta_scale < 0:
            raise ValueError("delta_scale must be finite and nonnegative.")
        self.env = env
        self.metadata = metadata
        self.params = params
        self.delta_scale = delta_scale
        self.features = ZoneFeatures(metadata)
        self.base_action = None

    def _encode(self, obs):
        self.base_action = self.controller.get_action(obs)
        return self.features.encode(obs, self.base_action)

    def reset(self, *, seed=None):
        obs, info = self.env.reset(seed=seed)
        self.controller = BaseOptunaController(self.metadata, self.env.action_spec(), self.params)
        return self._encode(obs), info

    def step(self, residual):
        if self.base_action is None:
            raise RuntimeError("Reset the environment before stepping.")
        action = self.features.compose(self.base_action, residual, self.delta_scale)
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated:
            features = self.features.encode(obs, self.base_action)
        else:
            features = self._encode(obs)
        if terminated or truncated:
            self.base_action = None
        return features, reward, terminated, truncated, info


class NumpyActor:
    """Deterministic inference for the three Linear layers trained by PPO."""

    def __init__(self, layers):
        self.layers = [
            (np.asarray(weight, dtype=np.float32), np.asarray(bias, dtype=np.float32))
            for weight, bias in layers
        ]

    def __call__(self, features):
        return np.tanh(self.logits(features))

    def logits(self, features):
        for weight, bias in self.layers[:-1]:
            features = np.tanh(features @ weight.T + bias)
        weight, bias = self.layers[-1]
        return features @ weight.T + bias


class ResidualPolicy:
    def __init__(self, metadata, action_spec, params, delta_scale, actor):
        self.controller = BaseOptunaController(metadata, action_spec, params)
        self.features = ZoneFeatures(metadata)
        self.delta_scale = delta_scale
        self.actor = actor

    def get_action(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        base = self.controller.get_action(obs)
        features = self.features.encode(obs, base)
        return self.features.compose(base, self.actor(features), self.delta_scale)
