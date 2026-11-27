"""Pure PPO control of VAVs, AHUs and the hot-water system for the ablation."""

import numpy as np

from residual_hvac.policy import ZoneFeatures
from smart_buildings.baselines.pid import PIDPolicy


PURE_FEATURE_NAMES = ZoneFeatures.feature_names[:6] + ZoneFeatures.GLOBAL_FIELDS
ZONE_OUTPUTS = 9


class PureActionLayout:
    """Route per-zone logits to VAVs and average the votes for shared equipment."""

    def __init__(self, metadata, features):
        self.n_cont = metadata["n_continuous_action"]
        self.n_disc = metadata["n_discrete_action"]
        zones = features.zone_ids
        zone_rows = {zone: i for i, zone in enumerate(zones)}
        flat_size = len(zones) * ZONE_OUTPUTS
        self.continuous_projection = np.zeros((flat_size, self.n_cont), dtype=np.float32)
        self.discrete_projection = np.zeros((flat_size, self.n_disc), dtype=np.float32)
        cont = self.continuous_projection.reshape(len(zones), ZONE_OUTPUTS, self.n_cont)
        disc = self.discrete_projection.reshape(len(zones), ZONE_OUTPUTS, self.n_disc)

        rows = np.arange(len(zones))
        cont[rows[:, None], (0, 1), features.action_indices] = 1.0
        assignments = metadata["ahu_zone_assignments"]
        ahus = sorted(assignments, key=PIDPolicy._numeric_suffix)
        for i, ahu in enumerate(ahus):
            members = [
                zone_rows[room.replace("room_", "VAV_", 1)]
                for room in assignments[ahu]
                if room.replace("room_", "VAV_", 1) in zone_rows
            ]
            pressure = metadata["pressure_indices"][i]
            temperature = metadata["temp_indices"][i]
            recirculation = metadata["recirculation_indices"][i]
            if members:
                weight = 1.0 / len(members)
                cont[members, 2, temperature] = weight
                cont[members, 3, pressure] = weight
                cont[members, 4, recirculation] = weight
                disc[members, 5, i] = weight
        cont[:, 6, metadata["water_indices"][0]] = 1.0 / len(zones)
        cont[:, 7, metadata["pressure_indices"][-1]] = 1.0 / len(zones)
        disc[:, 8, -1] = 1.0 / len(zones)
        if (self.continuous_projection.sum(axis=0) == 0.0).any():
            raise ValueError("Action metadata has continuous actuators with no zone votes.")
        if (self.discrete_projection.sum(axis=0) == 0.0).any():
            raise ValueError("Action metadata has discrete actuators with no zone votes.")

    def action(self, sample):
        return {
            "continuous_action": np.tanh(sample[:self.n_cont]).astype(np.float32, copy=False),
            "discrete_action": sample[self.n_cont:].astype(np.int32),
        }


class PureEnv:
    def __init__(self, env, metadata):
        self.env = env
        self.features = ZoneFeatures(metadata)
        self.layout = PureActionLayout(metadata, self.features)

    def reset(self, *, seed=None):
        obs, info = self.env.reset(seed=seed)
        return self.features.encode(obs), info

    def step(self, sample):
        obs, reward, terminated, truncated, info = self.env.step(self.layout.action(sample))
        return self.features.encode(obs), reward, terminated, truncated, info


class PurePolicy:
    def __init__(self, metadata, action_spec, actor):
        self.features = ZoneFeatures(metadata)
        self.layout = PureActionLayout(metadata, self.features)
        self.actor = actor

    def get_action(self, obs):
        features = self.features.encode(np.asarray(obs, dtype=np.float32))
        logits = self.actor.logits(features).ravel()
        sample = np.concatenate((
            logits @ self.layout.continuous_projection,
            logits @ self.layout.discrete_projection >= 0.0,
        ))
        return self.layout.action(sample)
