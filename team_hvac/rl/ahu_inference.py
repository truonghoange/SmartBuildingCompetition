"""NumPy AHU layout, grouped actor inference and residual action composition."""

import json
from pathlib import Path

import numpy as np

from .features import ZoneFeatureExtractor
from .numpy_actor import NumpyInferenceActor


class AHULayout:
    def __init__(self, metadata, controller):
        self.extractor = ZoneFeatureExtractor(metadata)
        feature_rows = {obs_index: row for row, obs_index in enumerate(self.extractor.zone_indices)}
        n_zones = len(feature_rows)
        n_ahus = len(controller.ahu_controllers)
        self.indices = np.full((n_zones + n_ahus, 2), -1, dtype=np.intp)
        self.features = np.zeros((n_zones + n_ahus, 3), dtype=np.float32)
        self.features[:n_zones, 1] = -1
        self.features[n_zones:, 2] = 1  # AHU rows
        for group, ahu in enumerate(controller.ahu_controllers):
            self.features[n_zones + group, 1] = group
            for column, key in enumerate(("temp_idx", "pressure_idx")):
                if ahu[key] is not None:
                    self.indices[n_zones + group, column] = ahu[key]
            if not ahu["zones"]:
                self.indices[n_zones + group] = -1
            for _, obs_index, actions in ahu["zones"]:
                row = feature_rows[obs_index]
                if self.features[row, 1] >= 0:
                    raise ValueError("A room is assigned to multiple AHUs")
                self.features[row, 1] = group
                self.indices[row] = [actions.get("supply_air_damper_percentage_command", -1),
                                     actions.get("reheat_valve_percentage_command", -1)]
        if n_ahus < 1 or np.any(self.features[:n_zones, 1] < 0):
            raise ValueError("Every observed room must belong to an AHU")
        active = self.indices[self.indices >= 0]
        if len(active) != len(set(active)):
            raise ValueError("Residual action indices must be unique")
        self.n_zones = n_zones

    def expand(self, zone_features):
        output = self.features.copy()
        output[:self.n_zones, 0] = zone_features[:, 0]
        return output

    def extract(self, raw_obs):
        return self.expand(self.extractor.extract(raw_obs))

    def apply(self, base, residual, vav_scale, ahu_scale):
        if residual.shape == self.indices.shape:
            indices = self.indices
            scales = np.where(self.features[:, 2, None] > 0, ahu_scale, vav_scale)
        elif residual.shape == self.indices[:self.n_zones].shape:
            indices = self.indices[:self.n_zones]
            scales = vav_scale
        else:
            raise ValueError("Unexpected residual shape")
        available = indices >= 0
        offsets = (residual.astype(np.float64) * scales)[available]
        if not np.any(offsets):
            return base
        active = indices[available]
        action = base["continuous_action"].copy()
        action[active] = np.clip(action[active] + offsets, -1.0, 1.0)
        return {**base, "continuous_action": action}


class NumpyAHUActor:
    def __init__(self, artifact):
        if artifact["version"] != 2:
            raise ValueError("Expected AHU actor version 2")
        self.zone_actor = NumpyInferenceActor(artifact["vav"])
        self.weight = np.asarray(artifact["ahu_weight"], dtype=np.float32)
        self.bias = np.asarray(artifact["ahu_bias"], dtype=np.float32)
        hidden = self.zone_actor.layers[-1][0].shape[1]
        if self.weight.shape != (2, hidden * 2) or self.bias.shape != (2,):
            raise ValueError("Incompatible AHU actor shape")
        if not (np.isfinite(self.weight).all() and np.isfinite(self.bias).all()):
            raise ValueError("Non-finite AHU actor weights")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def __call__(self, features):
        zones = features[:, 2] == 0
        groups = features[:, 1].astype(np.intp)
        encoded = self.zone_actor.encode(features[zones, :1])
        weight, bias = self.zone_actor.layers[-1]
        result = np.zeros((len(features), 2), dtype=np.float32)
        result[zones] = np.tanh(encoded @ weight.T + bias)
        for row in np.flatnonzero(~zones):
            rooms = encoded[groups[zones] == groups[row]]
            if rooms.size:
                pooled = np.concatenate((rooms.mean(axis=0), rooms.max(axis=0)))
                result[row] = np.tanh(self.weight @ pooled + self.bias)
        return result
