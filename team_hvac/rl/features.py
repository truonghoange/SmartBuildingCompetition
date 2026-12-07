import numpy as np


class ZoneFeatureExtractor:
    def __init__(self, building_meta_data):
        self.zone_indices = np.asarray(
            building_meta_data["zone_temp_indices"], dtype=np.intp
        )
        stats = building_meta_data["observation_normalization_metadata"][
            "zone_air_temperature_sensor"
        ]
        self.mean = stats["sample_mean"]
        self.std = stats["sample_std"]

    def extract(self, obs):
        normalized_temps = obs[self.zone_indices]
        temp_kelvin = normalized_temps * self.std + self.mean
        return temp_kelvin.reshape(-1, 1)