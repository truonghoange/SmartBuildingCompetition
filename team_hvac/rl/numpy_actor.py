"""Deterministic residual inference with NumPy and a JSON actor."""

import json
from pathlib import Path

import numpy as np


class NumpyInferenceActor:
    """Map a building's Kelvin features to tanh of the Gaussian means."""

    def __init__(self, artifact):
        if artifact["version"] != 1:
            raise ValueError("Unsupported NumPy actor format")
        self.temperature_mean = np.float32(artifact["temperature_mean"])
        self.temperature_std = np.float32(artifact["temperature_std"])
        conditions = np.isfinite([self.temperature_mean, self.temperature_std])
        if not conditions.all() or self.temperature_std <= 0:
            raise ValueError("Invalid actor temperature normalization")

        self.layers = []
        input_size = 1
        for layer in artifact["layers"]:
            weight = np.asarray(layer["weight"], dtype=np.float32)
            bias = np.asarray(layer["bias"], dtype=np.float32)
            if weight.ndim != 2 or weight.shape[1] != input_size or bias.shape != (weight.shape[0],):
                raise ValueError("Incompatible NumPy actor layer shape")
            if not np.isfinite(weight).all() or not np.isfinite(bias).all():
                raise ValueError("NumPy actor weights must be finite")
            self.layers.append((weight, bias))
            input_size = weight.shape[0]
        if len(self.layers) != 3 or input_size != 2:
            raise ValueError("Expected two hidden layers and two residual outputs")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def __call__(self, features):
        return np.tanh(self.encode(features) @ self.layers[-1][0].T + self.layers[-1][1])

    def encode(self, features):
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != 1:
            raise ValueError("Expected Kelvin features with shape (zones, 1)")
        x = (features - self.temperature_mean) / self.temperature_std
        for weight, bias in self.layers[:-1]:
            x = np.tanh(x @ weight.T + bias)
        return x


def numpy_actor_artifact(model):
    layers = (model.zone_encoder[0], model.zone_encoder[2], model.actor)
    return {
        "version": 1,
        "temperature_mean": model.temperature_mean,
        "temperature_std": model.temperature_std,
        "layers": [
            {
                "weight": layer.weight.detach().cpu().tolist(),
                "bias": layer.bias.detach().cpu().tolist(),
            }
            for layer in layers
        ],
    }


def export_numpy_actor(model, path):
    """Write only the shared encoder, actor head and feature normalization."""
    Path(path).write_text(json.dumps(numpy_actor_artifact(model), allow_nan=False) + "\n", encoding="utf-8")
