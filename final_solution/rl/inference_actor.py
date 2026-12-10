"""Suy luận thuần NumPy offline + Cổng điều chỉnh biên theo thời tiết `mild_weather_margin` (PHẦN 2 — HOÀNG).

Không cần PyTorch khi chạy nộp bài Kaggle (Internet OFF).
Chứa đúng 2 lớp:
  - `NumpyContextAHUActor`: Suy luận DeepSets thuần NumPy (`ppo18` = 0.00918, `ES` = 0.00917).
  - `NumpyContextAHUActorWeather`: Cộng thêm cổng co biên vùng 5 dòng theo nhiệt độ ngoài trời
    (`<= 5°C: 0.22 K -> >= 9°C: 0.14 K`, `factor = 0.14/0.22`) -> đạt kỷ lục **`0.00916` (`59570854`)**.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parents[1] / "weights" / "ppo18_es_weather.json"


class NumpyContextAHUActor:
    """Bộ suy luận xác định (deterministic) thuần NumPy cho ContextAHUActorCritic."""

    def __init__(self, artifact: dict[str, Any]):
        if artifact.get("version") != 3:
            raise ValueError(f"Expected ContextAHUActor version 3, got {artifact.get('version')}")
        self.artifact = artifact
        self.mode = str(artifact["mode"])
        self.feature_dim = int(artifact["feature_dim"])
        self.hidden_size = int(artifact["hidden_size"])
        self.controller_cfg = dict(artifact.get("controller_cfg", {}))
        self.enc_layers = [
            (
                np.asarray(layer["weight"], dtype=np.float32),
                np.asarray(layer["bias"], dtype=np.float32),
            )
            for layer in artifact["encoder"]
        ]
        self.z_w = np.asarray(artifact["zone_actor"]["weight"], dtype=np.float32)
        self.z_b = np.asarray(artifact["zone_actor"]["bias"], dtype=np.float32)
        self.a_w = np.asarray(artifact["ahu_actor"]["weight"], dtype=np.float32)
        self.a_b = np.asarray(artifact["ahu_actor"]["bias"], dtype=np.float32)

        for arr in (self.z_w, self.z_b, self.a_w, self.a_b) + tuple(x for pair in self.enc_layers for x in pair):
            if not np.isfinite(arr).all():
                raise ValueError("Non-finite weights in NumpyContextAHUActor")

    @classmethod
    def load(cls, path: str | Path) -> "NumpyContextAHUActor":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.artifact, allow_nan=False) + "\n", encoding="utf-8")

    def _apply_zone_postprocess(self, out: np.ndarray, features: np.ndarray, zones: np.ndarray) -> None:
        """Hook cho lớp con xử lý hậu kỳ đầu ra Zone (mặc định không làm gì)."""
        return None

    def __call__(self, features: np.ndarray) -> np.ndarray:
        f = np.asarray(features, dtype=np.float32)
        is_ahu = f[:, self.feature_dim + 1] > 0.5
        zones = ~is_ahu
        groups = f[:, self.feature_dim].astype(np.intp)

        # 1. Mã hóa từng phòng bằng MLP 2 lớp Tanh dùng chung trọng số
        x = f[zones, : self.feature_dim]
        for w, b in self.enc_layers:
            x = np.tanh(x @ w.T + b)

        # 2. Tính dịch chuyển biên tiện nghi cho từng phòng
        out = np.zeros((len(f), 2), dtype=np.float32)
        out[zones] = np.tanh(x @ self.z_w.T + self.z_b)
        self._apply_zone_postprocess(out, f, zones)

        # 3. Gộp DeepSets [Mean, Max] các phòng thuộc từng AHU -> quyết định điều phối AHU
        z_groups = groups[zones]
        for row in np.flatnonzero(is_ahu):
            g = groups[row]
            rooms = x[z_groups == g]
            if rooms.size:
                pooled = np.concatenate((rooms.mean(axis=0), rooms.max(axis=0)))
                out[row] = np.tanh(self.a_w @ pooled + self.a_b)
        return out


class NumpyContextAHUActorWeather(NumpyContextAHUActor):
    """Phiên bản chính thức (0.00916): thêm cổng co biên vùng theo nhiệt độ ngoài trời.

    Ý nghĩa vật lý:
      - Ở thời tiết lạnh (<= 5°C / 278.15 K), giữ nguyên biên RL `0.22 K` để ES/PPO
        tận dụng quán tính nhiệt sưởi ấm và đón tải sáng hiệu quả.
      - Khi trời chuyển ấm/nóng (>= 9°C / 282.15 K), co tuyến tính biên dịch zone
        xuống `factor = 0.14 / 0.22 ≈ 0.6364` để khóa chặt phạt bậc hai vùng nóng
        (triệt tiêu tụt điểm ở Phoenix/Singapore).
    """

    def _apply_zone_postprocess(self, out: np.ndarray, features: np.ndarray, zones: np.ndarray) -> None:
        if self.artifact.get("mild_weather_margin") and np.any(zones):
            lower_factor = float(self.artifact["mild_weather_margin"]["factor"])
            oat_k = float(features[zones][0, 5]) * 20.0 + 295.0
            fraction = float(np.clip((oat_k - 278.15) / 4.0, 0.0, 1.0))
            out[zones] *= 1.0 + fraction * (lower_factor - 1.0)


def load_final_actor(weights_path: str | Path | None = None) -> NumpyContextAHUActorWeather:
    """Nạp actor chính thức đạt 0.00916 Public LB từ `final_solution/weights/`."""
    path = Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS_PATH
    return NumpyContextAHUActorWeather.load(path)
