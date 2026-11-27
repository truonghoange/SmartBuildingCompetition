"""Core architecture locked in Cam_Nang_BTL_Smart_Buildings_Hoang_Chien_Chau.docx (Section 4.1 - 4.4)."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

ROOT = Path(__file__).resolve().parents[1]
STARTER_KIT = ROOT / "starter-kit"
SCENARIOS = STARTER_KIT / "smart_buildings" / "training_scenarios"
OUT_DIR = ROOT / "runs" / "cam_nang_v1"

os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".numba-cache"))
if str(STARTER_KIT) not in sys.path:
    sys.path.insert(0, str(STARTER_KIT))

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from smart_buildings.evaluate import (
    ZONE_ACTION_FIELDS,
    create_building_meta_data,
    load_hybrid_environment,
)

# Quy hoạch tập kịch bản không chồng lấn (Mục 3.1C & Bảng 2 Mục 5.3)
TRAIN_SCENARIOS = (
    ("building_train_1", "fairbanks_1"),  # 39 zones - Cực lạnh (Seen)
    ("building_train_2", "phoenix_6"),    # 85 zones - Nóng khô (Seen)
)

VAL_SCENARIOS = (
    ("building_train_8", "phoenix_4"),    # 30 zones - Nóng khô (Unseen chuẩn Cẩm nang)
    ("building_train_8", "fairbanks_8"),  # 30 zones - Cực lạnh (Unseen lạnh Cẩm nang)
    ("building_train_7", "denver_5"),     # 36 zones - Lạnh vừa (Unseen)
    ("building_train_7", "atlanta_8"),    # 36 zones - Ôn hòa/Ẩm (Unseen)
)

OPTUNA_PARAM_NAMES = (
    "REHEAT_FULL_K",
    "RESET_DEADBAND_K",
    "RESET_FULL_K",
    "RESET_INTEGRAL_GAIN",
    "RESET_INTEGRAL_DECAY",
)


@contextmanager
def scenario_context(building: str, weather: str):
    """Mở kịch bản an toàn với os.chdir(STARTER_KIT) và tắt ghi metrics ra đĩa."""
    directory = SCENARIOS / building / weather
    prev_cwd = Path.cwd()
    os.chdir(STARTER_KIT)
    try:
        env = load_hybrid_environment(directory / "config.gin")
        try:
            # Sửa triệt để cả metrics_path thật lẫn _metrics_path trong Cẩm nang
            env.metrics_path = None
            env._metrics_path = None
            env._occupancy_normalization_constant = 125.0
            meta = create_building_meta_data(env, directory)
            yield env, meta
        finally:
            env.close()
    finally:
        os.chdir(prev_cwd)


def open_scenario(building: str, weather: str):
    """Hàm mở trực tiếp theo đúng giao diện Code 1 Cẩm nang."""
    directory = SCENARIOS / building / weather
    os.chdir(STARTER_KIT)
    env = load_hybrid_environment(directory / "config.gin")
    env.metrics_path = None
    env._metrics_path = None
    env._occupancy_normalization_constant = 125.0
    return env, create_building_meta_data(env, directory)


def make_tuned_pid_factory(params_dict: dict[str, float] | None = None):
    """Tạo bộ điều khiển nền PIDWaterResetPolicy gắn 5 tham số Optuna của Chiến."""
    params_dict = dict(params_dict or {})

    def _factory(metadata, action_spec):
        policy = PIDWaterResetPolicy(building_meta_data=metadata, action_spec=action_spec)
        for k, v in params_dict.items():
            if hasattr(policy, k):
                setattr(policy, k, float(v))
        return policy

    return _factory


class ZeroBaseController:
    """Controller nền rỗng (không dùng PID) cho đối chứng Pure Per-Zone PPO (delta_scale=1.0).

    Giữ hệ thống cấp nguồn trung tâm (AHU/HWS) bật ở mức trung tính 0.0 để có gió/nước,
    còn toàn bộ van VAV từng phòng đặt ở 0.0 để mạng PPO tự điều khiển hoàn toàn trong [-1, 1].
    """

    def __init__(self, building_meta_data, action_spec):
        self.c_shape = action_spec["continuous_action"].shape
        self.d_shape = action_spec["discrete_action"].shape

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "continuous_action": np.zeros(self.c_shape, dtype=np.float32),
            "discrete_action": np.ones(self.d_shape, dtype=np.int32),
        }


class ZoneFeatures:
    """Trích xuất 14 đặc trưng chuẩn hóa cho từng phòng (Mục 1.3 & Code 1 Cẩm nang)."""

    TEMPERATURE = "zone_air_temperature_sensor"
    HEATING = "zone_air_heating_temperature_setpoint_sensor"
    COOLING = "zone_air_cooling_temperature_setpoint_sensor"
    GLOBAL_FIELDS = (
        "comfort_mode_now",
        "comfort_mode_soon",
        "hod_sin_000",
        "hod_cos_000",
        "dow_sin_000",
        "dow_cos_000",
    )
    FEATURE_NAMES = (
        "heating_gap",
        "cooling_gap",
        "damper_position",
        "reheat_position",
        "outdoor_temperature",
        "ahu_run",
        "base_damper",
        "base_reheat",
        *GLOBAL_FIELDS,
    )

    def __init__(self, metadata: dict[str, Any]):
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
            [fields[f"{zone}_{field}"] for field in (self.TEMPERATURE, self.HEATING, self.COOLING)]
            for zone in self.zone_ids
        ])
        normalizers = metadata["observation_normalization_metadata"]
        temp_stats = [
            normalizers.get(field, {"sample_mean": 0.0, "sample_std": 1.0})
            for field in (self.TEMPERATURE, self.HEATING, self.COOLING)
        ]
        self.temperature_means = np.array([s["sample_mean"] for s in temp_stats], dtype=np.float32)
        self.temperature_stds = np.array([s["sample_std"] for s in temp_stats], dtype=np.float32)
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

    def decode_temperatures_kelvin(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Trả về (T_zone, T_heating_sp, T_cooling_sp) theo Kelvin cho toàn bộ các zone."""
        temperatures = obs[self.temperature_indices] * self.temperature_stds + self.temperature_means
        zone, heating, cooling = temperatures.T
        return zone, heating, cooling

    def encode(self, obs: np.ndarray, base_action: dict[str, np.ndarray]) -> np.ndarray:
        zone, heating, cooling = self.decode_temperatures_kelvin(obs)
        gaps = np.column_stack(((heating - zone) / 5.0, (zone - cooling) / 5.0))
        schedule = np.broadcast_to(
            obs[self.global_indices], (len(self.zone_ids), len(self.GLOBAL_FIELDS))
        )
        return np.concatenate((
            gaps,
            obs[self.position_indices],
            obs[self.ahu_indices],
            base_action["continuous_action"][self.action_indices],
            schedule,
        ), axis=1).astype(np.float32, copy=False)


class ResidualEnv:
    """Wrapper môi trường hiệu chỉnh dư theo đúng Code 1 Cẩm nang."""

    def __init__(self, env, metadata, controller_factory=PIDWaterResetPolicy, delta_scale: float = 0.2):
        if not np.isfinite(delta_scale) or delta_scale < 0:
            raise ValueError("delta_scale must be finite and nonnegative.")
        self.env = env
        self.metadata = metadata
        self.action_spec = env.action_spec()
        self.controller_factory = controller_factory
        self.delta_scale = float(delta_scale)
        self.features = ZoneFeatures(metadata)
        self.residual_shape = self.features.action_indices.shape
        self._needs_reset = True
        self._last_obs = None
        self._base_action = None

    def _encode(self, obs: np.ndarray) -> np.ndarray:
        self._last_obs = obs
        self._base_action = self.controller.get_action(obs)
        return self.features.encode(obs, self._base_action)

    def reset(self, *, seed: int | None = None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.controller = self.controller_factory(self.metadata, self.action_spec)
        self._needs_reset = False
        return self._encode(obs), info

    def compose_action(self, residual: np.ndarray) -> dict[str, np.ndarray]:
        if self._needs_reset:
            raise RuntimeError("Call reset() before composing an action.")
        residual = np.asarray(residual, dtype=np.float32)
        if residual.shape != self.residual_shape:
            raise ValueError(f"Expected residual shape {self.residual_shape}, got {residual.shape}.")
        if not np.isfinite(residual).all() or np.any(np.abs(residual) > 1.0):
            raise ValueError("Residual actions must be finite and in [-1, 1].")
        indices = self.features.action_indices
        continuous = self._base_action["continuous_action"].copy()
        continuous[indices] = np.clip(continuous[indices] + self.delta_scale * residual, -1.0, 1.0)
        return {
            "continuous_action": continuous,
            "discrete_action": self._base_action["discrete_action"].copy(),
        }

    def step(self, residual: np.ndarray):
        action = self.compose_action(residual)
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._needs_reset = terminated or truncated
        return self._encode(obs), reward, terminated, truncated, info


class PerZoneActorCritic(nn.Module):
    """Kiến trúc Per-Zone Actor-Critic chia sẻ trọng số từng phòng & Mean-Pooling Critic (Code 2 Cẩm nang)."""

    def __init__(
        self,
        obs_dim: int = 14,
        act_dim: int = 2,
        hidden_dim: int = 64,
        near_zero_init: bool = True,
    ):
        super().__init__()
        self.actor_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
        )
        if near_zero_init:
            # Khởi tạo sát 0 để bám PID nền ngay từ đầu (Mục 1.2 & Code 2)
            nn.init.orthogonal_(self.actor_net[-1].weight, gain=0.01)
            nn.init.zeros_(self.actor_net[-1].bias)
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), -1.0))

        self.critic_enc = nn.Sequential(nn.Linear(obs_dim, hidden_dim), nn.Tanh())
        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic_head(self.critic_enc(obs).mean(dim=-2)).squeeze(-1)

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        mean = self.actor_net(obs)
        std = torch.exp(self.actor_logstd.expand_as(mean))
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=(-2, -1))
        entropy = dist.entropy().sum(dim=(-2, -1))
        return action, log_prob, entropy, self.get_value(obs)


def run_smoke_test(num_steps: int = 32) -> dict[str, Any]:
    """Chạy Smoke Test 32 bước khớp 100% với PIDWaterResetPolicy gốc trên 2 tòa khác số zone."""
    results = {}
    for bld, weather in (("building_train_1", "fairbanks_1"), ("building_train_8", "phoenix_4")):
        t0 = perf_counter()
        with scenario_context(bld, weather) as (env, meta):
            obs, _ = env.reset(seed=42)
            baseline = PIDWaterResetPolicy(building_meta_data=meta, action_spec=env.action_spec())
            ref = []
            for _ in range(num_steps):
                act = baseline.get_action(obs)
                obs, r, term, trunc, _ = env.step(act)
                ref.append((act, float(r), bool(term), bool(trunc)))

        with scenario_context(bld, weather) as (env, meta):
            wrapped = ResidualEnv(env, meta, controller_factory=PIDWaterResetPolicy, delta_scale=0.2)
            feats, _ = wrapped.reset(seed=42)
            n_zones, n_feats = feats.shape
            assert n_feats == 14, f"Expected 14 features, got {n_feats}"
            zero = np.zeros(wrapped.residual_shape, dtype=np.float32)
            max_reward_diff = 0.0
            for expected_act, expected_r, expected_term, expected_trunc in ref:
                actual_act = wrapped.compose_action(zero)
                np.testing.assert_array_equal(actual_act["continuous_action"], expected_act["continuous_action"])
                np.testing.assert_array_equal(actual_act["discrete_action"], expected_act["discrete_action"])
                feats, r, term, trunc, _ = wrapped.step(zero)
                max_reward_diff = max(max_reward_diff, abs(float(r) - expected_r))
                assert (bool(term), bool(trunc)) == (expected_term, expected_trunc)
            assert max_reward_diff < 1e-8, f"Reward mismatch: {max_reward_diff}"
        elapsed = perf_counter() - t0
        key = f"{bld}/{weather}"
        results[key] = {
            "zones": n_zones,
            "features": n_feats,
            "steps": num_steps,
            "max_reward_diff": max_reward_diff,
            "seconds": round(elapsed, 2),
        }
        print(f"[Smoke Test OK] {key}: {n_zones} zones, {n_feats} features, max_diff={max_reward_diff:.2e} ({elapsed:.1f}s)")
    return results


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    import json
    res = run_smoke_test(32)
    (OUT_DIR / "smoke_test_v1.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
