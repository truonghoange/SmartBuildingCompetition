import sys
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import Mock

import gymnasium as gym
import numpy as np

from team_hvac.rl.wrapper import ResidualEnvWrapper

STARTER_KIT = Path(__file__).resolve().parents[2] / "starter-kit"
sys.path.insert(0, str(STARTER_KIT))

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment


class ResidualWrapperTests(unittest.TestCase):
    def test_only_available_zone_channels_are_adjusted_and_clipped(self):
        raw_obs = np.array([2.0, 0.0], dtype=np.float32)
        env = gym.Env()
        env.reset = Mock(return_value=(raw_obs, {}))
        env.step = Mock(return_value=(raw_obs, 0.0, False, False, {}))
        metadata = {
            "zone_temp_indices": [1, 0],
            "observation_field_names": [
                "VAV_a_zone_air_temperature_sensor",
                "VAV_b_zone_air_temperature_sensor",
            ],
            "observation_normalization_metadata": {
                "zone_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 5.0},
            },
            "zone_action_indices": {
                "VAV_a": {"supply_air_damper_percentage_command": 2},
                "VAV_b": {
                    "supply_air_damper_percentage_command": 3,
                    "reheat_valve_percentage_command": 1,
                },
            },
        }
        original = np.array([0.4, -0.9, 0.2, 0.9], dtype=np.float32)
        discrete = np.array([1, 0], dtype=np.int32)
        controller = Mock(spec=["get_action"])
        controller.get_action.return_value = {
            "continuous_action": original,
            "discrete_action": discrete,
        }
        wrapper = ResidualEnvWrapper(env, controller, metadata, delta_scale=0.25)

        features, _ = wrapper.reset()
        np.testing.assert_array_equal(features, [[295.0], [305.0]])
        residual = np.array([[1, -1], [1, -1]], dtype=np.float32)
        _, _, _, _, info = wrapper.step(residual)

        controller.get_action.assert_called_once_with(raw_obs)
        action = env.step.call_args.args[0]
        np.testing.assert_allclose(
            action["continuous_action"], [0.4, -1.0, 0.45, 1.0], rtol=0, atol=1e-7
        )
        np.testing.assert_array_equal(action["discrete_action"], discrete)
        np.testing.assert_array_equal(original, np.array([0.4, -0.9, 0.2, 0.9], np.float32))
        diagnostics = info["residual_diagnostics"]
        self.assertEqual(diagnostics["available_channels"], 3)
        self.assertEqual(diagnostics["attempted_channels"], 3)
        self.assertEqual(diagnostics["saturation_masked_channels"], 0)
        self.assertAlmostEqual(diagnostics["total_abs_action_diff"], 0.45, places=6)

        original[1] = -1.0
        _, _, _, _, info = wrapper.step(residual)
        self.assertEqual(info["residual_diagnostics"]["saturation_masked_channels"], 1)
        self.assertAlmostEqual(info["residual_diagnostics"]["total_abs_action_diff"], 0.35, places=6)

    def test_zero_correction_matches_pid_on_both_buildings(self):
        scenarios = (
            ("building_train_1/fairbanks_1", 39),
            ("building_train_8/phoenix_4", 30),
        )
        with chdir(STARTER_KIT):
            for scenario, rooms in scenarios:
                folder = Path("smart_buildings/training_scenarios") / scenario
                expected = self._rollout(folder, rooms)
                for scale, residual in ((0.0, 1.0), (0.2, 0.0)):
                    with self.subTest(scenario=scenario, scale=scale, residual=residual):
                        actual = self._rollout(folder, rooms, scale, residual)
                        self.assertEqual(len(actual), 64)
                        for step, ((want_action, want_reward), (got_action, got_reward)) in enumerate(
                            zip(expected, actual, strict=True)
                        ):
                            for key in ("continuous_action", "discrete_action"):
                                np.testing.assert_array_equal(
                                    got_action[key], want_action[key],
                                    err_msg=f"{scenario}, step {step}, {key}",
                                )
                            self.assertAlmostEqual(got_reward, want_reward, delta=1e-7)

    def _rollout(self, folder, rooms, scale=None, residual=0.0):
        env = load_hybrid_environment(folder / "config.gin")
        try:
            env.metrics_path = None
            metadata = create_building_meta_data(env, folder)
            pid = PIDWaterResetPolicy(metadata, env.action_spec())
            env.step = Mock(wraps=env.step)
            if scale is None:
                active_env = env
            else:
                active_env = ResidualEnvWrapper(env, pid, metadata, delta_scale=scale)
            obs, _ = active_env.reset(seed=42)
            constant_residual = np.full((rooms, 2), residual, dtype=np.float32)

            trace = []
            for _ in range(64):
                if scale is None:
                    action = pid.get_action(obs)
                else:
                    self.assertEqual(obs.shape, (rooms, 1))
                    action = constant_residual
                obs, reward, terminated, truncated, _ = active_env.step(action)
                self.assertTrue(np.isfinite(reward))
                self.assertFalse(terminated or truncated)
                trace.append((env.step.call_args.args[0], reward))
            return trace
        finally:
            env.close()
