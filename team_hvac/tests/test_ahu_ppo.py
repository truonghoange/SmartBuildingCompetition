"""Verify grouped AHU pooling and the simulator's zero-residual behavior."""

from copy import deepcopy
from functools import partial
import unittest
from unittest.mock import patch

import numpy as np
import torch

from team_hvac.rl.ahu_inference import NumpyAHUActor
from team_hvac.rl.ahu_ppo import AHUActorCritic, AHUResidualEnvWrapper
from team_hvac.rl.ppo_trainer import open_scenarios
from team_hvac.rl.run_e2 import build_pid


class AHUPPOTests(unittest.TestCase):
    def test_permutation_preserves_predictions_and_numpy_matches(self):
        torch.manual_seed(42)
        model = AHUActorCritic()
        with torch.no_grad():
            model.actor.weight.normal_(std=0.1)
            model.ahu_actor.weight.normal_(std=0.1)
        rows = torch.tensor([[289, 0, 0], [299, 1, 0], [294, 0, 0], [0, 0, 1], [0, 1, 1.0]])
        order = torch.tensor([4, 2, 0, 3, 1])
        with torch.inference_mode():
            original, value = model(rows[None])
            shuffled, shuffled_value = model(rows[None, order])
            torch.testing.assert_close(shuffled.loc[0], original.loc[0, order])
            torch.testing.assert_close(value, shuffled_value)
            np.testing.assert_allclose(NumpyAHUActor(model.artifact())(rows.numpy()),
                                       original.loc[0].tanh().numpy(), atol=1e-6, rtol=0)

    def test_zero_scale_preserves_exact_action_on_real_simulator(self):
        scenario = "building_train_7/denver_5"
        pid = partial(build_pid, policy="precondition60", params={})
        wrapper = partial(AHUResidualEnvWrapper, ahu_scale=0.0)
        with open_scenarios((scenario,), 0.0, pid, wrapper_factory=wrapper) as envs:
            env = envs[scenario]
            env.reset(seed=42)
            reference = deepcopy(env.base_controller)
            residual = np.ones(env.action_space.shape, np.float32)
            original_step = env.env.step

            def verify(action):
                expected = reference.get_action(env._raw_obs)
                for name in ("continuous_action", "discrete_action"):
                    np.testing.assert_array_equal(action[name], expected[name])
                return original_step(action)

            with patch.object(env.env, "step", verify):
                for _ in range(384):
                    _, reward, terminated, truncated, _ = env.step(residual)
                    self.assertTrue(np.isfinite(reward))
                    self.assertFalse(terminated or truncated)


if __name__ == "__main__":
    unittest.main()
