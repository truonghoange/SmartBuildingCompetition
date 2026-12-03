import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from team_hvac.rl.numpy_actor import NumpyInferenceActor, export_numpy_actor
from team_hvac.rl.per_zone_actor_critic import PerZoneActorCritic, squashed_log_prob
from team_hvac.rl.ppo_trainer import compute_gae, pack_rollouts, reduce_log_ratio


class PerZonePPOTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = PerZoneActorCritic()
        with torch.no_grad():
            self.model.actor.weight.normal_(std=0.1)

    def test_actor_follows_zone_permutation_and_critic_does_not_change(self):
        features = torch.linspace(290.0, 300.0, 39).reshape(1, 39, 1)
        permutation = torch.randperm(39)
        original, value = self.model(features)
        permuted, permuted_value = self.model(features[:, permutation])

        torch.testing.assert_close(permuted.loc, original.loc[:, permutation])
        torch.testing.assert_close(permuted.scale, original.scale[:, permutation])
        torch.testing.assert_close(permuted_value, value)

    def test_mixed_buildings_match_unpadded_predictions(self):
        rollouts = []
        for zones in (30, 39, 85):
            observations = torch.linspace(291.0, 301.0, zones).view(1, zones, 1)
            channels = torch.ones((1, zones, 2), dtype=torch.bool)
            channels[:, 0, 1] = False
            rollouts.append({
                "features": observations,
                "raw_actions": torch.zeros((1, zones, 2)),
                "action_mask": channels,
                "old_log_probs": torch.zeros(1),
                "advantages": torch.zeros(1),
                "returns": torch.zeros(1),
            })

        batch = pack_rollouts(rollouts)
        self.assertEqual(batch["features"].shape, (3, 85, 1))
        self.assertEqual(batch["zone_mask"].sum(dim=1).tolist(), [30, 39, 85])
        self.assertEqual(batch["action_mask"].sum(dim=(1, 2)).tolist(), [59, 77, 169])

        padded, padded_values = self.model(batch["features"], batch["zone_mask"])
        padded_log_probs = squashed_log_prob(padded, batch["raw_actions"], batch["action_mask"])
        for row, rollout in enumerate(rollouts):
            unpadded, unpadded_value = self.model(rollout["features"])
            zones = rollout["features"].shape[1]
            torch.testing.assert_close(padded.loc[row, :zones], unpadded.loc[0])
            torch.testing.assert_close(padded_values[row], unpadded_value[0])
            unpadded_log_prob = squashed_log_prob(
                unpadded, rollout["raw_actions"], rollout["action_mask"]
            )
            torch.testing.assert_close(padded_log_probs[row], unpadded_log_prob[0])

    def test_squashed_log_prob_matches_change_of_variables(self):
        features = torch.tensor([[[294.0], [298.0]]])
        distribution, _ = self.model(features)
        raw = torch.tensor([[[0.3, -0.6], [0.9, 0.1]]])
        mask = torch.tensor([[[True, False], [True, True]]])
        terms = distribution.log_prob(raw) - (1.0 - raw.tanh().square()).log()
        expected = terms[mask].sum()
        torch.testing.assert_close(squashed_log_prob(distribution, raw, mask)[0], expected)

    def test_mean_ratio_counts_only_available_action_channels(self):
        log_ratio = torch.tensor([0.8, -1.2])
        mask = torch.tensor([
            [[True, False], [True, False], [False, False]],
            [[True, True], [True, True], [True, True]],
        ])
        torch.testing.assert_close(reduce_log_ratio(log_ratio, mask, "sum"), log_ratio)
        torch.testing.assert_close(
            reduce_log_ratio(log_ratio, mask, "mean"), torch.tensor([0.4, -0.2])
        )

    def test_numpy_export_matches_pytorch_residuals(self):
        with TemporaryDirectory() as directory, torch.inference_mode():
            path = Path(directory) / "actor_numpy.json"
            export_numpy_actor(self.model, path)
            actor = NumpyInferenceActor.load(path)
            for zones in (39, 85):
                features = np.linspace(281.0, 306.0, zones, dtype=np.float32).reshape(-1, 1)
                distribution, _ = self.model(torch.from_numpy(features).unsqueeze(0))
                expected = distribution.loc[0].tanh().numpy()
                actual = actor(features)
                self.assertEqual(actual.shape, (zones, 2))
                self.assertLess(float(np.max(np.abs(actual - expected))), 1e-6)

    def test_gae_uses_time_limit_value_and_cuts_trace_at_reset(self):
        advantages, returns = compute_gae(
            rewards=torch.tensor([1.0, 2.0, 3.0]),
            values=torch.tensor([0.5, 1.0, 1.5]),
            next_values=torch.tensor([1.0, 4.0, 100.0]),
            terminated=torch.tensor([False, False, True]),
            truncated=torch.tensor([False, True, False]),
            gamma=0.5,
            gae_lambda=0.8,
        )
        torch.testing.assert_close(advantages, torch.tensor([2.2, 3.0, 1.5]))
        torch.testing.assert_close(returns, torch.tensor([2.7, 4.0, 3.0]))
