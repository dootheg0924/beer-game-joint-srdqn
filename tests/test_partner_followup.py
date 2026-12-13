from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec('sklearn'), 'install the diagnostics dependencies for follow-up tests')
class FollowupTest(unittest.TestCase):
    def test_factual_validation_excludes_action_selection_draws(self):
        from beer_game.experiments.partner_followup.offline import choose_and_score

        orders = np.array([0, 0, 1, 2])
        b = [[0, 0, 20, 24], [0, 0, 20, 24], [6, 6, 10, 10], [11, 11, 0, 0]]
        s = [[12, 12, 40, 44], [12, 12, 40, 44], [5, 5, 18, 20], [0, 0, 3, 5]]
        table = np.array([b, s])
        quantities, scored, hard, hard_cost = choose_and_score(table, orders, 1, .9, False)
        np.testing.assert_array_equal(quantities, [1, 1, 0, 2])
        np.testing.assert_array_equal(scored, [[18, 20], [18, 20], [40, 44], [3, 5]])
        self.assertEqual(hard, 0)
        np.testing.assert_array_equal(hard_cost, [40, 44])
        table[:, :, 2:] = 700
        after, *_ = choose_and_score(table, orders, 1, .9, False)
        np.testing.assert_array_equal(after, quantities)

    def test_rank_comparison_handles_clipping_ties_and_opposite_rankings(self):
        from beer_game.experiments.partner_followup.metrics import action_ranking

        orders = np.array([0, 0, 1])
        cost = np.array([[[0, 0, 2, 2], [0, 0, 2, 2], [2, 2, 0, 0]],
                         [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]])
        self.assertEqual(action_ranking(cost, orders, 2), (.5, .5))

    def test_local_supply_targets_use_the_receipt_observed_at_s_plus_one(self):
        from beer_game.experiments.partner_followup.supply import future_targets

        observation = np.zeros((1, 8, 5))
        observation[0, :, 3] = [99, 99, 3, 0, 4, 0, 6, 12]
        observation[0, [2, 4], 2] = 1
        actual = future_targets(observation, np.array([0, 1]), 1, 4)
        np.testing.assert_array_equal(actual, [[[7, 2], [10, 2]]])

    def test_probe_reuses_same_rows_and_group_membership(self):
        from beer_game.experiments.partner_followup.probe import probe_inputs

        observations = np.arange(4 * 12 * 5, dtype=float).reshape(4, 12, 5)
        histories, episode, period, split = probe_inputs({
            'observations': observations, 'split': np.array(['train', 'validation', 'test', 'train']),
        })
        np.testing.assert_array_equal(histories[:, -5:], observations[episode, period])
        for name, expected in (('train', {0, 3}), ('validation', {1}), ('test', {2})):
            self.assertEqual(set(episode[split == name]), expected)
        self.assertEqual(set(period[split == 'train']), {0, 4, 8})
