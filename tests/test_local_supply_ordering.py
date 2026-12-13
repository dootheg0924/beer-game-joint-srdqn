import unittest

import numpy as np

from beer_game.experiments.local_supply_ordering.policy import branch_costs, collect, draw_bank, score
from beer_game.experiments.partner_diagnostics.simulation import Rules, simulator_config


class FixedBrain:
    config = simulator_config(8, 100)
    method = 'fixed'

    def action_scores(self, history):
        return np.tile([0., 0., 1., 0., 0.], (len(history), 1))


class OrderingTest(unittest.TestCase):
    def test_regret_uses_independent_draws_and_keeps_sign(self):
        cost = np.zeros((1, 3, 4, 4))
        cost[0, :, :, 0] = [[3, 3, 10, 10], [3, 3, 10, 10], [5, 5, 2, 4]]
        result = score(cost, np.array([[0, 0, 1]]), np.array([[1, 2]]))
        np.testing.assert_array_equal(result['reference_index'], [0])
        np.testing.assert_array_equal(result['selected_cost'], [[10, 3]])
        np.testing.assert_array_equal(result['regret'], [[0, -7]])

    def test_batch_packs_only_unique_orders_and_draws_are_paired(self):
        brain = FixedBrain()
        table, = collect(brain, np.zeros((2, 100), dtype=np.uint8), (12,))
        rules = Rules(brain.config)
        self.assertEqual(table['history'][0, -1, -1], 0)
        bank = draw_bank(np.arange(2), 12, 8)
        self.assertEqual(len(np.unique(bank[0])), 16)
        self.assertFalse(np.intersect1d(bank[0], bank[1]).size)
        np.testing.assert_array_equal(draw_bank([1], 12, 8)[2][0], bank[2][1])
        policy = lambda history: brain.action_scores(history).argmax(axis=1)
        cost, supply = branch_costs(rules, table, np.arange(4), 12, bank, policy)
        np.testing.assert_array_equal(cost[0, 0], cost[0, 1])
        np.testing.assert_array_equal(cost[0, 0], cost[0, 2])
        single, receipt = branch_costs(rules, table, np.array([0]), 12, bank, policy)
        np.testing.assert_array_equal(cost[:1], single)
        np.testing.assert_array_equal(supply[:1], receipt)


if __name__ == '__main__':
    unittest.main()
