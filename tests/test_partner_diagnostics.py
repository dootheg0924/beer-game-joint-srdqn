from importlib.util import find_spec
import unittest

import numpy as np

from beer_game.experiments.partner_diagnostics.data import (
    collect, features, generate_paths, labels,
)
from beer_game.experiments.partner_diagnostics.simulation import (
    Rules, Simulation, simulator_config, sterman_flags,
)
from beer_game.simulator.game import clBeerGame
from beer_game.simulator.layout import COMBINATIONS, PARTNERS, POLICY, WAREHOUSE


class ForcedGame(clBeerGame):
    def getAction(self, k):
        if k == WAREHOUSE and self.curTime == self.forced_time:
            warehouse = self.players[k]
            warehouse.action = np.eye(self.config.actionListLen)[self.forced_index]
        else:
            super().getAction(k)


class PartnerSimulationTest(unittest.TestCase):
    def test_batched_scalar_trajectory_and_snapshot_replay(self):
        config = simulator_config(12, 60)
        config.agentTypes = ['bs'] * 4
        # A variable-delay replay exercises the event ordering as well as logistics.
        config.leadRecOrderLow[0] = 1
        config.leadRecItemLow[1] = 1
        config.ASInit[1] = 1
        rules = Rules(config)
        seeds = list(range(config.seed, config.seed + len(COMBINATIONS)))
        events = rules.lead_events(config.Ttest, seeds)
        demand = np.random.default_rng(7).integers(0, 3, size=(config.Ttest, len(seeds)))
        simulation = Simulation.start(rules, demand, events, sterman_flags(COMBINATIONS))
        scalar_games = []
        for i, combination in enumerate(COMBINATIONS):
            config_i = simulator_config(seeds[i], config.Ttest)
            config_i.agentTypes = [
                POLICY[combination[PARTNERS.index(stage)]] if stage in PARTNERS else 'bs'
                for stage in range(4)
            ]
            config_i.leadRecOrderLow[0] = 1
            config_i.leadRecItemLow[1] = 1
            config_i.ASInit[1] = 1
            game = ForcedGame(config_i)
            game.forced_time, game.forced_index = 17, 4
            game.resetGame(demand[:, i], 'test')
            game.period_shipments = np.zeros(4)
            scalar_games.append(game)

        total = np.zeros_like(simulation.il)
        indexes = np.arange(len(seeds))
        for t in range(config.Ttest):
            if t == 17:
                snapshot = simulation.snapshot(indexes)
                restored = Simulation(rules, demand, events, snapshot)
                independent = Simulation(rules, demand, events, snapshot)
                independent.sterman[:, 0] ^= True
                independent.history[:] = -1
                independent.ao[:] = -1
                independent.shipments[:] = -1
                independent.il[:] = -1
                independent.oo[:] = -1
                for field in ('ao', 'shipments', 'history', 'il', 'oo', 'sterman'):
                    self.assertFalse(np.shares_memory(getattr(independent, field), getattr(restored, field)))
                intervention = Simulation(rules, demand, events, snapshot)
                intervention.sterman[:, 0] ^= True
                changed = intervention.step(forced_adjustment=2)
            pre_il, pre_oo = simulation.il.copy(), simulation.oo.copy()
            history = simulation.history.copy()
            period = simulation.step(forced_adjustment=2 if t == 17 else None)
            total += period.cost
            if t >= 17:
                other = restored.step(forced_adjustment=2 if t == 17 else None)
                for key, values in vars(period).items():
                    np.testing.assert_array_equal(values, getattr(other, key))
                np.testing.assert_array_equal(restored.history, simulation.history)
            if t == 17:
                np.testing.assert_array_equal(changed.order[1:], period.order[1:])
                np.testing.assert_array_equal(changed.arrival_order, period.arrival_order)
                np.testing.assert_array_equal(changed.receipt, period.receipt)
                np.testing.assert_array_equal(period.order[1], period.arrival_order[1] + 2)
            np.testing.assert_array_equal(simulation.il, pre_il + period.receipt - period.arrival_order)
            np.testing.assert_array_equal(simulation.oo, pre_oo + period.order - period.receipt)
            outstanding = simulation.shipments[t + 1:].sum(axis=0)
            outstanding[:3] += simulation.ao[t + 1:, 1:].sum(axis=0) + np.maximum(0, -simulation.il[1:])
            np.testing.assert_array_equal(simulation.oo, outstanding)

            for i, game in enumerate(scalar_games):
                warehouse = game.players[WAREHOUSE]
                np.testing.assert_array_equal(history[i, -1], warehouse.getCurState(t))
                if t == 17:
                    warehouse.compTypeTest = 'srdqn'
                previous = game.episode_cost.copy()
                game.handelAction()
                warehouse.compTypeTest = 'bs'
                game.next()
                players = game.players
                for actual, expected in (
                    (period.order[:, i], [p.hist2[-1][5] for p in players]),
                    (period.arrival_order[:, i], [p.AO[t] for p in players]),
                    (period.receipt[:, i], [p.AS[t] for p in players]),
                    (period.shipment[:, i], game.period_shipments),
                    (period.cost[:, i], game.episode_cost - previous),
                    (simulation.il[:, i], [p.IL for p in players]),
                    (simulation.oo[:, i], [p.OO for p in players]),
                    (total[:, i], game.episode_cost),
                ):
                    np.testing.assert_array_equal(actual, expected)

    def test_synthetic_cost_and_action_clipping(self):
        rules = Rules(simulator_config(1, 6))
        demand = np.zeros((6, 2))
        demand[0] = 2
        events = rules.lead_events(6, [4, 4])
        sim = Simulation.start(rules, demand, events, sterman_flags(['BBB', 'BBB']))
        first = sim.step(forced_adjustment=np.array([-2, -1]))
        np.testing.assert_array_equal(first.order, [[10, 10], [0, 0], [0, 0], [0, 0]])
        np.testing.assert_array_equal(first.cost, [[4, 4], [0, 0], [0, 0], [0, 0]])
        sim.step()
        np.testing.assert_array_equal(sim.history[:, -1, -1], [10, 10])
        third = sim.step(forced_adjustment=2)
        np.testing.assert_array_equal(third.order[WAREHOUSE], [12, 12])
        np.testing.assert_array_equal(sim.ao[4, 2], [12, 12])


class PartnerDataTest(unittest.TestCase):
    def test_group_split_balance_labels_and_reproducibility(self):
        rules = Rules(simulator_config(42, 12))
        first = generate_paths(42, (3, 2, 4), 12)
        second = generate_paths(42, (3, 2, 4), 12)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])

        def local_only(history):
            self.assertEqual(history.shape[1:], (10, 5))
            return np.full(len(history), 2)

        dataset, snapshots = collect(rules, first, 'mixed', local_only, (2, 6))
        repeated, copies = collect(rules, second, 'mixed', local_only, (2, 6))
        for key in dataset:
            np.testing.assert_array_equal(dataset[key], repeated[key])
        for t in snapshots:
            for key in snapshots[t]:
                np.testing.assert_array_equal(snapshots[t][key], copies[t][key])
            by_episode = {episode: i for i, episode in enumerate(dataset['episode_id'])}
            for j, episode in enumerate(snapshots[t]['episode_id']):
                i = by_episode[episode]
                np.testing.assert_array_equal(snapshots[t]['history'][j, -1], dataset['observations'][i, t])
                self.assertEqual(snapshots[t]['snapshot_id'][j], episode * 12 + t)
        self.assertEqual(len(set(dataset['episode_id'])), 72)
        for path in first['demand_path_id']:
            rows = dataset['demand_path_id'] == path
            self.assertEqual(set(dataset['partner_combination'][rows]), set(COMBINATIONS))
            self.assertEqual(set(dataset['split'][rows]), {first['split'][path]})
            for partner in ('retailer', 'distributor'):
                self.assertEqual(labels(dataset['partner_combination'][rows], partner).sum(), 4)
        np.testing.assert_array_equal(labels(np.asarray(COMBINATIONS), 'retailer'), [1] * 4 + [0] * 4)
        np.testing.assert_array_equal(labels(np.asarray(COMBINATIONS), 'distributor'), [1, 1, 0, 0] * 2)

    def test_features_are_strictly_local_and_causal(self):
        original = np.arange(2 * 12 * 5).reshape(2, 12, 5)
        altered = original.copy()
        altered[:, 6:] = -1
        history = features(original, 10).reshape(2, 12, 10, 5)
        np.testing.assert_array_equal(history[:, :6], features(altered, 10).reshape(2, 12, 10, 5)[:, :6])
        np.testing.assert_array_equal(history[:, 5, -6:], original[:, :6])
        np.testing.assert_array_equal(history[:, 0], np.repeat(original[:, :1], 10, axis=1))
        np.testing.assert_array_equal(history[:, :, -1], original)


@unittest.skipUnless(find_spec('scipy'), 'install the partner diagnostics dependencies for estimator tests')
class DecisionEstimatorTest(unittest.TestCase):
    def test_known_information_value_with_duplicate_actions(self):
        from beer_game.experiments.partner_diagnostics.decision import selection_metrics

        cost = np.repeat([[[12.], [12.], [20.]], [[16.], [16.], [10.]]], 8, axis=2)
        metrics = selection_metrics(cost, np.array([0, 0, 1]))
        self.assertEqual(metrics['n_distinct_orders'], 2)
        self.assertEqual(metrics['point_disagreement'], 1)
        self.assertEqual(metrics['confirmed_disagreement'], 1)
        self.assertEqual(metrics['selected_blind'], 0)
        self.assertEqual(metrics['plugin_value'], 3)
        self.assertEqual(metrics['heldout_value'], 3)
        self.assertEqual(metrics['heldout_mc_se'], 0)

    def test_overlapping_minimizers_and_independent_evaluation(self):
        from beer_game.experiments.partner_diagnostics.decision import selection_metrics

        orders = np.array([0, 1])
        cost = np.repeat([[[10.], [10.]], [[12.], [10.]]], 8, axis=2)
        ties = selection_metrics(cost, orders)
        self.assertEqual(ties['minimizers_b'], '0|1')
        self.assertEqual(ties['point_disagreement'], 0)
        self.assertEqual(ties['plugin_value'], 0)

        cost = np.array([[[0] * 4 + [9] * 4, [4] * 4 + [8] * 4],
                         [[6] * 4 + [5] * 4, [1] * 4 + [6] * 4]])
        comparison = selection_metrics(cost, orders)
        self.assertEqual(comparison['selected_blind'], 1)
        self.assertEqual(comparison['heldout_value'], -.5)
        self.assertEqual(comparison['confirmed_disagreement'], 0)
