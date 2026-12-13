import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from beer_game.evaluation.trajectory import capture
from beer_game.experiments.train import make_config
from beer_game.simulator.warehouse import WarehouseGame


class TrajectoryTest(unittest.TestCase):
    def test_capture_preserves_actions_cost_rng_and_optimizer(self):
        for model in ('mixed', 'matched', 'am', 'oracle'):
            with self.subTest(model=model), TemporaryDirectory() as directory:
                args = SimpleNamespace(model=model, neighbors='both', seed=4, horizon=9,
                                       episodes=10, warmup=64, replay_size=100, batch_size=64,
                                       target_interval=25, output=Path(directory))
                game = WarehouseGame(make_config(args))
                game.set_partners('SBS')
                brain = game.players[1].brain
                self.addCleanup(brain.session.close)
                self.addCleanup(brain.train_writer.close)
                start_rng = game.rng.getstate()
                demand = np.tile([2, 0, 1], 3)
                game.playGame(demand, 'test')
                expected_rng = game.rng.getstate()
                expected_cost = game.episode_cost.copy()
                expected_action = [row[-1] for row in game.players[1].hist2]
                expected_order = [row[5] for row in game.players[1].hist2]

                game.rng.setstate(start_rng)
                row = capture(game, demand)
                np.testing.assert_array_equal(row['adjustment'], expected_action)
                np.testing.assert_array_equal(row['order'][:, 1], expected_order)
                np.testing.assert_array_equal(row['cost'].sum(axis=0), expected_cost)
                np.testing.assert_array_equal(row['action_index'], row['q_values'].argmax(axis=1))
                np.testing.assert_array_equal(row['history'][1:, -1, 3], row['receipt'][:-1, 1])
                np.testing.assert_array_equal(row['shipment'][:-2, 1:], row['receipt'][2:, :-1])
                self.assertEqual(row['history'].shape, (9, 10, 5))
                self.assertEqual(game.rng.getstate(), expected_rng)
                self.assertEqual(brain.session.run(brain.global_step), 0)
                if model == 'am':
                    self.assertEqual(row['prediction'].shape, (9, 2, 3))
                    self.assertEqual(row['embedding'].shape, (9, 2, 8))
