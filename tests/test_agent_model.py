import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

from beer_game.experiments.train import make_config
from beer_game.models.srdqn import tf
from beer_game.simulator.warehouse import WarehouseGame


class AgentModelTest(unittest.TestCase):
    def test_labels_gradient_paths_target_copy_and_evaluation(self):
        with tempfile.TemporaryDirectory() as output:
            config = make_config(Namespace(
                seed=10, horizon=3, episodes=2, warmup=2, replay_size=20,
                batch_size=2, target_interval=100, model='am', neighbors='both',
                output=Path(output),
            ))
            game = WarehouseGame(config)
            brain = game.players[1].brain
            try:
                with brain.session.graph.as_default():
                    encoders = brain.encoder_variables['Q']
                    self.assertTrue(all(g is None for g in tf.gradients(brain.cost, encoders)))
                    self.assertTrue(all(
                        g is not None for g in tf.gradients(brain.reconstruction_loss, encoders)
                    ))

                game.set_partners('BSS')
                game.playGame(np.array([1, 0, 2]), 'train')
                self.assertEqual(brain.timeStep, 2)
                self.assertTrue(brain.normalizer_fitted)
                for period, entry in enumerate(brain.replayMemory):
                    expected = np.array([
                        np.asarray(game.players[neighbor].hist2[period])[[1, 2, 5]]
                        for neighbor in (0, 2)
                    ])
                    np.testing.assert_array_equal(entry[5], expected)

                brain.copyTargetQNetwork()
                for online, target in zip(encoders, brain.encoder_variables['TQ'], strict=True):
                    np.testing.assert_array_equal(*brain.session.run([online, target]))

                tracked_vars = encoders + brain.encoder_variables['TQ']
                before = brain.session.run(tracked_vars)
                game.reconstruction_errors = []
                game.playGame(np.array([0, 1, 1]), 'test')
                self.assertEqual(np.shape(game.reconstruction_errors), (3, 2, 3))
                self.assertEqual(len(brain.replayMemory), 3)
                for old, new in zip(before, brain.session.run(tracked_vars), strict=True):
                    np.testing.assert_array_equal(old, new)
            finally:
                brain.train_writer.close()
                brain.session.close()
