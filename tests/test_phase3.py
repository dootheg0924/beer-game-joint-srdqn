from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from beer_game.experiments.calibration.metrics import evaluate as calibrated_validation
from beer_game.experiments.local_supply_auxiliary.replay import ReceiptBackfill, Replay, targets_from_observations
from beer_game.experiments.phase2.batched import BatchGame
from beer_game.experiments.phase2.cases import simulator_config
from beer_game.experiments.phase2.scalar import BenchmarkGame
from beer_game.experiments.phase3.evaluate import validation
from beer_game.experiments.phase3.model import PredictiveGame, tf
from beer_game.experiments.phase3.targets import (
    TARGETS, WindowBackfill, WindowReplay, receipt_targets, variant,
)
from beer_game.experiments.phase3.train import SMOKE, run_dir, train


class TargetTest(unittest.TestCase):
    def test_explicit_windows_mask_and_ring_wrap(self):
        for name, windows in TARGETS.items():
            with self.subTest(name=name):
                replay = WindowReplay(10, (10, 5), 5, len(windows))
                filler = WindowBackfill(windows)
                for demand in (np.arange(20) * 2, np.arange(7)[::-1]):
                    targets, masks = receipt_targets(demand[None], windows)
                    for t, receipt in enumerate(demand):
                        history = np.zeros((10, 5), dtype=np.float32)
                        replay.append(history, np.eye(5)[0], 0, history, t == len(demand) - 1)
                        filler.observe(replay, [0, 0, 0, receipt], t == len(demand) - 1)
                        for d, (first, last) in enumerate(windows):
                            origin = t - last
                            if origin >= 0:
                                index = (replay.total - 1 - last) % replay.capacity
                                self.assertTrue(replay.mask[index, d])
                                self.assertEqual(replay.target[index, d], sum(demand[origin + first:t + 1]))
                    for age in range(1, min(len(demand), len(replay)) + 1):
                        j = (replay.total - age) % replay.capacity
                        np.testing.assert_array_equal(replay.mask[j], masks[-age])
                        np.testing.assert_array_equal(replay.target[j], targets[0, -age])

    def test_legacy_reference_targets_and_backfill(self):
        receipts = np.random.default_rng(2).integers(0, 20, (1, 25))
        obs = np.zeros((1, 26, 5))
        obs[:, 1:, 3] = receipts
        targets = receipt_targets(receipts, TARGETS['nearfar'])
        expected = targets_from_observations(obs)
        for a, b in zip(targets, expected, strict=True):
            np.testing.assert_array_equal(a, b)
        original = Replay(11, (10, 5), 5, True)
        current = WindowReplay(11, (10, 5), 5, 2)
        assistants = (ReceiptBackfill(), WindowBackfill(TARGETS['nearfar']))
        for t, state in enumerate(obs[0, 1:]):
            for memory, assistant in zip((original, current), assistants, strict=True):
                history = np.zeros((10, 5))
                memory.append(history, np.eye(5)[0], 0, history, t == 24)
                assistant.observe(memory, state, t == 24)
            np.testing.assert_array_equal(original.target, current.target)
            np.testing.assert_array_equal(original.mask, current.mask)

    def test_warehouse_order_first_reaches_receiving_at_four_periods(self):
        config = simulator_config('basic')
        config.ILInit[2] = 50
        game = BatchGame(config, np.zeros((9, 2)), ['BBBB', 'BBBB'], [(1, 0), (1, 0)])
        received = []
        for t in range(9):
            idx = np.array([2, 4]) if t == 0 else np.array([2, 2])
            received.append(game.step(1, idx).receipt[:, 1].copy())
        differing = np.flatnonzero(np.diff(np.asarray(received), axis=1)[:, 0])
        self.assertEqual(differing[0], 4)


class ModelTest(unittest.TestCase):
    def test_nearfar_and_mixed_reproduce_legacy_training(self):
        demand = np.random.default_rng(5).integers(0, 3, size=(2, 101))
        with TemporaryDirectory() as temp:
            for name in ('mixed', 'joint-nearfar-z16', 'detached-nearfar-z16'):
                with self.subTest(name=name):
                    spec = variant(name)
                    config = simulator_config('basic', method=spec.method, protocol=SMOKE,
                                              output=Path(temp), policies=('S','L','B','S'))
                    original = BenchmarkGame(config)
                    altered = PredictiveGame(Namespace(**{**vars(config), 'predictive_variant': name}))
                    a, b = original.players[1].brain, altered.players[1].brain
                    try:
                        for path in demand:
                            original.playGame(path, 'train')
                            altered.playGame(path, 'train')
                            np.testing.assert_array_equal(original.episode_cost, altered.episode_cost)
                            np.testing.assert_array_equal(a.currentState, b.currentState)
                            self.assertEqual(a.timeStep, b.timeStep)
                        for key, old in a.replayMemory.arrays().items():
                            np.testing.assert_array_equal(old, b.replayMemory.arrays()[key])
                        weights = [agent.session.run(agent.session.graph.get_collection(tf.GraphKeys.GLOBAL_VARIABLES))
                                   for agent in (a, b)]
                        for first, second in zip(*weights, strict=True):
                            np.testing.assert_array_equal(first, second)
                        actual = validation(altered.config, demand, b)
                        for key, value in calibrated_validation(original.config, demand, a).items():
                            np.testing.assert_array_equal(value, actual[key])
                    finally:
                        for agent in (a, b):
                            agent.train_writer.close()
                            agent.session.close()

    def test_encoder_gradient_paths(self):
        history = np.ones((8, 10, 5), dtype=np.float32)
        with TemporaryDirectory() as temp:
            for name, td, auxiliary in (
                ('matched-z4', True, False), ('detached-nearfar-z16', False, True),
                ('joint-nearfar-z16', True, True), ('joint-step8-z32', True, True),
            ):
                spec = variant(name)
                config = simulator_config('basic', method=spec.method, protocol=SMOKE,
                                          output=Path(temp), policies=('B','L','B','B'))
                brain = PredictiveGame(Namespace(**{**vars(config), 'predictive_variant': name})).players[1].brain
                try:
                    with brain.session.graph.as_default():
                        vars_ = brain.encoder['Q']
                        gradients = [tf.gradients(loss, vars_, unconnected_gradients='zero')
                                     for loss in (brain.cost, brain.aux_loss)]
                    feed = {brain.stateInput: history, brain.target_input: history,
                            brain.actionInput: np.tile(np.eye(5)[[0]], (8, 1)),
                            brain.reward_input: np.arange(8, dtype=float), brain.terminal_input: np.zeros(8, bool)}
                    if auxiliary:
                        feed.update({brain.supply_input: np.ones((8, len(spec.windows))),
                                     brain.supply_mask: np.ones((8, len(spec.windows)), bool)})
                    actual = brain.session.run(gradients, feed)
                    self.assertEqual(tuple(any(np.any(v != 0) for v in grad) for grad in actual), (td, auxiliary))
                    np.testing.assert_array_equal(brain.action_scores(history), brain.session.run(brain.QValue, feed))
                finally:
                    brain.train_writer.close()
                    brain.session.close()


    def test_window_model_resumes_with_identical_optimizer_replay_and_rng(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            case, name, seed = 'normal', 'joint-step8-z8', 14
            first, second = root / 'continuous', root / 'resumed'
            train(first, root, case, name, seed, 2, smoke=True)
            train(second, root, case, name, seed, 1, smoke=True)
            train(second, root, case, name, seed, 2, smoke=True)
            a, b = [run_dir(base, case, name, seed, smoke=True) for base in (first, second)]
            state_a, state_b = [json.loads((directory / 'resume.json').read_text()) for directory in (a, b)]
            for key in ('epsilon', 'updates', 'replay_total', 'exploration_rng',
                        'sampler_rng', 'simulator_rng', 'normalizer_samples', 'valid_samples'):
                self.assertEqual(state_a[key], state_b[key], key)
            a_ckpt, b_ckpt = a / state_a['last'], b / state_b['last']
            x, y = [tf.train.load_checkpoint(str(path / 'network')) for path in (a_ckpt, b_ckpt)]
            self.assertEqual(x.get_variable_to_shape_map(), y.get_variable_to_shape_map())
            for key in x.get_variable_to_shape_map():
                np.testing.assert_array_equal(x.get_tensor(key), y.get_tensor(key), err_msg=key)
            for path_a, path_b in (
                (a_ckpt / 'replay.npz', b_ckpt / 'replay.npz'),
                (a / 'validation/00002.npz', b / 'validation/00002.npz'),
            ):
                with np.load(path_a, allow_pickle=False) as before, np.load(path_b, allow_pickle=False) as after:
                    self.assertEqual(before.files, after.files)
                    for key in before.files:
                        np.testing.assert_array_equal(before[key], after[key], err_msg=key)
