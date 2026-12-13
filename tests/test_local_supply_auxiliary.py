from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from beer_game.experiments.demand import BUNDLED_DEMAND, file_hash
from beer_game.experiments.partner_diagnostics.data import write_json
from beer_game.experiments.local_supply_auxiliary.evaluate import evaluate
from beer_game.experiments.local_supply_auxiliary.model import METHODS, SupplyGame, tf
from beer_game.experiments.local_supply_auxiliary.replay import Replay, ReceiptBackfill, targets_from_observations
from beer_game.experiments.local_supply_auxiliary.train import SMOKE, settings, train
from beer_game.simulator.layout import COMBINATIONS, WAREHOUSE


def make_game(directory, method, weight=.01):
    from argparse import Namespace
    saved = settings(method, 4, weight, 4, SMOKE)
    return SupplyGame(Namespace(**{**saved['simulator'], 'model_dir': str(directory)}))


def close(game):
    brain = game.players[WAREHOUSE].brain
    brain.train_writer.close()
    brain.session.close()


def variables(brain):
    tensors = brain.session.graph.get_collection(tf.GraphKeys.GLOBAL_VARIABLES)
    return {v.name: x for v, x in zip(tensors, brain.session.run(tensors), strict=True)}


class LocalSupplyTest(unittest.TestCase):
    def test_delayed_targets_zero_terminal_masks_eviction_and_reset(self):
        receipts = np.array([2, 0, 0, 0, 0, 2, 4, 6, 8, 10.])
        observations = np.zeros((1, 11, 5))
        observations[0, 1:, 3] = receipts
        targets, valid = targets_from_observations(observations)
        replay = Replay(14, (10, 5), 5, True)
        tracker = ReceiptBackfill()
        state = np.zeros((10, 5))
        for t in range(10):
            replay.append(state + t, np.eye(5)[2], -t, state + t + 1, t == 9)
            tracker.observe(replay, observations[0, t + 1], t == 9)
            if t == 3:
                self.assertFalse(replay.mask[0].any())
            if t == 4:
                self.assertTrue(replay.mask[0, 0])
                self.assertFalse(replay.mask[0, 1])
                self.assertEqual(replay.target[0, 0], 0)
        np.testing.assert_array_equal(replay.mask[:10], valid)
        np.testing.assert_array_equal(replay.target[:10], targets[0])
        np.testing.assert_array_equal(valid.sum(axis=0), [6, 2])
        np.testing.assert_array_equal(replay.reward[:10], -np.arange(10))
        np.testing.assert_array_equal(replay.next_state[:10, -1, 0], np.arange(1, 11))
        self.assertEqual(replay.terminal[:10].sum(), 1)
        for _ in range(3):
            replay.append(state, np.eye(5)[2], 0., state, False)
            tracker.observe(replay, np.array([0, 0, 0, 500, 0]), False)
        self.assertFalse(replay.mask[10:13].any())
        np.testing.assert_array_equal(replay.target[:10], targets[0])
        tiny = Replay(3, (10, 5), 5, True)
        tracker = ReceiptBackfill()
        for t in range(10):
            tiny.append(state, np.eye(5)[2], t, state, t == 9)
            tracker.observe(tiny, observations[0, t + 1], t == 9)
        self.assertFalse(tiny.mask.any())

    def test_gradient_initialization_sync_mask_and_reward(self):
        with TemporaryDirectory() as scratch:
            games = [make_game(Path(scratch) / m, m) for m in METHODS[1:]]
            try:
                brains = [game.players[WAREHOUSE].brain for game in games]
                shared = [variables(brain) for brain in brains]
                for name, value in shared[0].items():
                    if name.startswith(('Q-', 'Q_supply')) and '/Adam' not in name:
                        for other in shared[1:]:
                            np.testing.assert_array_equal(value, other[name])
                for brain in brains:
                    with brain.session.graph.as_default():
                        td = tf.gradients(brain.cost, brain.encoder['Q'])
                        aux = tf.gradients(brain.aux_loss, brain.encoder['Q'])
                        change = brain.encoder['Q'][0].assign_add(tf.ones_like(brain.encoder['Q'][0]))
                    self.assertEqual(all(g is None for g in td), brain.method == 'supply_detached')
                    self.assertEqual(all(g is None for g in aux), not brain.auxiliary)
                    brain.session.run(change)
                    brain.copyTargetQNetwork()
                    for a, b in zip(brain.session.run(brain.encoder['Q']), brain.session.run(brain.encoder['TQ']),
                                    strict=True):
                        np.testing.assert_array_equal(a, b)
                    if brain.auxiliary:
                        feed = {brain.stateInput: np.zeros((3, 10, 5)), brain.supply_input: np.ones((3, 2)),
                                brain.supply_mask: np.zeros((3, 2), bool)}
                        self.assertEqual(brain.session.run(brain.aux_loss, feed), 0.)
                game = games[1]
                brain = brains[1]
                game.set_partners('SBS')
                demand = np.resize([0, 1, 2], SMOKE['horizon'])
                game.playGame(demand, 'train')
                replay = brain.replayMemory
                raw = np.asarray([row[-2] for row in game.players[WAREHOUSE].hist2])
                correction = game.config.distCoeff * (
                    sum(p.cumReward for p in game.players if p.agentNum != WAREHOUSE) + .1
                ) / (3 * game.T)
                np.testing.assert_allclose(replay.reward[:game.T], raw + correction, atol=1e-12, rtol=0)
                terminal = game.players[WAREHOUSE].nextObservation
                observations = np.concatenate([replay.state[:game.T, -1], terminal[None]], axis=0)
                needs, mask = targets_from_observations(observations[None])
                np.testing.assert_array_equal(needs[0], replay.target[:game.T])
                np.testing.assert_array_equal(mask, replay.mask[:game.T])
                before = variables(brain)
                rng = brain.rng.getstate()
                history = replay.state[3:4]
                choice = brain.action_scores(history)
                data = evaluate(brain, np.stack([demand, demand[::-1]]), capture=True)
                for i, combination in enumerate(COMBINATIONS):
                    game.set_partners(combination)
                    game.playGame(demand, 'test')
                    np.testing.assert_array_equal(game.episode_cost / game.T, data['stage_cost'][i * 2])
                np.testing.assert_array_equal(brain.action_scores(history), choice)
                for name, value in before.items():
                    np.testing.assert_array_equal(value, variables(brain)[name])
                self.assertEqual(brain.rng.getstate(), rng)
                self.assertEqual(replay.total, len(demand))
                self.assertEqual(brain.backfill.period, 0)
            finally:
                for game in games:
                    close(game)

    def test_zero_weight_joint_matches_td_only(self):
        with TemporaryDirectory() as scratch:
            games = [make_game(Path(scratch) / m, m, 0.) for m in METHODS[1:3]]
            try:
                for index in range(4):
                    demand = np.random.default_rng(index).integers(0, 3, size=16)
                    for game in games:
                        game.set_partners(COMBINATIONS[index])
                        game.playGame(demand, 'train')
                    a, b = [g.players[WAREHOUSE].brain for g in games]
                    left, right = variables(a), variables(b)
                    for key, value in left.items():
                        if key.startswith(('Q-', 'Q_supply', 'TQ-', 'TQ_supply')):
                            np.testing.assert_allclose(value, right[key], atol=1e-7, rtol=0)
                    np.testing.assert_array_equal(a.replayMemory.action[:a.replaySize],
                                                  b.replayMemory.action[:b.replaySize])
            finally:
                for game in games:
                    close(game)

    def test_boundary_resume_matches_uninterrupted(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            train_file = directory / BUNDLED_DEMAND[0]
            rng = np.random.default_rng(37)
            np.save(train_file, rng.integers(0, 3, size=(25, 100), dtype=np.uint8))
            split = directory / 'splits'
            split.mkdir()
            np.save(split / 'validation.npy', rng.integers(0, 3, size=(4, 100), dtype=np.uint8))
            write_json(split / 'manifest.json', {'horizon': 100, 'bundled_sources': {train_file.name: file_hash(train_file)},
                       'splits': {'validation': {'paths': [0] * 4, 'array_sha256': file_hash(split / 'validation.npy')}}})
            spec = settings('supply_joint', 4, .05, 4, SMOKE)
            whole = train(directory / 'continuous', spec, split, directory)
            train(directory / 'resumed', spec, split, directory, stop_after=3)
            resumed = train(directory / 'resumed', spec, split, directory)
            self.assertEqual(resumed['restarts'], 1)
            for key in ('best_episode', 'updates', 'interactions', 'syncs', 'valid_samples', 'normalizer_samples'):
                self.assertEqual(whole[key], resumed[key])
            a = directory / 'continuous' / whole['last']
            b = directory / 'resumed' / resumed['last']
            first = tf.train.load_checkpoint(str(a / 'network'))
            second = tf.train.load_checkpoint(str(b / 'network'))
            for name in first.get_variable_to_shape_map():
                np.testing.assert_array_equal(first.get_tensor(name), second.get_tensor(name), err_msg=name)
            with np.load(a / 'replay.npz') as first, np.load(b / 'replay.npz') as second:
                for name in first.files:
                    np.testing.assert_array_equal(first[name], second[name], err_msg=name)
