from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from beer_game.experiments.calibration.data import inputs
from beer_game.experiments.calibration.metrics import evaluate
from beer_game.experiments.calibration.train import COMMON, consume, run_path
from beer_game.experiments.local_supply_auxiliary.model import tf
from beer_game.experiments.phase2.batched import evaluate as phase2_evaluate
from beer_game.experiments.phase2.cases import PRIMARY, POLICIES, simulator_config
from beer_game.experiments.phase2.datasets import generate
from beer_game.experiments.phase2.scalar import BenchmarkGame, evaluation_partner_seed


class CalibrationMetricsTest(unittest.TestCase):
    def test_scalar_batch_and_phase2_metrics(self):
        for case in PRIMARY:
            with self.subTest(case=case):
                demand = generate(case, 2, 101, 79)
                config = simulator_config(case)
                original = phase2_evaluate(config, demand[:, :100], ['BBBB'], None)
                conditions = ('BBB', 'SSS', 'RRR')
                result = evaluate(config, demand, conditions=conditions)
                n = len(demand)
                np.testing.assert_array_equal(result['physical_100'][:n], original['cost'])
                for i, condition in enumerate(conditions):
                    policy = condition[0] + 'B' + condition[1:]
                    local = BenchmarkGame(Namespace(
                        **{**vars(config), 'Ttest': 101, 'agentTypes': [POLICIES[p] for p in policy]}
                    ))
                    for j, path in enumerate(demand):
                        row = i * n + j
                        local.partner_seed = evaluation_partner_seed(j)
                        local.resetGame(path, 'test')
                        for period in range(1, 102):
                            local.handelAction()
                            local.next()
                            if period == 100:
                                np.testing.assert_allclose(sum(-p.cumReward for p in local.players),
                                                           result['legacy_100'][row], rtol=0, atol=1e-12)
                                np.testing.assert_allclose(local.episode_cost / 100,
                                    result['holding_100'][row] + result['backlog_100'][row], rtol=0, atol=1e-12)
                        np.testing.assert_allclose(sum(-p.cumReward for p in local.players),
                                                   result['legacy_101'][row], rtol=0, atol=1e-12)

    def test_validation_extension_leaves_phase2_prefix_and_final_files_untouched(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for case in ('normal', 'uniform', 'classic'):
                train, paths, manifest = inputs(case, root, root)
                spec = manifest['validation_100']
                expected = generate(case, *spec['shape'], spec['seed'])
                np.testing.assert_array_equal(paths[:, :100], expected)
                self.assertEqual(paths.shape, (len(expected), 101))
                self.assertGreater(len(train), 0)
                self.assertEqual(set(p.name for p in (root / case).glob('*.npy')),
                                 {'train.npy', 'validation.npy', 'validation_101.npy'})


class CalibrationResumeTest(unittest.TestCase):
    def test_trained_boundary_restores_full_optimizer_replay_and_rng(self):
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            straight, resumed = root / 'straight', root / 'resumed'
            params = {'data_dir': root, 'case': 'classic', 'partners': 'mixed', 'seed': 9,
                      'exploration': 5000, 'interval': 50}
            with patch('beer_game.experiments.calibration.train.COMMON', {**COMMON, 'capacity': 5000}):
                consume(straight, **params, stop=52)
                consume(resumed, **params, stop=50)
                consume(resumed, **params, stop=52)
            a, b = (run_path(path, 'classic', 'mixed', 9) for path in (straight, resumed))
            first = json.loads((a / 'resume.json').read_text())
            second = json.loads((b / 'resume.json').read_text())
            for key in ('episode', 'updates', 'interactions', 'epsilon', 'syncs', 'replay_total',
                        'exploration_rng', 'sampler_rng', 'simulator_rng'):
                self.assertEqual(first[key], second[key], key)
            self.assertEqual(first['updates'], 201)
            directories = (a / first['last'], b / second['last'])
            first_net, second_net = [tf.train.load_checkpoint(str(path / 'network')) for path in directories]
            tensors = first_net.get_variable_to_shape_map()
            self.assertTrue(any('Adam' in name for name in tensors))
            self.assertTrue(any('TQ' in name for name in tensors))
            for name in tensors:
                np.testing.assert_array_equal(first_net.get_tensor(name), second_net.get_tensor(name))
            with np.load(directories[0] / 'replay.npz') as x, np.load(directories[1] / 'replay.npz') as y:
                for name in x.files:
                    np.testing.assert_array_equal(x[name], y[name])
            with np.load(a / 'validation/00052.npz') as x, np.load(b / 'validation/00052.npz') as y:
                for name in x.files:
                    np.testing.assert_array_equal(x[name], y[name])
