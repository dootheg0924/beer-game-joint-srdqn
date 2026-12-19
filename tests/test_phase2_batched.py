from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from beer_game.experiments.local_supply_auxiliary.train import COMMON
from beer_game.experiments.phase2.batched import BatchGame
from beer_game.experiments.phase2.cases import CASES, simulator_config
from beer_game.experiments.phase2.datasets import generate, load, prepare
from test_phase2_scalar import scripted_game


class Phase2BatchTests(unittest.TestCase):
    def test_every_period_and_observation_matches_scalar(self):
        horizon = 24
        policy = ['BBBB', 'SSSR', 'RSRB']
        for case, spec in CASES.items():
            for role in range(4):
                with self.subTest(case=case, role=role):
                    demand = generate(spec.demand, len(policy), horizon, 62)
                    if len(demand) == 1:
                        demand = np.repeat(demand, len(policy), axis=0)
                    config = simulator_config(case, protocol={**COMMON, 'horizon': horizon})
                    seeds = [(87, i) for i in range(len(policy))]
                    batch = BatchGame(config, demand.T, policy, seeds)
                    games = []
                    choices = np.random.default_rng(1).integers(config.actionListLen, size=demand.T.shape)
                    for lane, partner in enumerate(policy):
                        game = scripted_game(case, horizon, partner)
                        game.partner_seed = seeds[lane]
                        game.players[role].compTypeTest = 'srdqn'
                        game.indices = np.tile(choices[:, lane, None], (1, 4))
                        game.resetGame(demand[lane], 'test')
                        games.append(game)
                    for t, action in enumerate(choices):
                        obs = batch.observe()
                        period = batch.step(role, action)
                        for i, game in enumerate(games):
                            players = game.players
                            np.testing.assert_array_equal(obs[i], [p.getCurState(t) for p in players])
                            cost = game.episode_cost.copy()
                            game.handelAction()
                            game.next()
                            for actual, expected in (
                                (period.order[i], [p.hist2[-1][5] for p in players]),
                                (period.arrival_order[i], [p.AO[t] for p in players]),
                                (period.receipt[i], [p.AS[t] for p in players]),
                                (period.shipment[i], game.period_shipments),
                                (period.cost[i], game.episode_cost - cost),
                                (batch.il[i], [p.IL for p in players]),
                                (batch.oo[i], [p.OO for p in players]),
                                (batch.observe()[i], [p.nextObservation for p in players]),
                            ):
                                np.testing.assert_array_equal(actual, expected)


class Phase2DemandTests(unittest.TestCase):
    def test_paths_and_variants_are_reproducible_by_manifest(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            unused = folder / 'data'
            for case in ('normal', 'uniform', 'classic'):
                first = prepare(folder / 'first', case, unused)
                second = prepare(folder / 'second', case, unused)
                self.assertEqual(first.read_bytes(), second.read_bytes())
                paths = [load(first, split, unused) for split in ('train', 'validation', 'final')]
                for array in paths:
                    self.assertTrue((array >= 0).all())
                if case == 'classic':
                    np.testing.assert_array_equal(paths[0][0, :6], [4, 4, 4, 4, 8, 8])
                    for array in paths:
                        self.assertEqual(array.shape, (1, 100))
                        np.testing.assert_array_equal(array, paths[0])
                else:
                    rows = np.concatenate(paths)
                    self.assertEqual(len({row.tobytes() for row in rows}), len(rows))
                if case == 'uniform':
                    self.assertEqual(prepare(folder / 'first', 'uniform_direct', unused), first)
