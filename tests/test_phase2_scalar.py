import unittest

import numpy as np

from beer_game.experiments.local_supply_auxiliary.replay import (
    ReceiptBackfill, Replay, targets_from_observations,
)
from beer_game.experiments.local_supply_auxiliary.train import COMMON
from beer_game.experiments.phase2.cases import CASES, simulator_config
from beer_game.experiments.phase2.datasets import generate
from beer_game.experiments.phase2.scalar import BenchmarkGame


class ScriptedGame(BenchmarkGame):
    """A fixed action-index trace without constructing a TensorFlow graph."""

    def getAction(self, k):
        if self.players[k].compTypeTest == 'srdqn':
            self.players[k].action = np.eye(self.config.actionListLen)[self.indices[self.curTime, k]]
        else:
            super().getAction(k)


def scripted_game(case, horizon, policies=('B',) * 4):
    config = simulator_config(case, protocol={**COMMON, 'horizon': horizon}, policies=policies)
    game = ScriptedGame(config)
    game.period_shipments = np.zeros(4)
    return game


class ScalarBenchmarkTests(unittest.TestCase):
    def test_fixed_orders_and_all_bs_conserve_flow_and_check_observations(self):
        horizon = 22
        for case, spec in CASES.items():
            for force in (False, True):
                with self.subTest(case=case, force=force):
                    game = scripted_game(case, horizon)
                    config = game.config
                    self.assertEqual(config.leadRecOrderUp, [2, 2, 2, 0])
                    self.assertEqual(config.leadRecItemUp, [2, 2, 2, 4 if spec.demand == 'basic' else 3])
                    self.assertEqual(config.nodes[-1], config.actionListLen)
                    players = game.players
                    if force:
                        for player in players:
                            player.compTypeTest = 'srdqn'
                    game.indices = np.resize([0, config.actionListLen - 1], (horizon, 4))
                    demand = generate(spec.demand, 1, horizon, 17)[0]
                    game.resetGame(demand, 'test')
                    opening_oo = [4 * spec.pipeline] * 3
                    opening_oo.append(config.leadRecItemUp[3] * spec.pipeline)
                    np.testing.assert_array_equal([p.IL for p in players], [spec.inventory] * 4)
                    np.testing.assert_array_equal([p.OO for p in players], opening_oo)
                    for t in range(horizon):
                        il = np.array([p.IL for p in players])
                        oo = np.array([p.OO for p in players])
                        ao = np.array([demand[t], *(p.AO[t] for p in players[1:])])
                        receipt = np.array([p.AS[t] for p in players])
                        previous = np.array([p.AS[t - 1] for p in players])
                        for i, p in enumerate(players):
                            np.testing.assert_array_equal(p.getCurState(t), (
                                max(-il[i], 0), max(il[i], 0), oo[i],
                                receipt[i] if spec.current_receipt else previous[i], ao[i],
                            ))
                        prev_cost = game.episode_cost.copy()
                        game.handelAction()
                        order = np.array([p.hist2[-1][5] for p in players])
                        if force:
                            choices = np.array(config.actionList)[game.indices[t]]
                            expected = choices if config.fixedAction else np.maximum(0, ao + choices)
                        else:
                            expected = np.maximum(0, np.asarray(spec.base_stock) - il - oo + ao)
                        np.testing.assert_array_equal(order, expected)
                        for i in range(3):
                            self.assertEqual(players[i + 1].AO[t + config.leadRecOrderUp[i]], order[i])
                        game.next()
                        shipment = np.minimum(np.maximum(0, il) + receipt, np.maximum(0, -il) + ao)
                        np.testing.assert_array_equal(game.period_shipments, shipment)
                        for i in range(3):
                            self.assertEqual(players[i].AS[t + config.leadRecItemUp[i]], shipment[i + 1])
                        self.assertEqual(players[3].AS[t + config.leadRecItemUp[3]], order[3])
                        new_il = il + receipt - ao
                        np.testing.assert_array_equal([p.IL for p in players], new_il)
                        np.testing.assert_array_equal([p.OO for p in players], oo + order - receipt)
                        outstanding = np.array([p.AS[t + 1:].sum() for p in players])
                        outstanding[:3] += [p.AO[t + 1:].sum() + max(0, -p.IL) for p in players[1:]]
                        np.testing.assert_array_equal([p.OO for p in players], outstanding)
                        np.testing.assert_array_equal(game.episode_cost - prev_cost,
                            np.maximum(0, new_il) * spec.holding + np.maximum(0, -new_il) * spec.shortage)
                        for p in players:
                            np.testing.assert_array_equal(p.nextObservation, p.getCurState(t + 1))

    def test_actual_receipts_feed_terminal_masked_auxiliary_targets(self):
        horizon = 18
        game = scripted_game('normal', horizon)
        replay = Replay(2 * horizon, (10, 5), 11, True)
        backfill = ReceiptBackfill()
        for episode in range(2):
            game.resetGame(generate('normal', 1, horizon, episode)[0], 'test')
            warehouse = game.players[1]
            observations = [warehouse.getCurState(0)]
            receipts = []
            for t in range(horizon):
                game.handelAction()
                game.next()
                receipts.append(warehouse.AS[t])
                observations.append(warehouse.nextObservation)
                history = np.repeat(observations[-2][None], 10, axis=0)
                replay.append(history, np.eye(11)[0], 0, history, t == horizon - 1)
                backfill.observe(replay, observations[-1], t == horizon - 1)
            np.testing.assert_array_equal(np.asarray(observations)[1:, 3], receipts)
            target, mask = targets_from_observations(np.asarray([observations]))
            block = slice(episode * horizon, (episode + 1) * horizon)
            np.testing.assert_array_equal(replay.target[block], target[0])
            np.testing.assert_array_equal(replay.mask[block], mask)
            np.testing.assert_array_equal(mask.sum(axis=0), [horizon - 4, horizon - 8])
            for t in range(horizon):
                for head, (start, end) in enumerate(((1, 4), (5, 8))):
                    self.assertEqual(mask[t, head], t + end < horizon)
                    if mask[t, head]:
                        self.assertEqual(target[0, t, head], sum(receipts[t + start:t + end + 1]))


if __name__ == '__main__':
    unittest.main()
