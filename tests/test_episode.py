import unittest

import numpy as np

from beer_game.simulator.config import parser, update_config
from beer_game.simulator.game import clBeerGame


class RecordingBrain:
    def __init__(self):
        self.replayMemory = []

    def setInitState(self, observation):
        self.initial_observation = observation.copy()

    def getDNNAction(self, play_type):
        return np.eye(5)[2]

    def train(self, next_observation, action, reward, terminal, play_type):
        self.replayMemory.append([None, action, reward, next_observation, terminal])


class EpisodeTest(unittest.TestCase):
    def test_period_count_terminal_and_unscaled_system_cost(self):
        config = update_config(parser.parse_args([
            '--gameConfig=4', '--TLow=3', '--TUp=3', '--Ttest=3',
            '--ifUsedistTotReward=false', '--ASInit2=1',
        ]))
        config.agentTypes[1] = 'bs'
        game = clBeerGame(config)
        warehouse = game.players[1]
        warehouse.compTypeTrain = 'srdqn'
        warehouse.brain = RecordingBrain()

        game.playGame(np.array([1, 2, 0]), 'train')

        self.assertEqual(game.curTime, 3)
        self.assertEqual(game.totIterPlayed, 3)
        self.assertEqual([entry[4] for entry in warehouse.brain.replayMemory], [False, False, True])
        self.assertEqual(warehouse.brain.initial_observation[2], 2)
        expected_cost = []
        for player in game.players:
            end_inventory = [row[1] for row in player.hist[1:]] + [player.IL]
            expected_cost.append(sum(
                player.c_h * max(inventory, 0) + player.c_p * max(-inventory, 0)
                for inventory in end_inventory
            ))
        np.testing.assert_array_equal(game.episode_cost, expected_cost)

        game.playGame(np.array([1, 2, 0]), 'test')
        self.assertEqual(game.curTime, 3)
        self.assertEqual(game.totIterPlayed, 3)


    def test_inventory_pipeline_and_observation_timing(self):
        config = update_config(parser.parse_args([
            '--gameConfig=4', '--Ttest=12', '--ASInit2=1',
        ]))
        config.agentTypes = ['bs'] * 4
        game = clBeerGame(config)
        demand = np.tile([2, 0, 1], 4)
        game.resetGame(demand, 'test')
        for t in range(game.T):
            opening = [(p.IL, p.OO) for p in game.players]
            game.handelAction()
            rows = np.asarray([p.hist2[-1] for p in game.players])
            game.next()
            for stage, player in enumerate(game.players):
                il, oo = opening[stage]
                self.assertGreaterEqual(rows[stage, 5], 0)
                self.assertEqual(player.IL, il + player.AS[t] - player.AO[t])
                self.assertEqual(player.OO, oo + rows[stage, 5] - player.AS[t])
                pipeline = sum(player.AS[t + 1:])
                if stage < 3:
                    upstream = game.players[stage + 1]
                    pipeline += sum(upstream.AO[t + 1:]) + max(0, -upstream.IL)
                self.assertEqual(player.OO, pipeline)
                self.assertEqual(player.nextObservation[3], player.AS[t])
                self.assertEqual(player.nextObservation[4], player.AO[t + 1])

    def test_discounted_rewards_and_end_of_episode_replay_correction(self):
        config = update_config(parser.parse_args([
            '--gameConfig=4', '--TLow=3', '--TUp=3', '--Ttest=3',
        ]))
        config.agentTypes = ['bs'] * 4
        game = clBeerGame(config)
        warehouse = game.players[1]
        warehouse.compTypeTrain = 'srdqn'
        warehouse.brain = RecordingBrain()
        game.playGame(np.array([2, 2, 2]), 'train')

        for player in game.players:
            raw = np.asarray([row[-2] for row in player.hist2])
            self.assertAlmostEqual(player.cumReward, raw @ config.gamma ** np.arange(2, -1, -1))
        correction = config.distCoeff * (sum(
            p.cumReward for p in game.players if p is not warehouse
        ) + 0.1) / 9
        raw = np.asarray([row[-2] for row in warehouse.hist2])
        np.testing.assert_allclose([row[2] for row in warehouse.brain.replayMemory], raw + correction)


if __name__ == '__main__':
    unittest.main()
