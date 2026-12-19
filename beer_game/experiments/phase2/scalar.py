"""Policy and observation adapters for the existing scalar physical simulator."""
import numpy as np

from beer_game.experiments.local_supply_auxiliary.model import SupplyDQN
from beer_game.simulator.agent import Agent
from beer_game.simulator.game import clBeerGame


def chosen_order(config, incoming, index):
    choice = np.asarray(config.actionList)[index]
    if config.fixedAction:
        return choice
    return np.maximum(0, incoming + config.action_step * choice)


def random_actions(config, horizon, seed):
    return np.random.default_rng(seed).integers(config.actionListLen, size=(horizon, config.NoAgent))


def evaluation_partner_seed(path_id):
    return 2026121919, int(path_id)


class BenchmarkAgent(Agent):
    customer_demand = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.config.demandDistribution == 0:
            # The stored upper bound is exclusive. Appendix B uses the actual demand mean.
            self.a_b = (self.config.demandLow + self.config.demandUp - 1) / 2
            self.b_b = self.a_b * (
                self.config.leadRecOrderUp[self.agentNum] + self.config.leadRecItemUp[self.agentNum]
            )

    def getCurState(self, t):
        observation = super().getCurState(t)
        if self.customer_demand is not None:
            observation[-1] = self.customer_demand[t] if t < self.T else 0
        return observation

    def actionValue(self, curTime, playType):
        policy = self.compTypeTrain if playType == 'train' else self.compTypeTest
        index = np.argmax(self.action)
        if policy in ('srdqn', 'rnd'):
            return chosen_order(self.config, self.AO[curTime], index)
        return self.config.actionListOpt[index]


class BenchmarkGame(clBeerGame):
    partner_seed = 0

    def createAgent(self):
        config = self.config
        return [
            BenchmarkAgent(i, config.ILInit[i], config.AOInit, config.ASInit[i],
                           config.c_h[i], config.c_p[i], config.eta[i],
                           policy, config, brain_factory=SupplyDQN)
            for i, policy in enumerate(config.agentTypes)
        ]

    def resetGame(self, demand, playType):
        self.players[0].customer_demand = demand
        super().resetGame(demand, playType)
        self.random_actions = random_actions(self.config, self.T, self.partner_seed)

    def getAction(self, k):
        player = self.players[k]
        policy = player.compTypeTrain if self.playType == 'train' else player.compTypeTest
        if policy == 'rnd':
            player.action = np.zeros(self.config.actionListLen)
            player.action[self.random_actions[self.curTime, k]] = 1
        else:
            super().getAction(k)
