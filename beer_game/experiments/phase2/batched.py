"""Fixed-delay batch evaluator for the Phase 2 scalar game."""
from argparse import Namespace
from dataclasses import dataclass

import numpy as np

from beer_game.experiments.local_supply_auxiliary.replay import targets_from_observations

from .scalar import BenchmarkGame, chosen_order, evaluation_partner_seed, random_actions


@dataclass(frozen=True)
class Period:
    order: np.ndarray
    arrival_order: np.ndarray
    receipt: np.ndarray
    shipment: np.ndarray
    cost: np.ndarray


class BatchGame:
    def __init__(self, config, demand, policies, random_seeds):
        self.config = config
        self.horizon, lanes = demand.shape
        self.time = 0
        self.policies = np.asarray([list(labels) for labels in policies])
        if self.policies.shape != (lanes, 4) or not np.isin(self.policies, list('BSR')).all():
            raise ValueError('Expected one four-stage B/S/R policy assignment per path')
        if len(random_seeds) != lanes:
            raise ValueError('Expected one random seed per path')
        if (config.leadRecOrderLow != config.leadRecOrderUp
                or config.leadRecItemLow != config.leadRecItemUp
                or min(config.leadRecOrderUp[:3]) < 1 or min(config.leadRecItemUp) < 1):
            raise ValueError('The benchmark batch evaluator requires fixed positive physical delays')
        self.random_indices = {
            i: random_actions(config, self.horizon, random_seeds[i])
            for i in np.flatnonzero((self.policies == 'R').any(axis=1))
        }
        self.order_delay = np.asarray(config.leadRecOrderUp)
        self.ship_delay = np.asarray(config.leadRecItemUp)
        self.il = np.broadcast_to(np.asarray(config.ILInit, dtype=float), (lanes, 4)).copy()
        shape = (self.horizon + max(self.order_delay.max(), self.ship_delay.max()) + 1, lanes, 4)
        self.ao = np.zeros(shape)
        self.as_ = np.zeros(shape)
        self.ao[:self.horizon, :, 0] = demand
        for stage in range(4):
            self.as_[:self.ship_delay[stage], :, stage] = config.ASInit[stage]
        for stage in range(3):
            self.ao[:config.leadRecOrderUp_aux[stage], :, stage + 1] = config.AOInit[stage]
        self.oo = self.as_.sum(axis=0)
        self.oo[:, :3] += self.ao[:, :, 1:].sum(axis=0)
        # Read the exact scalar fixed-policy targets without building a learner.
        reference = BenchmarkGame(Namespace(**{**vars(config), 'agentTypes': ['bs'] * 4}))
        self.bs = np.array([p.bsBaseStock for p in reference.players])
        self.sterman_il = np.array([p.a_b for p in reference.players])
        self.sterman_oo = np.array([p.b_b for p in reference.players])
        self.holding, self.shortage = np.asarray(config.c_h), np.asarray(config.c_p)

    def observe(self):
        t = self.time
        receipt = self.as_[t if self.config.if_use_AS_t_plus_1 else t - 1]
        return np.stack((np.maximum(0, -self.il), np.maximum(0, self.il), self.oo,
                         receipt, self.ao[t]), axis=-1).astype(np.float32)

    def step(self, role=None, action=None):
        t = self.time
        incoming = self.ao[t]
        receipt = self.as_[t]
        base = self.bs - (self.il + self.oo - incoming)
        sterman = np.rint(incoming + self.config.alpha_b * (self.il - self.sterman_il)
                          + self.config.betta_b * (self.oo - self.sterman_oo))
        order = np.clip(np.where(self.policies == 'S', sterman, base),
                        0, self.config.actionListOpt[-1])
        for lane, indices in self.random_indices.items():
            np.copyto(order[lane], chosen_order(self.config, incoming[lane], indices[t]),
                      where=self.policies[lane] == 'R')
        if action is not None:
            order[:, role] = chosen_order(self.config, incoming[:, role], action)
        shipment = np.minimum(np.maximum(0, self.il) + receipt, np.maximum(0, -self.il) + incoming)
        stages = np.arange(3)
        self.ao[t + self.order_delay[:3], :, stages + 1] += order[:, :3].T
        self.as_[t + self.ship_delay[:3], :, stages] += shipment[:, 1:].T
        self.as_[t + self.ship_delay[3], :, 3] += order[:, 3]
        self.il += receipt - incoming
        self.oo += order - receipt
        self.time += 1
        cost = self.holding * np.maximum(0, self.il) + self.shortage * np.maximum(0, -self.il)
        return Period(order, incoming, receipt, shipment, cost)


def evaluate(config, demand, conditions, role, brain=None, *, capture=False):
    """Condition-major evaluation with per-path Random traces shared across runs."""
    n_paths, horizon = demand.shape
    path_ids = np.tile(np.arange(n_paths), len(conditions))
    combinations = np.repeat(conditions, n_paths)
    if role is None:
        policies = ['BBBB'] * len(path_ids)
    else:
        policies = [label[:role] + 'B' + label[role:] for label in combinations]
    random_seeds = [evaluation_partner_seed(i) for i in path_ids]
    game = BatchGame(config, np.tile(demand.T, (1, len(conditions))), policies, random_seeds)
    costs = np.zeros((len(path_ids), 4))
    auxiliary = brain is not None and brain.auxiliary and capture
    if brain is not None:
        history = np.repeat(game.observe()[:, role, None, :], config.multPerdInpt, axis=1)
    if auxiliary:
        observations = [history[:, -1].copy()]
        predictions = []
    for _ in range(horizon):
        choice = None
        if auxiliary:
            scores, prediction = brain.frozen_outputs(history)
            predictions.append(prediction)
            choice = scores.argmax(axis=1)
        elif brain is not None:
            choice = brain.action_scores(history).argmax(axis=1)
        costs += game.step(role, choice).cost
        if brain is not None:
            history[:, :-1] = history[:, 1:]
            history[:, -1] = game.observe()[:, role]
        if auxiliary:
            observations.append(history[:, -1].copy())
    result = {
        'stage_cost': costs / horizon, 'cost': costs.sum(axis=1) / horizon,
        'partners': combinations, 'path_id': path_ids,
    }
    if auxiliary:
        target, mask = targets_from_observations(np.stack(observations, axis=1))
        result.update(prediction=np.stack(predictions, axis=1), target=target, mask=mask)
    if not np.isfinite(result['cost']).all() or auxiliary and not np.isfinite(result['prediction']).all():
        raise FloatingPointError('Non-finite benchmark evaluation')
    return result
