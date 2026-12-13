"""Batched RQ1 replay with an explicit opening-period snapshot.

The scalar simulator is the reference. This stepper implements its physical
transition for positive interstage delays and the uniform-demand RQ1 settings.
"""
from argparse import Namespace
from contextlib import contextmanager
from dataclasses import dataclass
import json
import random
from tempfile import TemporaryDirectory

import numpy as np

from beer_game.evaluation.summarize import validation_costs
from beer_game.experiments.demand import file_hash
from beer_game.simulator.config import parser, update_config
from beer_game.simulator.game import clBeerGame
from beer_game.simulator.layout import PARTNERS, WAREHOUSE
from beer_game.simulator.warehouse import WarehouseGame

FEATURES = ('backlog', 'on_hand', 'outstanding_orders', 'previous_receipt', 'arrival_order')
HISTORY = 10
BASE_STOCK = 'base_stock'
MIXED = 'mixed'


def simulator_config(seed, horizon):
    return update_config(parser.parse_args([
        '--gameConfig=4', f'--seed={seed}', f'--TLow={horizon}', f'--TUp={horizon}',
        f'--Ttest={horizon}',
    ]))


def sterman_flags(combinations):
    result = np.zeros((len(combinations), 4), dtype=bool)
    result[:, PARTNERS] = [[label == 'S' for label in combo] for combo in combinations]
    return result


class Rules:
    def __init__(self, config):
        if (config.NoAgent != 4 or config.demandDistribution != 0 or config.fixedAction
                or not config.ifUseASAO or config.if_use_AS_t_plus_1 or config.ifUseActionInD
                or config.multPerdInpt != HISTORY or min(config.leadRecOrderLow[:3]) < 1
                or min(config.leadRecItemLow) < 1 or config.leadRecOrderUp[3] != 0
                or config.actionListOpt != list(range(config.actionListLenOpt))):
            raise ValueError('Unsupported RQ1 diagnostic configuration')
        self.config = config
        self.low = np.array([*config.leadRecOrderLow, *config.leadRecItemLow])
        self.high = np.array([*config.leadRecOrderUp, *config.leadRecItemUp])
        self.max_delay = int(self.high.max())
        self.adjustments = np.asarray(config.actionList) * config.action_step
        self.max_fixed_order = config.actionListOpt[-1]
        # Obtain fixed-policy parameters from the same Agent constructor as the scalar game.
        reference = clBeerGame(Namespace(**{**vars(config), 'agentTypes': ['bs'] * 4}))
        self.target = np.array([p.bsBaseStock for p in reference.players])
        self.sterman_il = np.array([p.a_b for p in reference.players])
        self.sterman_oo = np.array([p.b_b for p in reference.players])

    def lead_events(self, horizon, seeds):
        """Return [time, event, lane], using the scalar game draw order."""
        if np.array_equal(self.low, self.high):
            return np.broadcast_to(self.low[None, :, None], (horizon, 8, len(seeds)))
        draws = np.empty((horizon, 8, len(seeds)), dtype=np.int16)
        # Order draws k=0..3. Then Manufacturer supply and shipments k=2..0.
        draw_order = (0, 1, 2, 3, 7, 6, 5, 4)
        for lane, seed in enumerate(seeds):
            rng = random.Random(int(seed))
            for t in range(horizon):
                for index in draw_order:
                    draws[t, index, lane] = rng.randint(int(self.low[index]), int(self.high[index]))
        return draws


@dataclass(frozen=True)
class Snapshot:
    time: int
    il: np.ndarray
    oo: np.ndarray
    ao: np.ndarray
    shipments: np.ndarray
    history: np.ndarray
    sterman: np.ndarray


@dataclass(frozen=True)
class Period:
    order: np.ndarray
    arrival_order: np.ndarray
    receipt: np.ndarray
    shipment: np.ndarray
    cost: np.ndarray


class Simulation:
    def __init__(self, rules, demand, lead_events, snapshot):
        self.rules = rules
        self.demand = demand
        self.lead_events = lead_events
        self.time = snapshot.time
        self.il, self.oo = snapshot.il.copy(), snapshot.oo.copy()
        self.sterman = snapshot.sterman.copy()
        self.history = snapshot.history.copy()
        self.lanes = np.arange(demand.shape[1])
        shape = (len(demand) + rules.max_delay + 1, 4, len(self.lanes))
        self.ao = np.zeros(shape)
        self.shipments = np.zeros(shape)
        stop = self.time + rules.max_delay
        self.ao[self.time:stop] = snapshot.ao
        self.shipments[self.time:stop] = snapshot.shipments

    @classmethod
    def start(cls, rules, demand, lead_events, sterman):
        config = rules.config
        n = demand.shape[1]
        il = np.repeat(np.asarray(config.ILInit, dtype=float)[:, None], n, axis=1)
        ao = np.zeros((rules.max_delay, 4, n))
        shipments = np.zeros_like(ao)
        for stage in range(4):
            shipments[:config.leadRecItemUp[stage], stage] = config.ASInit[stage]
            if stage:
                ao[:config.leadRecOrderUp_aux[stage - 1], stage] = config.AOInit[stage - 1]
        oo = shipments.sum(axis=0)
        oo[:3] += ao[:, 1:].sum(axis=0)
        observation = cls.observe(il, oo, np.zeros(n), ao[0, WAREHOUSE])
        history = np.repeat(observation[:, None, :], HISTORY, axis=1)
        snapshot = Snapshot(0, il, oo, ao, shipments, history, sterman)
        return cls(rules, demand, lead_events, snapshot)

    def snapshot(self, lanes):
        pending = slice(self.time, self.time + self.rules.max_delay)
        return Snapshot(self.time, self.il[:, lanes].copy(), self.oo[:, lanes].copy(),
                        self.ao[pending, :, lanes].copy(), self.shipments[pending, :, lanes].copy(),
                        self.history[lanes].copy(), self.sterman[lanes].copy())

    @staticmethod
    def observe(il, oo, previous_receipt, arrival_order):
        stock = il[WAREHOUSE]
        return np.column_stack((np.maximum(0, -stock), np.maximum(0, stock), oo[WAREHOUSE],
                                previous_receipt, arrival_order)).astype(np.float32)

    def step(self, mixed_action=None, forced_adjustment=None):
        """Execute one period. A forced first adjustment overrides the Warehouse policy."""
        rules, t = self.rules, self.time
        config = rules.config
        ao = self.ao[t]
        ao[0] += self.demand[t]
        base = rules.target[:, None] - (self.il + self.oo - ao)
        # The native nearest-grid argmin picks the smaller integer at a half-unit tie.
        base = np.ceil(base - .5)
        sterman = np.rint(ao + np.asarray(config.alpha_b)[:, None] * (self.il - rules.sterman_il[:, None])
                         + np.asarray(config.betta_b)[:, None] * (self.oo - rules.sterman_oo[:, None]))
        order = np.clip(np.where(self.sterman.T, sterman, base), 0, rules.max_fixed_order)
        if forced_adjustment is not None:
            order[WAREHOUSE] = np.maximum(0, ao[WAREHOUSE] + forced_adjustment)
        elif mixed_action is not None:
            order[WAREHOUSE] = np.maximum(0, ao[WAREHOUSE] + rules.adjustments[mixed_action(self.history)])
        leads = self.lead_events[t]
        self.oo += order
        for stage in range(3):
            self.ao[t + leads[stage], stage + 1, self.lanes] += order[stage]
        self.shipments[t + leads[7], 3, self.lanes] += order[3]
        receipt = self.shipments[t]
        shipment = np.minimum(np.maximum(0, self.il) + receipt, np.maximum(0, -self.il) + ao)
        for downstream in range(3):
            self.shipments[t + leads[4 + downstream], downstream, self.lanes] += shipment[downstream + 1]
        self.il += receipt - ao
        self.oo -= receipt
        cost = (np.maximum(0, self.il) * np.asarray(config.c_h)[:, None]
                + np.maximum(0, -self.il) * np.asarray(config.c_p)[:, None])
        self.time += 1
        self.history[:, :-1] = self.history[:, 1:]
        self.history[:, -1] = self.observe(self.il, self.oo, receipt[WAREHOUSE], self.ao[t + 1, WAREHOUSE])
        return Period(order, ao, receipt, shipment, cost)


def checkpoint_info(directory):
    saved = json.loads((directory / 'config.json').read_text())
    run = saved['run']
    if (run['model'], run['partners'], run['validation_only']) != ('mixed', 'mixed', True):
        raise ValueError('Expected a validation-only Mixed SRDQN run')
    summary = json.loads((directory / 'summary.json').read_text())
    costs = validation_costs(directory, run)
    best = min(costs, key=costs.get)
    if best != summary['best_episode']:
        raise ValueError(f'{directory}: checkpoint was not selected by validation')
    files = sorted(directory.glob('best.data-*'))
    if not files:
        raise FileNotFoundError(f'{directory}/best.data-*')
    files += [directory / name for name in ('best.index', 'config.json', 'validation.csv', 'summary.json')]
    return {'directory': str(directory), 'training_seed': run['seed'], 'best_episode': best,
            'validation_cost': costs[best], 'files_sha256': {p.name: file_hash(p) for p in files}}


@contextmanager
def frozen_policy(directory, threads):
    if directory is None:
        yield None
        return
    saved = json.loads((directory / 'config.json').read_text())['simulator']
    with TemporaryDirectory() as scratch:
        config = Namespace(**{**saved, 'model_dir': scratch, 'number_cpu_active': threads})
        game = WarehouseGame(config)
        brain = game.players[WAREHOUSE].brain
        try:
            brain.saver.restore(brain.session, str(directory.resolve() / 'best'))

            def choose(history):
                return np.argmax(brain.session.run(brain.QValue, {brain.stateInput: history}), axis=1)

            yield choose
        finally:
            brain.train_writer.close()
            brain.session.close()
