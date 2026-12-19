"""Aligned physical and legacy metrics from one validation-only rollout."""
import numpy as np

from beer_game.experiments.phase2.batched import BatchGame
from beer_game.experiments.phase2.scalar import evaluation_partner_seed
from beer_game.simulator.layout import COMBINATIONS, WAREHOUSE


CONDITIONS = (*COMBINATIONS, 'RRR')
LEGACY_GAMMA = .99
LEGACY_SCALE = 200.
PRIMARY_HORIZON = 100
LEGACY_HORIZON = 101


def evaluate(config, paths, brain=None, conditions=CONDITIONS):
    if paths.ndim != 2 or paths.shape[1] != LEGACY_HORIZON:
        raise ValueError('Legacy evaluation needs exactly 101 demand periods')
    path_count = len(paths)
    path_ids = np.tile(np.arange(path_count), len(conditions))
    partners = np.repeat(conditions, path_count)
    stages = [label[:WAREHOUSE] + 'B' + label[WAREHOUSE:] for label in partners]
    seed = [evaluation_partner_seed(i) for i in path_ids]
    game = BatchGame(config, np.tile(paths.T, (1, len(conditions))), stages, seed)
    histories = np.repeat(game.observe()[:, WAREHOUSE, None, :], config.multPerdInpt, axis=1)
    holding = np.zeros((len(stages), 4))
    backlog = np.zeros_like(holding)
    legacy = np.zeros_like(holding)
    for period in range(1, LEGACY_HORIZON + 1):
        action = None if brain is None else brain.action_scores(histories).argmax(axis=1)
        step = game.step(WAREHOUSE, action)
        legacy *= LEGACY_GAMMA
        legacy += step.cost / LEGACY_SCALE
        if period <= PRIMARY_HORIZON:
            holding += game.holding * np.maximum(0, game.il)
            backlog += game.shortage * np.maximum(0, -game.il)
        if period == PRIMARY_HORIZON:
            legacy_100 = legacy.copy()
        histories[:, :-1] = histories[:, 1:]
        histories[:, -1] = game.observe()[:, WAREHOUSE]
    return {'path_id': path_ids, 'partners': partners,
            'physical_100': (holding + backlog).sum(axis=1) / PRIMARY_HORIZON,
            'holding_100': holding / PRIMARY_HORIZON, 'backlog_100': backlog / PRIMARY_HORIZON,
            'legacy_100': legacy_100.sum(axis=1), 'legacy_101': legacy.sum(axis=1)}
