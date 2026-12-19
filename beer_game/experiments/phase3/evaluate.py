"""Validation policies with physical, legacy, supply and operational metrics."""
import numpy as np

from beer_game.experiments.calibration.metrics import (
    CONDITIONS, LEGACY_GAMMA, LEGACY_HORIZON, LEGACY_SCALE, PRIMARY_HORIZON,
)
from beer_game.experiments.phase2.batched import BatchGame
from beer_game.experiments.phase2.scalar import evaluation_partner_seed
from beer_game.simulator.layout import WAREHOUSE

from .targets import receipt_targets


def validation(config, paths, brain, *, trace=False):
    if paths.shape[1] != LEGACY_HORIZON:
        raise ValueError('Expected the Phase 2.5 101-period validation panel')
    n = len(paths)
    ids = np.tile(np.arange(n), len(CONDITIONS))
    partners = np.repeat(CONDITIONS, n)
    labels = [label[0] + 'B' + label[1:] for label in partners]
    game = BatchGame(config, np.tile(paths.T, (1, len(CONDITIONS))), labels,
                     [evaluation_partner_seed(i) for i in ids])
    history = np.repeat(game.observe()[:, WAREHOUSE, None, :], config.multPerdInpt, axis=1)
    holding = np.zeros((len(ids), 4))
    backlog = np.zeros_like(holding)
    discount = np.zeros_like(holding)
    operations = np.zeros((len(ids), 5))
    receipts, predictions, histories = [], [], []
    auxiliary = brain is not None and brain.auxiliary
    for t in range(LEGACY_HORIZON):
        if auxiliary and t < PRIMARY_HORIZON:
            scores, prediction = brain.frozen_outputs(history)
            predictions.append(prediction)
        elif brain is not None:
            scores = brain.action_scores(history)
        if trace and t < PRIMARY_HORIZON:
            histories.append(history.copy())
        action = None if brain is None else scores.argmax(axis=1)
        step = game.step(WAREHOUSE, action)
        discount *= LEGACY_GAMMA
        discount += step.cost / LEGACY_SCALE
        if t < PRIMARY_HORIZON:
            holding += game.holding * np.maximum(0, game.il)
            backlog += game.shortage * np.maximum(0, -game.il)
            stock = game.il[:, WAREHOUSE]
            q = step.order[:, WAREHOUSE]
            receipt = step.receipt[:, WAREHOUSE]
            operations += np.column_stack((np.maximum(0, stock), np.maximum(0, -stock), q, q ** 2, receipt))
            if auxiliary or trace:
                receipts.append(receipt.copy())
        if t + 1 == PRIMARY_HORIZON:
            legacy_100 = discount.sum(axis=1)
        history[:, :-1] = history[:, 1:]
        history[:, -1] = game.observe()[:, WAREHOUSE]
    operations /= PRIMARY_HORIZON
    operations[:, 3] -= operations[:, 2] ** 2
    data = {
        'path_id': ids, 'partners': partners, 'physical_100': (holding + backlog).sum(axis=1) / PRIMARY_HORIZON,
        'holding_100': holding / PRIMARY_HORIZON, 'backlog_100': backlog / PRIMARY_HORIZON,
        'legacy_100': legacy_100, 'legacy_101': discount.sum(axis=1), 'operations': operations,
    }
    if auxiliary:
        receipt = np.stack(receipts, axis=1)
        prediction = np.stack(predictions, axis=1)
        target, mask = receipt_targets(receipt, brain.variant.windows)
        mean, scale = brain.session.run([brain.mean, brain.scale])
        for j in range(target.shape[-1]):
            error = prediction[:, mask[:, j], j] - target[:, mask[:, j], j]
            data[f'rmse_{j}'] = np.sqrt(np.mean(error ** 2, axis=1))
            data[f'nrmse_{j}'] = data[f'rmse_{j}'] / scale[j]
            data[f'predicted_{j}'] = prediction[:, mask[:, j], j].mean(axis=1)
        data.update(normalizer_mean=mean, normalizer_scale=scale)
    if trace:
        data.update(history=np.stack(histories, axis=1), receipts=np.stack(receipts, axis=1))
    return data
