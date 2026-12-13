"""Paired summaries for probes, factual action costs and ranking stability."""
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from beer_game.experiments.partner_diagnostics.report import auc_interval, intervals
from .shared import SEED

BOOTSTRAP_SEED = SEED + 11


def with_ci(columns, path):
    labels = tuple(columns)
    point, interval = intervals(np.column_stack(tuple(columns.values())), path, BOOTSTRAP_SEED)
    return {field: value for k, name in enumerate(labels)
            for field, value in zip((name, f'{name}_lo', f'{name}_hi'),
                                    (point[k], interval[0, k], interval[1, k]), strict=True)}


def classification(y, p, path, auc_ci=False):
    correct = (p >= .5) == y
    scores = with_ci({'accuracy': correct}, path)
    scores.update(roc_auc=roc_auc_score(y, p), log_loss=log_loss(y, p, labels=[0, 1]))
    auc_ci_values = auc_interval(y, p, path, BOOTSTRAP_SEED) if auc_ci else ('', '')
    return {**scores, 'roc_auc_lo': auc_ci_values[0], 'roc_auc_hi': auc_ci_values[1]}


def action_ranking(cost, orders, budget):
    """Compare independent estimates at equal budget for both B and S."""
    _, unique = np.unique(orders, return_index=True)
    half = cost.shape[-1] // 2
    if budget > half:
        raise ValueError('Budget is larger than either independent sample')
    first = cost[:, unique, :budget].mean(axis=-1)
    second = cost[:, unique, half:half + budget].mean(axis=-1)
    minima_first = first == first.min(axis=-1, keepdims=True)
    minima_second = second == second.min(axis=-1, keepdims=True)
    top_overlap = (minima_first & minima_second).any(axis=-1)
    # Pair signs include ties as a separate relation. A single feasible quantity is vacuously stable.
    left, right = np.triu_indices(len(unique), k=1)
    first_sign = np.sign(first[:, left] - first[:, right])
    second_sign = np.sign(second[:, left] - second[:, right])
    agreement = (first_sign == second_sign).mean(axis=-1) if len(left) else np.ones(2)
    return float(top_overlap.mean()), float(agreement.mean())
