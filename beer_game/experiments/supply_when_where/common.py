"""Identifiers, reproducible CSV output and seed-level statistics."""
import csv

import numpy as np
from scipy.stats import t as student_t

from beer_game.experiments.partner_diagnostics.data import atomic_write
from beer_game.simulator.layout import COMBINATIONS, STAGES

METHODS = ('mixed', 'supply_matched', 'supply_joint', 'supply_detached')
SEEDS = (4, 5, 6, 7, 8)
CONTRASTS = (('supply_joint', 'supply_matched'), ('supply_joint', 'mixed'),
             ('supply_joint', 'supply_detached'), ('supply_matched', 'mixed'))
PARTNERS = ('retailer', 'distributor', 'manufacturer')
COSTS = ('cost', *STAGES)
OP_MOMENTS = ('warehouse_holding', 'warehouse_backlog', 'mean_order', 'mean_squared_order', 'mean_receipt')
METRICS = (*COSTS, 'warehouse_holding', 'warehouse_backlog', 'mean_order', 'order_variance', 'mean_receipt')
PRIOR = 'logs/local_supply_auxiliary'
BASE = '76051dbfdaf12d2ed75f88fad07ff1240937f64e'


def csv_rows(path):
    with path.open(newline='') as file:
        return list(csv.DictReader(file))


def csv_output(path, rows):
    def emit(file):
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    atomic_write(path, emit)


def read_npz(path):
    with np.load(path, allow_pickle=False) as file:
        return dict(file)


def estimate(values):
    n = len(values)
    mean, sd = np.mean(values, axis=0), np.std(values, axis=0, ddof=1)
    radius = student_t.ppf(.975, n - 1) * sd / np.sqrt(n)
    return mean, sd, mean - radius, mean + radius


def model_pairs(values):
    for i, method in enumerate(METHODS):
        yield method, '', values[i], None
    for method, reference in CONTRASTS:
        a, b = METHODS.index(method), METHODS.index(reference)
        yield method, reference, values[a] - values[b], values[b]


def summarize(values, names, context, *, contrast_only=False, ranking_metric='cost', primary=False):
    """Values have axes method, paired learning seed, metric."""
    rows = []
    index = names.index(ranking_metric)
    for method, reference, by_seed, baseline in model_pairs(values):
        if contrast_only and not reference:
            continue
        priority = 'primary' if (primary and reference and method == 'supply_joint'
                                 and reference in ('mixed', 'supply_matched')) else 'exploratory'
        common = {**context, 'method': method, 'reference': reference, 'priority': priority}
        mean, sd, low, high = estimate(by_seed)
        rows.append({**common, 'seed': 'all', 'n_seeds': len(SEEDS),
                     'reference_value': baseline[:, index].mean() if baseline is not None else '',
                     'negative_seeds': int((by_seed[:, index] < 0).sum()) if reference else '',
                     **{key: value for j, name in enumerate(names)
                        for key, value in zip((name, f'{name}_sd', f'{name}_lo', f'{name}_hi'),
                                              (mean[j], sd[j], low[j], high[j]), strict=True)}})
        for i, seed in enumerate(SEEDS):
            rows.append({**common, 'seed': seed, 'n_seeds': 1,
                         'reference_value': baseline[i, index] if baseline is not None else '',
                         'negative_seeds': int(by_seed[i, index] < 0) if reference else '',
                         **{key: value for name, measurement in zip(names, by_seed[i], strict=True)
                            for key, value in zip((name, f'{name}_sd', f'{name}_lo', f'{name}_hi'),
                                                  (measurement, '', '', ''), strict=True)}})
    return rows


def op_variance(values):
    result = values.copy()
    result[..., -2] -= result[..., -3] ** 2
    return result


def combo_index(combination):
    return COMBINATIONS.index(combination)
