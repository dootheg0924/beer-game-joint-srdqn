"""Period-cost, Warehouse-state and frozen forecast summaries."""
import numpy as np

from beer_game.experiments.local_supply_auxiliary.replay import WINDOWS
from beer_game.simulator.layout import COMBINATIONS, WAREHOUSE

from .common import COSTS, csv_output, summarize
from .rollout import SWITCH_AT

A_WINDOWS = ((0, 20), (20, 40), (40, 60), (60, 80), (80, 100))
B_WINDOWS = ((0, 50), (50, 60), (60, 70), (70, 80), (80, 100))
DAILY = (*COSTS, 'warehouse_holding', 'warehouse_backlog', 'mean_adjustment', 'mean_order',
         'mean_receipt', 'previous_receipt_obs', 'warehouse_shipment')
HOLD, BACKLOG, ADJUST, ORDER, RECEIPT, OBS_RECEIPT, SHIPMENT = range(5, 12)


def period_values(archive, label):
    cost = archive[f'{label}_cost']
    il = archive[f'{label}_closing_il'][..., WAREHOUSE]
    return np.concatenate((cost.sum(axis=-1, keepdims=True), cost, np.stack((
        np.maximum(il, 0), np.maximum(-il, 0), archive[f'{label}_adjustment'],
        archive[f'{label}_order'][..., WAREHOUSE], archive[f'{label}_receipt'][..., WAREHOUSE],
        archive[f'{label}_observation'][..., 3], archive[f'{label}_shipment'][..., WAREHOUSE]), axis=-1)), axis=-1)


def groups_a():
    return [('all', 'all', np.arange(len(COMBINATIONS))),
            *[('distributor', policy, np.flatnonzero([combo[1] == policy for combo in COMBINATIONS]))
              for policy in 'BS']]


def period_windows(values, windows):
    return np.stack([values[..., start:stop, :].mean(axis=-2, dtype=np.float64) for start, stop in windows],
                    axis=-2)


def state_masks(archive):
    observation = archive['static_observation']
    backlog, on_hand, outstanding, last_receipt, arrivals = np.moveaxis(observation, -1, 0)
    current_receipt = archive['static_receipt'][..., WAREHOUSE]
    return {'backlog_positive': backlog > 0, 'on_hand_zero': on_hand == 0,
            'open_orders_no_previous_receipt': (outstanding > 0) & (last_receipt == 0),
            'current_shipment_constrained': backlog + arrivals > on_hand + current_receipt,
            'opening_on_hand_ge_8': on_hand >= 8}


def state_rows(archive, daily, context, n):
    fields = ('condition', 'visits', 'total_periods', 'fraction', *DAILY, 'order_variance')
    result = []
    for name, mask in state_masks(archive).items():
        for c in range(-1, len(COMBINATIONS)):
            use = slice(None) if c == -1 else slice(c * n, (c + 1) * n)
            subset = daily[use][mask[use]]
            visits, total = int(mask[use].sum()), mask[use].size
            avg = subset.mean(axis=0, dtype=np.float64).tolist() if visits else [''] * len(DAILY)
            variance = float(subset[:, ORDER].var(dtype=np.float64)) if visits else ''
            result.append({**context, 'partners': 'all' if c == -1 else COMBINATIONS[c],
                           **dict(zip(fields, (name, visits, total, visits / total, *avg, variance), strict=True))})
    return result


def rolling_receipt_increase(receipt, target, first):
    horizon = receipt.shape[1]
    previous_start = np.arange(horizon) + first - 4
    previous_end = previous_start + 4
    valid = (previous_start >= 0) & (previous_end <= horizon)
    sums = np.pad(receipt.cumsum(axis=1, dtype=np.float64), ((0, 0), (1, 0)))
    baseline = sums[:, previous_end.clip(0, horizon)] - sums[:, previous_start.clip(0, horizon)]
    return valid & (target - baseline >= 4)


def masks_a(archive, j):
    obs = archive['static_observation']
    targets = archive['static_target'][..., j]
    receipt = archive['static_receipt'][..., WAREHOUSE]
    times = archive['time_step']
    yield 'all', 'all', np.ones_like(targets, dtype=bool)
    cover_names = ('combination', 'distributor')
    n = len(archive['demand'])
    labels = np.repeat(COMBINATIONS, n)
    for category, values, conditions in zip(cover_names,
                                            [labels, np.array([x[1] for x in labels])],
                                            [COMBINATIONS, 'BS'], strict=True):
        for condition in conditions:
            yield category, condition, values[:, None] == condition
    for a, b in A_WINDOWS:
        yield 'origin_window', f'{a}-{b - 1}', (times >= a) & (times < b)
    for name, group in (
        ('backlog', {'positive': obs[..., 0] > 0, 'zero': obs[..., 0] == 0}),
        ('on_hand', {'zero': obs[..., 1] == 0, '1-7': (obs[..., 1] > 0) & (obs[..., 1] < 8),
                     '8_or_more': obs[..., 1] >= 8}),
        ('realized_window_receipt', {'zero': targets == 0, '1-7': (targets > 0) & (targets < 8),
                                     '8_or_more': targets >= 8}),
        ('realized_receipt_jump', {'gain_4_or_more': rolling_receipt_increase(receipt, targets, WINDOWS[j][0])}),
    ):
        for condition, mask in group.items():
            yield name, condition, mask


def forecast_row(error, predicted, observed, cost, mask, context):
    mask = np.broadcast_to(mask, error.shape)
    delta = error[mask].astype(np.float64)
    row = {**context, 'valid_count': len(delta)}
    if delta.size:
        row.update(rmse=np.sqrt(np.mean(delta ** 2)), mae=np.abs(delta).mean(), bias=delta.mean(),
                   target_mean=observed[mask].mean(dtype=np.float64),
                   prediction_mean=predicted[mask].mean(dtype=np.float64),
                   cost_at_origin=cost[mask].mean(dtype=np.float64))
    else:
        row.update({field: '' for field in ('rmse', 'mae', 'bias', 'target_mean', 'prediction_mean', 'cost_at_origin')})
    return row


def forecast_a(archive, daily, context):
    if 'static_prediction' not in archive:
        return [], []
    rows, relations = [], []
    n = len(archive['demand'])
    for j, head in enumerate(('near', 'far')):
        error = archive['static_prediction_error'][..., j]
        forecast = archive['static_prediction'][..., j]
        target = archive['static_target'][..., j]
        mask = archive['static_mask'][:, j]
        for name, condition, subset in masks_a(archive, j):
            row = {**context, 'head': head, 'group': name, 'level': condition}
            rows.append(forecast_row(error, forecast, target, daily[..., 0], mask & subset, row))
        rmse = np.sqrt(np.mean(error[:, mask].astype(np.float64) ** 2, axis=1)).reshape(8, n)
        episode_cost = daily[..., 0].mean(axis=1, dtype=np.float64).reshape(8, n)
        centered = [x - x.mean(axis=1, keepdims=True) for x in (rmse, episode_cost)]
        correlation = np.corrcoef(np.stack([a.ravel() for a in centered]))[0, 1]
        relations.append({**context, 'head': head, 'n_episodes': rmse.size,
                          'within_combination_rmse_cost_correlation': correlation})
    return rows, relations


def add_descriptive_average(rows, keys, count_fields, metric_fields, *, count_weights=None):
    """Use seed means for forecast statistics, pooled visits for state statistics."""
    from collections import defaultdict

    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    pooled = []
    for group, selected in groups.items():
        first = selected[0]
        assert len({row['seed'] for row in selected}) == len(selected)
        result = {**first, 'seed': 'all'}
        for field in count_fields:
            result[field] = sum(row[field] for row in selected)
        for name in metric_fields:
            usable = [row for row in selected if row[name] != '']
            if not usable:
                result[name] = ''
                continue
            weights = [row[count_weights] for row in usable] if count_weights else None
            result[name] = np.average([row[name] for row in usable], weights=weights)
        pooled.append(result)
    return [*rows, *pooled]


def summarize_a(directory, windows, daily, states, forecasts, relations):
    rows, new_combos = [], []
    overall = windows.mean(axis=3)
    np.testing.assert_allclose(overall, daily.mean(axis=3), atol=1e-12, rtol=0)
    for group, level, indices in groups_a():
        matrix = windows[:, :, indices].mean(axis=2)
        for k, (start, stop) in enumerate(A_WINDOWS):
            rows.extend(summarize(matrix[:, :, k], DAILY,
                                  {'group': group, 'level': level, 'start': start, 'stop_exclusive': stop}))
        rows.extend(summarize(matrix.mean(axis=2), DAILY,
                              {'group': group, 'level': level, 'start': 0, 'stop_exclusive': 100}))
    for i, combination in enumerate(COMBINATIONS):
        new_combos.extend(summarize(overall[:, :, i], DAILY, {'partners': combination}))
    states = add_descriptive_average(states, ('method', 'partners', 'condition'), ('visits', 'total_periods'),
                                     DAILY, count_weights='visits')
    for row in states:
        row['fraction'] = row['visits'] / row['total_periods']
    # The pooled variance is derived from pooled first/second moments.
    for row in states:
        if row['seed'] == 'all':
            source = [s for s in states if s['seed'] != 'all' and s['method'] == row['method']
                      and s['partners'] == row['partners'] and s['condition'] == row['condition'] and s['visits']]
            if source:
                row['order_variance'] = np.average([s['order_variance'] + s['mean_order'] ** 2 for s in source],
                                                   weights=[s['visits'] for s in source]) - row['mean_order'] ** 2
    supply = add_descriptive_average(forecasts, ('method', 'head', 'group', 'level'), ('valid_count',),
                                     ('rmse', 'mae', 'bias', 'target_mean', 'prediction_mean', 'cost_at_origin'))
    for name, table in {'time_window_costs': rows, 'static_new_combination_costs': new_combos,
                        'operational_state_summary': states, 'supply_prediction_by_condition': supply,
                        'forecast_cost_association': relations}.items():
        csv_output(directory / f'{name}.csv', table)
    return rows, states, supply
