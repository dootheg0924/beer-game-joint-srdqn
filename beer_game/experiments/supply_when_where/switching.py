"""Paired post-switch cost levels, incremental costs and dynamic outcomes."""
import numpy as np

from .common import COSTS, csv_output, estimate, model_pairs, summarize
from .operations import B_WINDOWS, DAILY, add_descriptive_average, forecast_row
from .rollout import SCENARIOS, SWITCH_AT

POST = ('cost', 'cumulative_cost', *COSTS[1:], 'episode_cost', 'pre_cost')
SHIFT_FIELDS = ('adjustment', 'order', 'receipt', 'receipt_observed', 'holding', 'backlog', 'cost')


def scenario_groups():
    yield 'all', 'all', np.arange(len(SCENARIOS))
    for group, attribute in (('target', 'target'), ('direction', 'direction'),
                             ('initial', 'initial'), ('scenario', 'name')):
        for label in dict.fromkeys(getattr(row, attribute) for row in SCENARIOS):
            yield group, label, np.array([i for i, row in enumerate(SCENARIOS)
                                          if getattr(row, attribute) == label])
    for target in ('retailer', 'distributor'):
        for direction in ('B->S', 'S->B'):
            yield 'target_direction', f'{target}/{direction}', np.array([
                i for i, row in enumerate(SCENARIOS) if (row.target, row.direction) == (target, direction)])
        for context in ('BB', 'BS', 'SB', 'SS'):
            yield 'target_context', f'{target}/{context}', np.array([
                i for i, row in enumerate(SCENARIOS) if (row.target, row.context) == (target, context)])


def post_columns(trajectory):
    period_cost = trajectory[..., SWITCH_AT:, :].mean(axis=-2)
    whole = trajectory[..., :1].mean(axis=-2)
    pre = trajectory[..., :SWITCH_AT, :1].mean(axis=-2)
    return np.concatenate((period_cost[..., :1], 50 * period_cost[..., :1], period_cost[..., 1:5],
                           whole, pre), axis=-1)


def assign_primary(rows, primary):
    if primary:
        for row in rows:
            if row['method'] == 'supply_joint' and row['reference'] == 'supply_matched':
                row['priority'] = 'primary'
    return rows


def summarize_post(switch, baseline):
    post_switch = post_columns(switch)
    post_static = post_columns(baseline)
    increment = post_switch - post_static
    np.testing.assert_allclose(increment[..., 2:2 + len(COSTS) - 1].sum(axis=-1),
                               increment[..., 0], rtol=0, atol=1e-10)
    np.testing.assert_allclose(increment[..., 1], increment[..., 0] * (100 - SWITCH_AT), rtol=0, atol=1e-10)
    post, effects, paired, stages = [], [], [], []
    all_groups = {(group, level): idx for group, level, idx in scenario_groups()}
    for (group, level), indices in all_groups.items():
        context = {'group': group, 'level': level}
        for name, dataset in (('switch', post_switch), ('static', post_static), ('incremental', increment)):
            block = dataset[:, :, indices].mean(axis=2)
            rows = summarize(block, POST, {**context, 'measure': name})
            if name == 'incremental':
                effects.extend(row for row in rows if not row['reference'])
            else:
                post.extend(row for row in rows if not row['reference'])
            paired.extend(assign_primary([row for row in rows if row['reference']],
                                         name == 'incremental' and group == 'target'))
            for row in rows:
                stages.append({**{k: row[k] for k in ('group', 'level', 'measure', 'method', 'reference',
                                                      'priority', 'seed', 'n_seeds')},
                               **{k: row[k] for field in COSTS for k in
                                  (field, f'{field}_sd', f'{field}_lo', f'{field}_hi')}})

    def difference(name, left, right):
        a, b = (increment[:, :, all_groups[x]].mean(axis=2) for x in (left, right))
        return summarize(a - b, POST, {'group': 'interaction', 'level': name, 'measure': 'incremental'},
                         contrast_only=True)

    paired.extend(difference('distributor-minus-retailer', ('target', 'distributor'), ('target', 'retailer')))
    paired.extend(difference('B->S-minus-S->B', ('direction', 'B->S'), ('direction', 'S->B')))
    for target in ('retailer', 'distributor'):
        for context in ('BS', 'SB', 'SS'):
            paired.extend(difference(f'{target}/{context}-minus-BB', ('target_context', f'{target}/{context}'),
                                     ('target_context', f'{target}/BB')))
    for combo in ('BBS', 'BSB', 'BSS', 'SBB', 'SBS', 'SSB', 'SSS'):
        paired.extend(difference(f'initial/{combo}-minus-BBB', ('initial', combo), ('initial', 'BBB')))
    return post, effects, paired, stages


def time_tables(switch, control):
    windows, daily = [], []
    for group, level, indices in scenario_groups():
        if group not in ('all', 'target', 'target_direction'):
            continue
        a = switch[:, :, indices].mean(axis=2)
        b = control[:, :, indices].mean(axis=2)
        for measure, values in (('switch', a), ('static', b), ('incremental', a - b)):
            for start, stop in B_WINDOWS:
                block = values[:, :, start:stop].mean(axis=2)
                windows.extend(summarize(block, DAILY, {'group': group, 'level': level, 'measure': measure,
                                                         'start': start, 'stop_exclusive': stop}))
            if measure == 'incremental':
                for method, reference, rows, _ in model_pairs(values):
                    if reference and reference not in ('supply_matched', 'mixed'):
                        continue
                    mean, sd, lo, hi = estimate(rows)
                    for t in range(values.shape[-2]):
                        daily.append({'group': group, 'level': level, 'method': method, 'reference': reference,
                                      'time_step': t, **dict(zip(DAILY, mean[t], strict=True)),
                                      'cost_sd': sd[t, 0], 'cost_lo': lo[t, 0], 'cost_hi': hi[t, 0]})
    return windows, daily


def prediction_regimes(starts, ends, time, at=SWITCH_AT):
    return {'previous_only': ends < at, 'crosses_switch': (starts < at) & (ends >= at),
            'post_window_pre_origin': (time < at) & (starts >= at), 'post_origin': time >= at}


def switch_forecast(archive, a, b, context, n):
    if 'switch_prediction' not in archive:
        return []
    rows = []
    for group, level, indices in scenario_groups():
        if group not in ('all', 'target', 'target_direction', 'scenario'):
            continue
        lanes = (indices[:, None] * n + np.arange(n)).ravel()
        bases = archive['coupled'][lanes]
        for label, select, cost in (('switch', lanes, a[lanes, :, 0]), ('static', bases, b[lanes, :, 0])):
            predictions = archive[f'{label}_prediction'][select]
            targets = archive[f'{label}_target'][select]
            errors = archive[f'{label}_prediction_error'][select]
            for j, head in enumerate(('near', 'far')):
                starts = archive['target_start'][:, j]
                ends = archive['target_end'][:, j]
                time = archive['time_step']
                valid = archive[f'{label}_mask'][:, j]
                cohorts = [
                    ('origin_window', f'{start}-{stop - 1}', (time >= start) & (time < stop))
                    for start, stop in B_WINDOWS
                ]
                cohorts += [('target_window', key, mask) for key, mask in
                            prediction_regimes(starts, ends, time).items()]
                for kind, window, mask in cohorts:
                    row = {**context, 'group': group, 'level': level, 'evaluation': label,
                           'kind': kind, 'window': window, 'head': head}
                    rows.append(forecast_row(errors[..., j], predictions[..., j], targets[..., j], cost,
                                             valid & mask, row))
    return rows


def first_response(switch, static, context):
    use = {'adjustment': DAILY.index('mean_adjustment'), 'order': DAILY.index('mean_order'),
           'receipt': DAILY.index('mean_receipt'), 'receipt_observed': DAILY.index('previous_receipt_obs'),
           'holding': DAILY.index('warehouse_holding'), 'backlog': DAILY.index('warehouse_backlog'), 'cost': 0}
    rows = []
    for group, level, indices in scenario_groups():
        if group not in ('target', 'target_direction', 'scenario'):
            continue
        for field in SHIFT_FIELDS:
            col = use[field]
            changed = switch[indices, ..., SWITCH_AT:, col] != static[indices, ..., SWITCH_AT:, col]
            realized = changed.any(axis=-1)
            delay = changed.argmax(axis=-1)[realized]
            rows.append({**context, 'group': group, 'level': level, 'field': field,
                         'n_cases': realized.size, 'n_changed': int(realized.sum()),
                         'fraction': realized.mean(), 'earliest_time': SWITCH_AT + delay.min() if delay.size else '',
                         'median_time_if_changed': SWITCH_AT + np.median(delay) if delay.size else ''})
    return rows


def summary_b(directory, switch, control, forecasts, responses):
    post, incremental, paired, stage = summarize_post(switch, control)
    windows, period = time_tables(switch, control)
    supply = add_descriptive_average(forecasts, ('method', 'group', 'level', 'evaluation', 'kind', 'window', 'head'),
                                     ('valid_count',), ('rmse', 'mae', 'bias', 'target_mean', 'prediction_mean',
                                                        'cost_at_origin'))
    scenarios = [{'scenario': row.name, 'target': row.target, 'direction': row.direction,
                  'initial': row.initial, 'terminal': row.terminal, 'unchanged_context': row.context,
                  'switch_at': SWITCH_AT, 'control': row.initial} for row in SCENARIOS]
    np.testing.assert_array_equal(switch[..., :SWITCH_AT, :], control[..., :SWITCH_AT, :])
    for name, rows in {'switching_scenarios': scenarios, 'switching_costs': post,
                       'switching_incremental_cost': incremental, 'switching_paired': paired,
                       'switching_time_windows': windows, 'switching_stage_costs': stage,
                       'switching_period_curve': period, 'switching_prediction': supply,
                       'switching_first_response': responses}.items():
        csv_output(directory / f'{name}.csv', rows)
    return post, incremental, paired, period, supply
