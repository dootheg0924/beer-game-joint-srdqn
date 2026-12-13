"""Export fixed-condition, equal-seed ordering and action-quality estimates."""
import json
from math import ceil
from pathlib import Path

import numpy as np

from beer_game.experiments.demand import file_hash
from beer_game.experiments.partner_diagnostics.data import write_json
from beer_game.experiments.supply_when_where.common import csv_output, estimate, read_npz
from beer_game.simulator.layout import WAREHOUSE

from .inputs import HORIZON, METHODS, ORIGINAL
from .policy import score

JOINT, MATCHED = METHODS.index('supply_joint'), METHODS.index('supply_matched')
CONTROLS = tuple(m for m in range(len(METHODS)) if m != JOINT)
IP = ('≤−1', '0–3', '4–7', '8–11', '≥12')
ON_HAND = ('0', '1–3', '4–7', '≥8')
OO = ('0–3', '4–7', '8–11', '≥12')
AO = ('0', '1–2', '3–5', '≥6')
BACKLOG = ('0', '1–3', '4–7', '≥8')
SUPPLY = ('[0, 2)', '[2, 4)', '[4, 6)', '≥6')
SUPPORT = 30


def describe(table, rows=None, supply=None):
    """Fixed, interpretable bins shared by the behavior and cost analyses."""
    if rows is None:
        rows = slice(None)
    common = {
        'ip': np.digitize(table['inventory_position'][rows], [0, 4, 8, 12]),
        'decision_ip': np.digitize(table['inventory_position_less_arrival'][rows], [0, 4, 8, 12]),
        'on_hand': np.digitize(table['history'][rows, -1, 1], [1, 4, 8]),
        'outstanding': np.digitize(table['oo'][rows, WAREHOUSE], [4, 8, 12]),
        'backlog': np.digitize(table['history'][rows, -1, 0], [1, 4, 8]),
        'incoming': np.digitize(table['history'][rows, -1, 4], [1, 3, 6]),
        'distributor': np.array([combo[1] for combo in table['partner'][rows]]),
        'time': table['time'][rows], 'collector': table['collector'][rows]}
    if supply is not None:
        common['near'], common['far'] = np.digitize(supply.T, [2, 4, 6])
    return common


def selectors(states, groupings):
    yield 'all', '', '', np.ones(len(states['ip']), dtype=bool)
    for axis_a, labels_a, axis_b, labels_b in groupings:
        for a, label_a in labels_a:
            base = states[axis_a] == a
            if not axis_b:
                yield axis_a, label_a, '', base
                continue
            for b, label_b in labels_b:
                yield f'{axis_a} × {axis_b}', label_a, label_b, base & (states[axis_b] == b)


def axis(key, labels):
    return key, tuple(enumerate(labels)), '', ()


def cross(key, labels, other, other_labels):
    return key, tuple(enumerate(labels)), other, tuple(enumerate(other_labels))


COMMON = (axis('ip', IP), axis('decision_ip', IP), axis('on_hand', ON_HAND), axis('outstanding', OO),
          axis('backlog', BACKLOG), axis('incoming', AO), ('distributor', (('B', 'B'), ('S', 'S')), '', ()),
          ('time', tuple((t, str(t)) for t in (12, 44, 76)), '', ()),
          ('collector', tuple((m, m) for m in METHODS[1:3]), '', ()))
B_GROUPS = (*COMMON, cross('ip', IP, 'incoming', AO), cross('on_hand', ON_HAND, 'outstanding', OO),
            cross('on_hand', ON_HAND, 'incoming', AO), cross('backlog', BACKLOG, 'incoming', AO),
            cross('outstanding', OO, 'incoming', AO))
SUPPLY_GROUPS = (axis('near', SUPPLY), axis('far', SUPPLY), cross('ip', IP, 'near', SUPPLY),
                 cross('ip', IP, 'far', SUPPLY))


def summarize(seed, keep, columns, context):
    for metric, column in columns.items():
        if not keep.any():
            continue
        yield {**context, 'metric': metric, 'seed': seed, 'n': int(keep.sum()),
               'value': float(column[keep].mean())}


def ordering_metrics(table, rows):
    order, adjust = table['order'][rows], table['adjustment'][rows]
    metrics = {f'{method}.{name}': values[:, m] for m, method in enumerate(METHODS)
               for name, values in (('order', order), ('adjustment', adjust))}
    for m in CONTROLS:
        method = METHODS[m]
        metrics.update({f'joint_minus_{method}.order': order[:, JOINT] - order[:, m],
                        f'joint_minus_{method}.adjustment': adjust[:, JOINT] - adjust[:, m],
                        f'joint_vs_{method}.order_disagreement': order[:, JOINT] != order[:, m],
                        f'joint_vs_{method}.adjustment_disagreement': adjust[:, JOINT] != adjust[:, m]})
    return metrics


def cost_metrics(table, mc):
    metrics = {f'{method}.{name}': mc[name][:, i] for i, method in enumerate(METHODS)
               for name in ('selected_cost', 'regret')}
    metrics['reference.selected_cost'] = mc['reference_cost']
    order = table['order'][mc['row']]
    costs = mc['selected_cost']
    heldout = mc['stage_cost'][:, :, mc['stage_cost'].shape[2] // 2:].mean(axis=2, dtype=np.float64)
    selected = heldout[np.arange(len(order))[:, None], table['action_index'][mc['row']]]
    for m in CONTROLS:
        method = METHODS[m]
        for mode, keep in (('all_actions', np.ones(len(order), bool)), ('different_order', order[:, JOINT] != order[:, m])):
            yield mode, keep, {
                f'joint_minus_{method}.selected_cost': costs[:, JOINT] - costs[:, m],
                f'joint_minus_{method}.warehouse_cost': selected[:, JOINT, WAREHOUSE] - selected[:, m, WAREHOUSE],
                f'joint_vs_{method}.joint_lower_cost_share': costs[:, JOINT] < costs[:, m],
                f'joint_vs_{method}.equal_cost_share': costs[:, JOINT] == costs[:, m],
                f'joint_vs_{method}.higher_cost_share': costs[:, JOINT] > costs[:, m]}
    yield 'all_actions', np.ones(len(order), bool), metrics


def aggregate(rows):
    groups = {}
    for row in rows:
        key = tuple((k, v) for k, v in row.items() if k not in ('seed', 'n', 'value'))
        groups.setdefault(key, []).append(row)
    output = []
    for key, group in groups.items():
        values = [row['value'] for row in group]
        count = sum(row['n'] for row in group)
        mean, sd, lo, hi = estimate(values) if len(values) >= 2 else (values[0], '', '', '')
        output.append({**dict(key), 'n': count, 'n_seeds': len(group), 'mean': mean, 'sd': sd,
                       'lo': lo, 'hi': hi, 'display': count >= SUPPORT and len(group) >= ceil(len(ORIGINAL) * 2 / 3),
                       'negative_seeds': sum(value < 0 for value in values)})
    return output


def get_mc(table, label):
    return {key.removeprefix(f'{label}_'): value for key, value in table.items() if key.startswith(f'{label}_')}


def subset(mc, rows, table):
    keep = np.isin(mc['row'], rows)
    row = mc['row'][keep]
    costs = mc['stage_cost'][keep]
    return {'row': row, 'stage_cost': costs,
            **score(costs, table['candidate_order'][row], table['action_index'][row])}


def example(table, mc):
    rows = mc['row']
    orders = table['order'][rows]
    different = orders[:, JOINT] != orders[:, MATCHED]
    i = np.flatnonzero((table['time'][rows] == 44) & different)[0]
    row = rows[i]
    cost = mc['stage_cost'][i].sum(axis=-1, dtype=np.float64)
    half = cost.shape[1] // 2
    quantities = table['candidate_order'][row]
    result = []
    for quantity, a in zip(*np.unique(quantities, return_index=True), strict=True):
        mean, _, lo, hi = estimate(cost[a, half:])
        methods = '|'.join(method for j, method in enumerate(METHODS) if orders[i, j] == quantity)
        result.append({'snapshot_id': int(table['snapshot_id'][row]), 'training_seed': 4,
                       'path_id': int(table['path_id'][row]), 'time': int(table['time'][row]),
                       'collector': str(table['collector'][row]), 'partner': str(table['partner'][row]),
                       'inventory_position': float(table['inventory_position'][row]),
                       'on_hand': float(table['history'][row, -1, 1]), 'incoming': float(table['history'][row, -1, -1]),
                       'outstanding': float(table['oo'][row, WAREHOUSE]), 'order': quantity, 'models': methods,
                       'selection_cost': cost[a, :half].mean(), 'evaluation_cost': mean, 'lo': lo, 'hi': hi,
                       'reference': quantity == mc['reference_order'][i]})
    return result


def supply_response(seed, states, metrics):
    """Equal weight to supported IP × AO strata for a within-stratum high/low contrast."""
    for supply in ('near', 'far'):
        differences = {key: [] for key in metrics if key.endswith('.order')}
        n = 0
        for ip, incoming in np.ndindex(len(IP), len(AO)):
            stratum = (states['ip'] == ip) & (states['incoming'] == incoming)
            low, high = stratum & (states[supply] < 2), stratum & (states[supply] >= 2)
            if min(low.sum(), high.sum()) < 5:
                continue
            n += int(low.sum() + high.sum())
            for key in differences:
                differences[key].append(metrics[key][high].mean() - metrics[key][low].mean())
        if n:
            for key, values in differences.items():
                yield {'supply': supply, 'metric': key, 'seed': seed, 'n': n,
                       'value': float(np.mean(values)), 'strata': len(values)}


def export(args):
    from .plots import render

    context_hashes = {}
    paths = [args.root / 'policy' / f's{seed}.npz' for seed in ORIGINAL]
    b, c, response, checks = [], [], [], []
    samples = {'b_states': 0, 'c_primary_states': 0, 'c_sensitivity_states': 0,
               'primary_unique_first_orders': 0, 'sensitivity_unique_first_orders': 0}
    for seed, path in zip(ORIGINAL, paths, strict=True):
        table = read_npz(path)
        primary, joint = (get_mc(table, label) for label in ('primary', 'sensitivity'))
        rows = primary['row']
        samples['b_states'] += len(table['time'])
        for label, mc in (('primary', primary), ('sensitivity', joint)):
            samples[f'c_{label}_states'] += len(mc['row'])
            samples[f'{label}_unique_first_orders'] += len(mc['row']) + int(
                np.count_nonzero(np.diff(table['candidate_order'][mc['row']], axis=1)))
        context_path = args.root / 'context' / path.name
        context = read_npz(context_path)
        if context['policy_sha256'].item() != file_hash(path):
            raise ValueError(f'Supply context was computed from different common states: {path}')
        np.testing.assert_array_equal(context['row'], rows)
        context_hashes[path.name] = file_hash(context_path)
        supply = context['mean']
        supply_full = np.full((len(table['time']), 2), np.nan, dtype=np.float32)
        supply_full[rows] = supply
        states = describe(table, rows, supply)
        for panel, states_b, groups, subset_rows in (
            ('all', describe(table), B_GROUPS, slice(None)), ('supply', states, SUPPLY_GROUPS, rows)
        ):
            metrics = ordering_metrics(table, subset_rows)
            for axis_name, a, b_label, keep in selectors(states_b, groups):
                b.extend(summarize(seed, keep, metrics,
                                   {'panel': panel, 'condition': axis_name, 'a': a, 'b': b_label}))
        response.extend(supply_response(seed, states, ordering_metrics(table, rows)))
        for continuation, mc, context in (
            ('mixed', primary, 'primary'), ('mixed', subset(primary, joint['row'], table), 'sensitivity'),
            ('supply_joint', joint, 'sensitivity'),
        ):
            current = describe(table, mc['row'], supply_full[mc['row']])
            groups = (*COMMON, *SUPPLY_GROUPS) if context == 'primary' else ()
            metrics = tuple(cost_metrics(table, mc))
            for axis_name, a, b_label, keep in selectors(current, groups):
                for mode, valid, columns in metrics:
                    c.extend(summarize(seed, keep & valid, columns,
                                       {'panel': context, 'continuation': continuation, 'condition': axis_name,
                                        'a': a, 'b': b_label, 'actions': mode}))
        if seed == ORIGINAL[0]:
            chosen = example(table, primary)
        checks.append(json.loads((args.root / 'verification' / f's{seed}.json').read_text()))
    if any(check['snapshot_and_mc_tables_checked'] != 2 or not check['scalar_supply_cases'] for check in checks):
        raise ValueError('Verify full archives before exporting results')

    output = args.summary
    b_summary, c_summary = aggregate(b), aggregate(c)
    response_summary = aggregate([{k: v for k, v in row.items() if k != 'strata'} for row in response])
    for name, rows in (('b_conditions', b_summary), ('c_conditions', c_summary),
                       ('b_supply_response', response_summary), ('c_example', chosen)):
        csv_output(output / f'{name}.csv', rows)
    for name, rows in (('b_by_seed', b), ('c_by_seed', c), ('b_supply_response_by_seed', response)):
        csv_output(output / f'{name}.csv', rows)
    write_json(output / 'verification.json', {'per_seed': checks, 'totals': {
        key: sum(row[key] for row in checks) for key in checks[0] if key != 'seed'}})
    write_json(output / 'run.json', {
        **samples, 'draws': 256, 'continuation_horizon': HORIZON,
        'positive_cost_difference_means': 'Joint costs more over the 24-period continuation',
        'policy_files_sha256': {path.name: file_hash(path) for path in paths},
        'supply_context_files_sha256': context_hashes, 'supply_draws': 128, 'supply_seed': 2026121303,
        'manifest_sha256': {name: file_hash(args.root / name) for name in
                            ('original_checkpoints.json', 'design.json', 'demand_manifest.json')},
        'analysis_sha256': file_hash(Path(__file__))})
    for name in ('original_checkpoints.json', 'design.json', 'demand_manifest.json'):
        write_json(output / name, json.loads((args.root / name).read_text()))
    render(output / 'figures', b_summary, c_summary, chosen)
