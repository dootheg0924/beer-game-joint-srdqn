"""Export compact tables backed by the saved follow-up data."""
import json

import numpy as np

from beer_game.experiments.partner_diagnostics.decision import selection_metrics
from beer_game.experiments.partner_diagnostics.data import write_json

from .metrics import action_ranking, classification, with_ci
from .offline import METHODS
from .robustness import COMMON_HORIZON
from .shared import TIMES, load, write_table


def probe_tables(raw):
    scores, contrasts = [], []
    for behavior in ('base_stock', 'mixed'):
        data = load(raw / 'probe' / f'{behavior}.npz')
        path = data['demand_path_id']
        for j, target in enumerate(data['target']):
            y = data['label_b'][j]
            probability = data['probability_b'][j].round(10)
            for k, model in enumerate(data['probe']):
                p = probability[k]
                context = {'behavior': behavior, 'target': target, 'input': model,
                           'dimensions': data['dimensions'][k], 'n_predictions': len(p),
                           'n_paths': len(np.unique(path)), 'selected_c': data['penalty_candidates'][
                               data['validation_log_loss'][j, k].argmin()]}
                scores.append({**context, **classification(y, p, path, auc_ci=True)})
            # Readable incremental signal is evaluated on the same rows and grouped by path.
            by_input = dict(zip(data['probe'], probability, strict=True))
            pairs = [('mixed_hidden', 'history'), ('am_embedding', 'history'),
                     ('mixed_hidden_plus_am', 'mixed_hidden')]
            epsilon = np.finfo(float).eps
            for candidate, reference in pairs:
                p, q = by_input[candidate], by_input[reference]
                correctness = ((p >= .5) == y).astype(float) - ((q >= .5) == y)
                error = (-np.log(np.clip(np.where(y, p, 1 - p), epsilon, 1))
                         + np.log(np.clip(np.where(y, q, 1 - q), epsilon, 1)))
                contrasts.append({'behavior': behavior, 'target': target, 'candidate': candidate,
                                  'reference': reference, **with_ci({'accuracy_delta': correctness,
                                                                    'log_loss_delta': error}, path)})
    return scores, contrasts


def offline_tables(raw):
    summary, cohorts, snapshots = [], [], []
    for target in ('retailer', 'distributor'):
        data = load(raw / 'offline' / f'{target}.npz')
        path = data['demand_path_id']
        average = data['heldout_cost'].mean(axis=-1)
        ref = average[:, 3]
        regret = average - ref[:, None]
        orders = data['order']
        p = data['probability_b']
        correct = (p >= .5) == data['label_b']
        for idx, method in enumerate(METHODS):
            columns = {'heldout_cost': average[:, idx], 'regret': regret[:, idx],
                       'difference_vs_mixed': average[:, idx] - average[:, 0],
                       'difference_vs_blind': average[:, idx] - average[:, 1],
                       'same_order_as_reference': orders[:, idx] == orders[:, 3]}
            summary.append({'target': target, 'method': method, 'n_snapshots': len(path),
                            'n_paths': len(np.unique(path)), **with_ci(columns, path)})
        hard_regret = data['hard_cost'].mean(axis=-1) - ref
        hard_same = data['hard_order'] == orders[:, 3]
        policy_matches = orders[:, 2] == orders[:, 3]
        mixed_matches = orders[:, 0] == orders[:, 3]
        all_groups = {'all': np.ones(len(path), dtype=bool), 'correct': correct, 'incorrect': ~correct,
                      'incorrect_hard_same_order': ~correct & hard_same,
                      'incorrect_posterior_same_order': ~correct & policy_matches,
                      'incorrect_posterior_diff_regret_le_1': ~correct & ~policy_matches & (regret[:, 2] <= 1),
                      'incorrect_posterior_regret_gt_5': ~correct & (regret[:, 2] > 5),
                      'correct_mixed_regret_le_1': correct & (regret[:, 0] <= 1),
                      'correct_mixed_abs_regret_le_1': correct & (np.abs(regret[:, 0]) <= 1),
                      'mixed_order_matches_reference': mixed_matches}
        for name, subset in all_groups.items():
            item = {'target': target, 'cohort': name, 'n_snapshots': subset.sum(),
                    'n_paths': len(np.unique(path[subset]))}
            metrics = {'mixed_regret': regret[subset, 0], 'posterior_regret': regret[subset, 2],
                       'hard_label_regret': hard_regret[subset],
                       'posterior_difference_vs_mixed': average[subset, 2] - average[subset, 0]}
            if subset.any():
                item.update(with_ci(metrics, path[subset]))
            else:
                item.update({column: '' for key in metrics for column in (key, f'{key}_lo', f'{key}_hi')})
            cohorts.append(item)
        for i, sid in enumerate(data['snapshot_id']):
            item = {'target': target, 'snapshot_id': sid, 'episode_id': data['episode_id'][i],
                    'demand_path_id': path[i], 'partner_combination': data['partner_combination'][i],
                    'time_step': data['time_step'][i], 'label_b': data['label_b'][i], 'probability_b': p[i],
                    'correct': int(correct[i]), 'hard_order': data['hard_order'][i], 'hard_regret': hard_regret[i]}
            for j, method in enumerate(METHODS):
                item.update({f'{method}_order': orders[i, j], f'{method}_cost': average[i, j],
                             f'{method}_regret': regret[i, j]})
            snapshots.append(item)
    return summary, cohorts, snapshots


def decision_cases(raw, seeds):
    rows, ranking = [], []
    for seed in seeds:
        directory = raw / 'robustness' / f'seed-{seed}'
        manifest = json.loads((directory / 'manifest.json').read_text())['settings']
        count = 0
        for file in sorted((directory / 'decision').glob('*.npz')):
            data = load(file)
            count += len(data['snapshot_id'])
            for i, sid in enumerate(data['snapshot_id']):
                context = {'seed': seed, 'snapshot_id': sid, 'time_step': data['time_step'][i],
                           'demand_path_id': data['demand_path_id'][i]}
                orders = data['candidate_order'][i]
                for horizon, cost in (('remaining', data['remaining_cost'][i]),
                                      (f'fixed_{COMMON_HORIZON}', data['fixed_cost'][i])):
                    rows.append({**context, 'horizon': horizon, 'replications': cost.shape[-1],
                                 **selection_metrics(cost, orders)})
                fixed_cost = data['fixed_cost'][i]
                for budget in (16, 32, 64, 128):
                    if budget > fixed_cost.shape[-1] // 2:
                        continue
                    overlap, agreement = action_ranking(fixed_cost, orders, budget)
                    ranking.append({**context, 'draws_per_block': budget, 'top_set_overlap': overlap,
                                    'pairwise_order_agreement': agreement})
        expected = 24 if manifest['smoke'] else 384
        if count != expected:
            raise ValueError(f'Incomplete seed {seed}: expected {expected} snapshots, found {count}')
    return rows, ranking


def group_cases(rows, keys, measures):
    from collections import defaultdict

    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[field] for field in keys)
        groups[key].append(row)
    table = []
    for key, members in groups.items():
        path = [row['demand_path_id'] for row in members]
        values = {field: [row[field] for row in members] for field in measures}
        table.append({**dict(zip(keys, key, strict=True)), 'n_snapshots': len(members),
                      'n_paths': len(set(path)), **with_ci(values, path)})
    return table


def robustness_tables(raw, seeds):
    cases, ranks = decision_cases(raw, seeds)
    decision = ('heldout_value', 'plugin_value', 'point_disagreement', 'confirmed_disagreement',
                'mean_abs_centered_difference', 'heldout_mc_se')
    rank = ('top_set_overlap', 'pairwise_order_agreement')
    groups = ('seed', 'horizon', 'replications')
    summary = (group_cases(cases, groups, decision) +
               group_cases([{**row, 'seed': 'pooled'} for row in cases], groups, decision))
    temporal = (group_cases(cases, (*groups, 'time_step'), decision) +
                group_cases([{**row, 'seed': 'pooled'} for row in cases], (*groups, 'time_step'), decision))
    ranking = (group_cases(ranks, ('seed', 'draws_per_block'), rank) +
               group_cases([{**row, 'seed': 'pooled'} for row in ranks], ('seed', 'draws_per_block'), rank))
    identification, variation = [], []
    periods = ((0, 10), (10, 20), (20, 40), (40, 100), (0, 100))
    for seed in seeds:
        directory = raw / 'robustness' / f'seed-{seed}'
        modes = {mode: load(directory / f'identify-{mode}.npz') for mode in ('cold', 'warm')}
        for key in ('episode_id', 'demand_path_id', 'label_b'):
            np.testing.assert_array_equal(modes['cold'][key], modes['warm'][key])
        for start, stop in periods:
            actual = np.repeat(modes['cold']['label_b'], stop - start)
            path = np.repeat(modes['cold']['demand_path_id'], stop - start)
            correct = {}
            for mode, values in modes.items():
                index, = np.flatnonzero(values['model'] == 'forest')
                p = values['probability_b'][index, :, start:stop].ravel().round(10)
                correct[mode] = ((p >= .5) == actual).astype(float)
                identification.append({'seed': seed, 'initialization': mode, 'start': start, 'stop_exclusive': stop,
                                       'n_predictions': len(p), 'n_paths': len(np.unique(path)),
                                       'selected_depth': values['selected'][index],
                                       **classification(actual, p, path, auc_ci=(start == 0))})
            variation.append({'seed': seed, 'start': start, 'stop_exclusive': stop,
                              **with_ci({'warm_minus_cold_accuracy': correct['warm'] - correct['cold']}, path)})
    return summary, temporal, ranking, identification, variation, cases, ranks


def time_contrasts(cases, seeds):
    from collections import defaultdict

    table = []
    fixed = [row for row in cases if row['horizon'] == f'fixed_{COMMON_HORIZON}']
    for seed in (*seeds, 'pooled'):
        means = defaultdict(list)
        for row in fixed:
            if seed == 'pooled' or row['seed'] == seed:
                means[row['demand_path_id'], row['time_step']].append(row['heldout_value'])
        paths = sorted({path for path, _ in means})
        for earlier, later in ((12, 44), (44, 76), (12, 76)):
            delta = [np.mean(means[path, later]) - np.mean(means[path, earlier]) for path in paths]
            table.append({'seed': seed, 'earlier': earlier, 'later': later, 'n_paths': len(paths),
                          **with_ci({'heldout_delta': delta}, paths)})
    return table


def supply_tables(raw):
    result = []
    for behavior in ('base_stock', 'mixed'):
        data = load(raw / 'supply' / f'{behavior}.npz')
        path = np.repeat(data['demand_path_id'], len(data['time_step']))
        for i, (start, stop) in enumerate(data['windows']):
            for j, target in enumerate(data['target']):
                y = data['observed'][i, ..., j].ravel()
                naive = (data['predicted'][i, 0, ..., j].ravel() - y) ** 2
                for k, model in enumerate(data['model']):
                    p = data['predicted'][i, k, ..., j].ravel()
                    errors = p - y
                    metrics = with_ci({'mae': np.abs(errors), 'mse_delta_vs_train_mean': errors ** 2 - naive}, path)
                    result.append({'behavior': behavior, 'target': target, 'start_offset': start,
                                   'end_offset': stop, 'model': model, 'n_predictions': len(y),
                                   'test_target_mean': y.mean(), 'rmse': np.sqrt(np.mean(errors ** 2)),
                                   'r2': 1 - np.mean(errors ** 2) / np.var(y) if np.var(y) else '',
                                   **metrics})
    return result


def export(raw, summary, seeds):
    from .plots import render

    probe, contrast = probe_tables(raw)
    offline, cohorts, snapshot_rows = offline_tables(raw)
    decision, temporal, ranking, identification, variation, cases, rank_cases = robustness_tables(raw, seeds)
    supply = supply_tables(raw)
    for name, rows in {'probe': probe, 'probe_paired': contrast, 'offline_cost': offline, 'offline_cases': cohorts,
                       'distributor_decision': decision, 'distributor_time': temporal, 'distributor_ranking': ranking,
                       'distributor_time_paired': time_contrasts(cases, seeds),
                       'distributor_identify': identification, 'distributor_warm_delta': variation,
                       'supply_targets': supply}.items():
        write_table(summary / f'{name}.csv', rows)
    for name, rows in {'offline_actions': snapshot_rows, 'distributor_decision': cases,
                       'distributor_ranking': rank_cases}.items():
        write_table(raw / 'derived' / f'{name}.csv', rows)
    manifests = list(raw.glob('*/manifest.json')) + [raw / 'robustness' / f'seed-{s}' / 'manifest.json' for s in seeds]
    write_json(summary / 'run.json', {str(p.relative_to(raw).parent): json.loads(p.read_text()) for p in manifests})
    render(summary, probe, offline, temporal, ranking, identification, supply)
