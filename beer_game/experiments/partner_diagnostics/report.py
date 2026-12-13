"""Recompute summary tables and scientific figures from completed raw shards."""
from collections import defaultdict
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from beer_game.simulator.layout import STAGES, WAREHOUSE
from .data import derived_seed, write_csv, write_json
from .decision import OPERATIONS, TARGETS, selection_metrics

BOOTSTRAPS = 2000
AUC_BOOTSTRAPS = 500
ALPHA = [.025, .975]
# Parallel forest summation can move equal probabilities by a few float64 ulps.
SCORE_DECIMALS = 10


def load(path):
    with np.load(path, allow_pickle=False) as file:
        return dict(file)


def grouped(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return groups.items()


def intervals(values, paths, seed):
    """Path-cluster percentile intervals for row-weighted means."""
    values = np.asarray(values, dtype=float)
    _, group = np.unique(paths, return_inverse=True)
    count = np.bincount(group)
    sums = np.zeros((len(count), values.shape[1]))
    np.add.at(sums, group, values)
    sample = np.random.default_rng(seed).integers(len(count), size=(BOOTSTRAPS, len(count)))
    means = sums[sample].sum(axis=1) / count[sample].sum(axis=1, keepdims=True)
    return values.mean(axis=0), np.quantile(means, ALPHA, axis=0)


def summarize_groups(rows, keys, measures, seed):
    summary = []
    for group, members in grouped(rows, keys):
        values, ci = intervals([[row[m] for m in measures] for row in members],
                               [row['demand_path_id'] for row in members], seed)
        item = {**dict(zip(keys, group)), 'n_rows': len(members),
                'n_paths': len({row['demand_path_id'] for row in members})}
        for j, measure in enumerate(measures):
            item.update({measure: values[j], f'{measure}_lo': ci[0, j], f'{measure}_hi': ci[1, j]})
        summary.append(item)
    return summary


def summarize_decisions(raw, settings, seed):
    metrics, action_rows, coverage = [], [], []
    continuations = settings['behaviors']
    expected_reps = settings['replications']
    horizon = settings['horizon']
    for behavior in continuations:
        episodes = load(raw / 'rollouts' / f'{behavior}.npz')
        rollout_index = {int(episode): i for i, episode in enumerate(episodes['episode_id'])}
        demand = load(raw / 'paths.npz')['demand']
        for time in settings['snapshot_times']:
            snapshots = load(raw / 'snapshots' / f'{behavior}-{time:04}.npz')
            count = 2 * settings['path_counts'][2]
            if len(snapshots['snapshot_id']) != count:
                raise ValueError(f'Incomplete snapshots for {behavior} at {time}')
            for start in range(0, count, 8):
                shard = load(raw / 'decision' / f'{behavior}-{time:04}-{start:04}.npz')
                expected = snapshots['snapshot_id'][start:start + 8]
                if (not np.array_equal(shard['snapshot_id'], expected) or
                        shard['cost'].shape[-2] != expected_reps):
                    raise ValueError(f'Wrong snapshot IDs or replication count for {behavior} at {time}, {start}')
                for i, snapshot_id in enumerate(expected):
                    index = start + i
                    path = int(snapshots['demand_path_id'][index])
                    episode = int(snapshots['episode_id'][index])
                    obs = snapshots['history'][index, -1]
                    np.testing.assert_array_equal(obs, episodes['observations'][rollout_index[episode], time])
                    receipt = snapshots['shipments'][0, WAREHOUSE, index]
                    context = {'experiment_id': settings['experiment_id'], 'snapshot_id': int(snapshot_id),
                               'episode_id': episode, 'demand_path_id': path,
                               'seed': int(snapshots['seed'][index]), 'time_step': time,
                               'partner_combination': str(snapshots['partner_combination'][index]),
                               'warehouse_behavior_policy': behavior}
                    coverage.append({**context, 'backlog': obs[0], 'on_hand': obs[1], 'arrival_order': obs[4],
                                     'receipt': receipt, 'local_shortage': int(obs[0] + obs[4] > obs[1] + receipt),
                                     'demand_sd_previous_12': float(demand[path, max(0, time - 12):time].std())
                                     if time else 0.})
                    orders = shard['candidate_order'][i]
                    _, distinct = np.unique(orders, return_index=True)
                    for j, target in enumerate(shard['target']):
                        for k, continuation in enumerate(shard['continuation']):
                            stage_cost = shard['cost'][i, j, k].astype(float)
                            operational = shard['operation_mean'][i, j, k]
                            total = stage_cost.sum(axis=-1)
                            if len(distinct) != len(orders):
                                for q in orders[distinct]:
                                    duplicates = total[:, orders == q]
                                    if not np.all(duplicates == duplicates[:, :1]):
                                        raise ValueError(f'Clipped orders produce different costs for {snapshot_id}')
                            n = total.shape[-1]
                            small = np.r_[0:n // 4, n // 2:3 * n // 4]
                            full = selection_metrics(total, orders)
                            reduced = selection_metrics(total[:, :, small], orders)
                            row = {
                                **context, 'target': str(target), 'continuation': str(continuation),
                                'replications': n, 'remaining_periods': horizon - time, **full,
                                'half_plugin_value': reduced['plugin_value'],
                                'half_heldout_value': reduced['heldout_value'],
                                'half_point_disagreement': reduced['point_disagreement'],
                                'half_confirmed_disagreement': reduced['confirmed_disagreement'],
                            }
                            metrics.append(row)
                            delta = total[0] - total[1]
                            centered = delta - delta[distinct].mean(axis=0)
                            for action, adjustment in enumerate(shard['adjustment']):
                                entry = {**context, 'target': str(target), 'continuation': str(continuation),
                                         'adjustment': adjustment, 'order': orders[action]}
                                for p, policy in enumerate(('b', 's')):
                                    values = total[p, action]
                                    entry[f'q_{policy}'] = values.mean()
                                    entry[f'q_{policy}_mc_se'] = values.std(ddof=1) / np.sqrt(n)
                                    entry.update({f'{name}_cost_{policy}': value for name, value in
                                                  zip(STAGES, stage_cost[p, action].mean(axis=0))})
                                    entry.update({f'{name}_{policy}': value for name, value in
                                                  zip(OPERATIONS, operational[p, action].mean(axis=0))})
                                action_rows.append({**entry, 'delta': delta[action].mean(),
                                                    'delta_mc_se': delta[action].std(ddof=1) / np.sqrt(n),
                                                    'centered_delta': centered[action].mean()})
    group = ('warehouse_behavior_policy', 'target', 'continuation')
    measures = ('point_disagreement', 'confirmed_disagreement', 'plugin_value', 'heldout_value', 'heldout_mc_se',
                'mean_cost_b_minus_s', 'mean_abs_centered_difference', 'half_plugin_value', 'half_heldout_value',
                'half_point_disagreement', 'half_confirmed_disagreement')
    summary = summarize_groups(metrics, group, measures, seed)
    time_summary = summarize_groups(metrics, (*group, 'time_step'), measures[:4], seed)
    actions = summarize_groups(action_rows, (*group, 'adjustment'), ('q_b', 'q_s', 'delta', 'centered_delta'), seed)
    coverage_summary = []
    for (behavior, time), rows in grouped(coverage, ('warehouse_behavior_policy', 'time_step')):
        line = {'warehouse_behavior_policy': behavior, 'time_step': time, 'n_snapshots': len(rows)}
        for field in ('backlog', 'on_hand', 'arrival_order', 'receipt', 'demand_sd_previous_12'):
            value = np.array([row[field] for row in rows])
            line.update({f'{field}_min': value.min(), f'{field}_median': np.median(value),
                         f'{field}_p90': np.quantile(value, .9), f'{field}_max': value.max()})
        line['shortage_snapshots'] = sum(row['local_shortage'] for row in rows)
        coverage_summary.append(line)
    return metrics, action_rows, coverage, summary, time_summary, actions, coverage_summary


def auc_interval(label, probability, paths, seed):
    """Weighted Mann–Whitney AUC with demand-path weights and tie correction."""
    _, rank = np.unique(probability, return_inverse=True)
    n_ranks = rank.max() + 1
    _, group = np.unique(paths, return_inverse=True)
    n_paths = group.max() + 1
    positive = label == 1
    weight = np.random.default_rng(seed).multinomial(n_paths, np.full(n_paths, 1 / n_paths), size=AUC_BOOTSTRAPS)
    aucs = []
    for w in weight:
        pos = np.bincount(rank[positive], w[group[positive]], minlength=n_ranks)
        neg = np.bincount(rank[~positive], w[group[~positive]], minlength=n_ranks)
        aucs.append(pos @ (np.cumsum(neg) - .5 * neg) / (pos.sum() * neg.sum()))
    return np.quantile(aucs, ALPHA)


def classification_metrics(label, probability, paths, seed, primary):
    outcome = probability >= .5
    balanced = ((outcome[label == 1]).mean() + (~outcome[label == 0]).mean()) / 2
    clipped = np.clip(probability, np.finfo(float).eps, 1 - np.finfo(float).eps)
    loss = -np.log(np.where(label == 1, clipped, 1 - clipped))
    squared = (probability - label) ** 2
    mean, ci = intervals(np.column_stack((outcome == label, loss, squared)), paths, seed)
    result = {'n_rows': len(label), 'n_paths': len(np.unique(paths)), 'accuracy': mean[0],
              'accuracy_lo': ci[0, 0], 'accuracy_hi': ci[1, 0], 'balanced_accuracy': balanced,
              'roc_auc': roc_auc_score(label, probability), 'roc_auc_lo': '', 'roc_auc_hi': '',
              'log_loss': mean[1], 'log_loss_lo': ci[0, 1], 'log_loss_hi': ci[1, 1],
              'brier': mean[2], 'brier_lo': ci[0, 2], 'brier_hi': ci[1, 2],
              'tn': int(((label == 0) & ~outcome).sum()), 'fp': int(((label == 0) & outcome).sum()),
              'fn': int(((label == 1) & ~outcome).sum()), 'tp': int(((label == 1) & outcome).sum())}
    if primary:
        result['roc_auc_lo'], result['roc_auc_hi'] = auc_interval(label, probability, paths, seed)
    return result


def summarize_identification(raw, settings, seed):
    scores, by_time, calibration, tuning, linked = [], [], [], [], {}
    for behavior in settings['behaviors']:
        data = load(raw / 'rollouts' / f'{behavior}.npz')
        test = data['split'] == 'test'
        for target in TARGETS:
            for length in settings['history_lengths']:
                result = load(raw / 'identify' / f'{behavior}-{target}-{length:02}.npz')
                np.testing.assert_array_equal(result['episode_id'], data['episode_id'][test])
                np.testing.assert_array_equal(result['label_b'], data[f'{target}_label_b'][test])
                for m, model in enumerate(result['model']):
                    context = {'warehouse_behavior_policy': behavior, 'target': target,
                               'history_length': length, 'model': str(model)}
                    tuning.append({**context, 'candidate_1': result['validation_candidates'][m, 0],
                                   'candidate_2': result['validation_candidates'][m, 1],
                                   'log_loss_1': result['validation_log_loss'][m, 0].round(SCORE_DECIMALS),
                                   'log_loss_2': result['validation_log_loss'][m, 1].round(SCORE_DECIMALS),
                                   'selected': result['selected'][m], 'seed': result['random_state'].item()})
                    proba = result['probability_b'][m].round(SCORE_DECIMALS)
                    periods = proba.shape[1]
                    label = np.repeat(result['label_b'], periods)
                    path = np.repeat(result['demand_path_id'], periods)
                    probability = proba.ravel()
                    primary = model == 'forest' and length == 10
                    aggregate = classification_metrics(label, probability, path, seed, primary)
                    bin_index = np.minimum((probability * 10).astype(int), 9)
                    ece = 0.
                    for b in range(10):
                        mask = bin_index == b
                        if mask.any():
                            predicted, observed = probability[mask].mean(), label[mask].mean()
                            ece += mask.mean() * abs(predicted - observed)
                            calibration.append({**context, 'bin': b, 'n': mask.sum(),
                                                'mean_probability_b': predicted, 'observed_fraction_b': observed})
                    scores.append({**context, **aggregate, 'ece_10_bins': ece})
                    for start in range(0, periods, 10):
                        stop = min(periods, start + 10)
                        width = stop - start
                        performance = classification_metrics(np.repeat(result['label_b'], width),
                                                             proba[:, start:stop].ravel(),
                                                             np.repeat(result['demand_path_id'], width), seed, False)
                        by_time.append({**context, 'start_period': start, 'end_period': stop - 1, **performance})
                    if primary:
                        for snapshot, y, p in zip(result['snapshot_id'].ravel(), label, probability, strict=True):
                            linked[int(snapshot), target] = (int((p >= .5) == y), p)
    return scores, by_time, calibration, tuning, linked


def export(raw, output):
    from .plots import render

    manifest = json.loads((raw / 'manifest.json').read_text())
    settings = manifest['settings']
    seed = derived_seed(settings['seed'], 4)
    metrics, action_rows, coverage, decision, by_snapshot_time, actions, regimes = summarize_decisions(
        raw, settings, seed)
    scores, by_time, calibration, tuning, linked = summarize_identification(raw, settings, seed)
    joined = []
    for row in metrics:
        correct, probability = linked[row['snapshot_id'], row['target']]
        joined.append({**row, 'correct': correct, 'probability_b': probability})
    link_summary = summarize_groups(joined, ('warehouse_behavior_policy', 'target', 'continuation', 'correct'),
                                    ('heldout_value', 'plugin_value'), seed)
    comparisons = []
    paired_keys = ('snapshot_id', 'warehouse_behavior_policy', 'continuation', 'demand_path_id')
    paired_measures = ('heldout_value', 'plugin_value', 'point_disagreement', 'confirmed_disagreement')
    for pair, rows in grouped(metrics, paired_keys):
        by_target = {row['target']: row for row in rows}
        comparisons.append({**dict(zip(paired_keys, pair)), **{
            field: by_target['distributor'][field] - by_target['retailer'][field] for field in paired_measures
        }})
    contrasts = summarize_groups(comparisons, ('warehouse_behavior_policy', 'continuation'),
                                paired_measures, seed)
    operational = []
    keys = ('warehouse_behavior_policy', 'target', 'continuation', 'adjustment')
    fields = [f'{field}_{policy}' for field in (*[f'{stage}_cost' for stage in STAGES], *OPERATIONS)
              for policy in ('b', 's')]
    for condition, rows in grouped(action_rows, keys):
        operational.append({**dict(zip(keys, condition)), 'n_snapshots': len(rows),
                            **{field: np.mean([row[field] for row in rows]) for field in fields}})
    for name, rows in {
        'decision_summary': decision, 'decision_by_time': by_snapshot_time, 'action_costs': actions,
        'stage_operations': operational, 'partner_contrasts': contrasts,
        'snapshot_coverage': regimes, 'classification': scores, 'classification_by_time': by_time,
        'calibration': calibration, 'classifier_selection': tuning, 'linked_summary': link_summary,
    }.items():
        write_csv(output / f'{name}.csv', rows)
    for name, rows in {'snapshot_estimates': joined, 'snapshot_context': coverage,
                       'action_estimates': action_rows}.items():
        write_csv(raw / 'derived' / f'{name}.csv', rows)
    write_json(output / 'run.json', {**manifest, 'bootstrap_seed': seed, 'bootstrap_reps': BOOTSTRAPS,
                                     'auc_bootstrap_reps': AUC_BOOTSTRAPS, 'snapshot_count': len(coverage),
                                     'counterfactual_branch_count': len(action_rows) * 2 * settings['replications'],
                                     'replication_comparison': [settings['replications'] // 2,
                                                                settings['replications']]})
    render(output, settings, decision, actions, joined, scores, by_time, calibration)
