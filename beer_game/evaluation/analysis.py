"""Compare matched Warehouse rollouts, operations, and frozen reconstruction predictors."""
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from beer_game.simulator.layout import COMBINATIONS, STAGES

from .tables import write_rows

TARGETS = ('il', 'oo', 'order')
NEIGHBORS = ('retailer', 'distributor')
PREDICTORS = ('mean', 'ridge', 'am')
RIDGE_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1)
OPERATION_METRICS = ('cost', 'holding', 'backlog', 'order_mean', 'order_variance',
                     'receipts', 'shipments', 'bullwhip')
MODELS = ('mixed', 'matched', 'am', 'oracle')


def fit_ridge(training, validation):
    x_train = training['history'].reshape(-1, 50).astype(np.float64)
    y_train = training['target'].reshape(-1, 6).astype(np.float64)
    x_val = validation['history'].reshape(-1, 50)
    y_val = validation['target'].reshape(-1, 6)
    feature_mean = x_train.mean(axis=0)
    feature_scale = x_train.std(axis=0)
    feature_scale[feature_scale == 0] = 1
    target_mean = y_train.mean(axis=0)
    x_train = (x_train - feature_mean) / feature_scale
    x_val = (x_val - feature_mean) / feature_scale
    covariance = (x_train.T @ x_train) / len(x_train)
    cross_covariance = (x_train.T @ (y_train - target_mean)) / len(x_train)
    identity = np.eye(x_train.shape[1])
    weights = np.stack([np.linalg.solve(covariance + alpha * identity, cross_covariance)
                        for alpha in RIDGE_GRID])
    validation_mse = np.stack([np.mean((x_val @ weight + target_mean - y_val) ** 2, axis=0)
                               for weight in weights])
    selection = np.argmin(validation_mse, axis=0)
    columns = np.arange(len(selection))
    return (feature_mean, feature_scale, target_mean, weights[selection, :, columns].T,
            selection, validation_mse)


def prediction_rows(test, train, validation, seed):
    for source in (train, validation):
        if source['seed'] != seed or source['checkpoint_episode'] != test['checkpoint_episode']:
            raise ValueError('Prediction baseline data came from a different checkpoint')
    location, scale, y_mean, weights, selected, val_mse = fit_ridge(train, validation)
    x = (test['history'].reshape(-1, 50) - location) / scale
    target = test['target'].astype(np.float64)
    predictions = (y_mean.reshape(2, 3), (x @ weights + y_mean).reshape(target.shape),
                   test['prediction'])
    residuals = np.stack([prediction - target for prediction in predictions])
    combinations = test['combination']
    metadata = []
    for index, neighbor in enumerate(NEIGHBORS):
        for target_index, target_name in enumerate(TARGETS):
            col = index * len(TARGETS) + target_index
            for rank, (alpha, mse) in enumerate(zip(RIDGE_GRID, val_mse[:, col], strict=True)):
                metadata.append((seed, neighbor, target_name, alpha, mse, rank == selected[col]))
    episode_rmse = np.mean(residuals[2] ** 2, axis=1) ** .5
    cost = test['cost'].mean(axis=1).sum(axis=1)
    associations = []
    for combination in COMBINATIONS:
        mask = combinations == combination
        rmse = episode_rmse[mask]
        outcome = cost[mask]
        associations.extend((seed, combination, path_id, value, *error.ravel())
                            for path_id, value, error in zip(test['path_id'][mask], outcome, rmse))
    return target, residuals, combinations, metadata, associations


def score_predictions(seed, combination, target, residuals):
    mse = np.mean(residuals ** 2, axis=(1, 2))
    mae = np.mean(np.abs(residuals), axis=(1, 2))
    means, stds = target.mean(axis=(0, 1)), target.std(axis=(0, 1))
    for predictor, name in enumerate(PREDICTORS):
        for side, neighbor in enumerate(NEIGHBORS):
            for column, variable in enumerate(TARGETS):
                reference = mse[0, side, column]
                value = mse[predictor, side, column]
                yield (seed, combination, neighbor, variable, name, mae[predictor, side, column],
                       np.sqrt(value), means[side, column], stds[side, column],
                       1 - value / reference if reference else '', target.shape[0] * target.shape[1])


def correlation_rows(episodes):
    seed_groups = defaultdict(list)
    for row in episodes:
        seed_groups[row[:2]].append(row[3:])
    centered = defaultdict(list)
    for (seed, _), values in seed_groups.items():
        a = np.asarray(values, dtype=float)
        a -= a.mean(axis=0)
        centered[seed].append(a)
        centered['all'].append(a)
    for seed, values in centered.items():
        a = np.concatenate(values, axis=0)
        for i, neighbor in enumerate(NEIGHBORS):
            for j, target in enumerate(TARGETS):
                error = a[:, 1 + i * len(TARGETS) + j]
                r = np.corrcoef(a[:, 0], error)[0, 1] if np.std(error) and np.std(a[:, 0]) else ''
                yield seed, neighbor, target, len(a), r


def operations(data, seed, model):
    combination, path_ids = data['combination'], data['path_id']
    inventory, orders = data['closing_il'], data['order']
    demand_var = data['demand'].var(axis=1)[:, None]
    order_var = orders.var(axis=1)
    bullwhip = np.divide(order_var, demand_var, out=np.full_like(order_var, np.nan),
                         where=demand_var != 0)
    metrics = np.stack((
        data['cost'].mean(axis=1), np.maximum(inventory, 0).mean(axis=1),
        np.maximum(-inventory, 0).mean(axis=1), orders.mean(axis=1), order_var,
        data['receipt'].mean(axis=1), data['shipment'].mean(axis=1), bullwhip,
    ), axis=-1)
    rows = [(seed, model, combo, path_id, stage, *values)
            for combo, path_id, episode in zip(combination, path_ids, metrics, strict=True)
            for stage, values in zip(STAGES, episode, strict=True)]
    adjustment = data['adjustment']
    frequencies = [
        (seed, model, combo, value, np.mean(adjustment[combination == combo] == value))
        for combo in COMBINATIONS for value in range(-2, 3)
    ]
    costs = data['cost'].mean(axis=1).sum(axis=1)
    return rows, frequencies, dict(zip(zip(combination, path_ids), costs, strict=True))


def trajectories(samples, output):
    for combo in ('BBB', 'SSS'):
        figure, axes = plt.subplots(4, 3, figsize=(13, 8), sharex=True, layout='constrained')
        for model, record in samples.items():
            for stage, row in enumerate(axes):
                row[0].plot(record[combo]['order'][:, stage], label=model, linewidth=1)
                row[1].plot(record[combo]['closing_il'][:, stage], linewidth=1)
                row[2].plot(record[combo]['receipt'][:, stage], linewidth=1)
                row[0].set_ylabel(STAGES[stage].capitalize())
        for ax, title in zip(axes[0], ('Orders', 'Closing net inventory', 'Receipts')):
            ax.set_title(title)
        for ax in axes[-1]:
            ax.set_xlabel('Period (zero-based)')
        axes[0, 0].legend(fontsize=8, ncol=2)
        figure.suptitle(f'{combo} | training seed 4 | shared demand path 0')
        figure.savefig(output / f'trajectory_{combo}.png', dpi=150)
        plt.close(figure)


def analyze(rollouts, output, split, seeds, models, baselines=True):
    output.mkdir(parents=True, exist_ok=True)
    operational, actions, paired, prediction, penalties, associations = [], [], [], [], [], []
    samples, prediction_pool = {}, []
    seed_differences = defaultdict(list)
    means = defaultdict(list)
    groups = defaultdict(list)
    common_demand = None
    for seed in seeds:
        seed_costs = {}
        for model in models:
            prefix = rollouts / f'{model}-mixed-{seed}'
            with np.load(f'{prefix}-{split}.npz') as data:
                if (data['model'], data['seed'], data['split']) != (model, seed, split):
                    raise ValueError(f'Unexpected rollout metadata: {prefix}-{split}')
                keys = list(zip(data['combination'], data['path_id'], strict=True))
                demand = data['demand']
                if common_demand is None:
                    common_demand = dict(zip(keys, demand, strict=True))
                if (len(set(keys)) != len(keys) or set(keys) != common_demand.keys()
                        or any(not np.array_equal(path, common_demand[key])
                               for key, path in zip(keys, demand, strict=True))):
                    raise ValueError(f'Unmatched demand paths: {prefix}-{split}')
                rows, frequencies, seed_costs[model] = operations(data, seed, model)
                operational.extend(rows)
                actions.extend(frequencies)
                if seed == 4:
                    combos, ids = data['combination'], data['path_id']
                    inputs = {key: data[key] for key in ('order', 'closing_il', 'receipt')}
                    samples[model] = {combo: {key: values[(combos == combo) & (ids == 0)][0]
                                              for key, values in inputs.items()}
                                      for combo in ('BBB', 'SSS')}
                if model == 'am' and baselines:
                    with (np.load(f'{prefix}-prediction_train.npz') as train,
                          np.load(f'{prefix}-validation.npz') as validation):
                        target, residuals, combos, ridge, assoc = prediction_rows(data, train, validation, seed)
                    prediction_pool.append((target, residuals, combos))
                    penalties.extend(ridge)
                    associations.extend(assoc)
                    for combo in (*COMBINATIONS, 'all'):
                        mask = combos == combo if combo != 'all' else slice(None)
                        prediction.extend(score_predictions(seed, combo, target[mask], residuals[:, mask]))

        reference = seed_costs['am']
        for model, costs in seed_costs.items():
            for (combo, _), cost in costs.items():
                means[seed, model, combo].append(cost)
                means[seed, model, 'all'].append(cost)
        for baseline in models:
            if baseline == 'am':
                continue
            differences = []
            for (combo, path_id), cost in reference.items():
                control = seed_costs[baseline][combo, path_id]
                differences.append(cost - control)
                paired.append((seed, combo, path_id, baseline, cost, control, cost - control))
                groups[baseline, seed, combo].append(cost - control)
                groups[baseline, seed, f'Distributor {combo[1]}'].append(cost - control)
            seed_differences[baseline].append((seed, np.mean(differences)))

    write_rows(output / 'operations.csv', ('seed', 'model', 'combination', 'path_id', 'stage',
               *OPERATION_METRICS), operational)
    aggregate = defaultdict(list)
    for seed, model, combo, _, stage, *metrics in operational:
        for key in ((seed, model, combo, stage), (seed, model, 'all', stage),
                    ('all', model, combo, stage), ('all', model, 'all', stage)):
            aggregate[key].append(metrics)
    # A constant-demand path has no bullwhip ratio. Emit its missing value explicitly.
    write_rows(output / 'operations_summary.csv', ('seed', 'model', 'combination', 'stage',
               *OPERATION_METRICS), ((*key, *np.nanmean(values, axis=0)) for key, values in aggregate.items()))
    write_rows(output / 'actions.csv', ('seed', 'model', 'combination', 'adjustment', 'share'), actions)
    write_rows(output / 'paired.csv', ('seed', 'combination', 'path_id', 'baseline', 'am', 'control',
               'difference'), paired)
    write_rows(output / 'seed_costs.csv', ('model', 'seed', 'combination', 'cost'),
               [(model, seed, combo, np.mean(values)) for (seed, model, combo), values in means.items()])
    write_rows(output / 'seed_differences.csv', ('baseline', 'seed', 'difference'),
               [(model, seed, cost) for model, rows in seed_differences.items() for seed, cost in rows])
    write_rows(output / 'group_differences.csv', ('baseline', 'seed', 'group', 'difference'),
               [(*key, np.mean(costs)) for key, costs in groups.items()])
    intervals = []
    for baseline, rows in seed_differences.items():
        values = np.array([difference for _, difference in rows])
        mean, n = values.mean(), len(values)
        std = values.std(ddof=1) if n > 1 else np.nan
        # Two-sided 95% Student t quantiles for the protocol's 3- and 5-seed comparisons.
        t = {3: 4.302653, 5: 2.776445}.get(n, np.nan)
        half_width = t * std / np.sqrt(n)
        intervals.append((baseline, n, mean, std, mean - half_width, mean + half_width))
    write_rows(output / 'paired_summary.csv',
               ('baseline', 'seeds', 'mean_difference', 'seed_sd', 'ci95_low', 'ci95_high'), intervals)
    if samples:
        trajectories(samples, output)
    if prediction_pool:
        targets, errors, groups = zip(*prediction_pool)
        target, residuals = np.concatenate(targets), np.concatenate(errors, axis=1)
        combos = np.concatenate(groups)
        for combo in (*COMBINATIONS, 'all'):
            mask = combos == combo if combo != 'all' else slice(None)
            prediction.extend(score_predictions('all', combo, target[mask], residuals[:, mask]))
        write_rows(output / 'prediction.csv', ('seed', 'combination', 'neighbor', 'target', 'predictor',
                   'mae', 'rmse', 'target_mean', 'target_sd', 'skill', 'periods'), prediction)
        write_rows(output / 'ridge_validation.csv', ('seed', 'neighbor', 'target', 'penalty',
                   'validation_mse', 'selected'), penalties)
        write_rows(output / 'error_and_cost.csv', ('seed', 'combination', 'path_id', 'cost',
                   *(f'{neighbor}_{target}_rmse' for neighbor in NEIGHBORS for target in TARGETS)), associations)
        write_rows(output / 'error_cost_correlations.csv', ('seed', 'neighbor', 'target',
                   'episodes', 'within_seed_combination_r'), correlation_rows(associations))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rollouts', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--split', choices=('legacy_test', 'final'), required=True)
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--models', choices=MODELS, nargs='+', default=MODELS)
    parser.add_argument('--without-prediction-baselines', action='store_true')
    args = parser.parse_args()
    analyze(args.rollouts, args.output, args.split, args.seeds, args.models,
            not args.without_prediction_baselines)
