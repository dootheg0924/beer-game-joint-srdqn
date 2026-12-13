"""Re-evaluate locked checkpoints and export episode- and training-seed statistics."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import t as student_t

from beer_game.experiments.demand import file_hash, load_split
from beer_game.experiments.partner_diagnostics.data import atomic_write, write_json, write_npz
from beer_game.simulator.layout import COMBINATIONS, STAGES, WAREHOUSE

from .evaluate import evaluate
from .model import AUXILIARY, METHODS, SupplyGame

CONTRASTS = (('supply_joint', 'supply_matched'), ('supply_joint', 'mixed'),
             ('supply_joint', 'supply_detached'), ('supply_matched', 'mixed'))
OP_NAMES = ('warehouse_holding', 'warehouse_backlog', 'mean_order', 'mean_squared_order', 'mean_receipt')


def csv_file(path, rows):
    if not rows:
        return
    def emit(file):
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    atomic_write(path, emit)


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def validated(directory, budget):
    summary = json.loads((directory / 'summary.json').read_text())
    meta = json.loads((directory / 'config.json').read_text())['lock']
    spec = meta['settings']
    protocol = spec['protocol']
    expected = sorted({*range(protocol['validate_every'], budget + 1, protocol['validate_every']), budget})
    files = sorted((directory / 'validation').glob('*.npz'))
    if [int(p.stem) for p in files] != expected or summary['episode'] != budget:
        raise ValueError(f'Incomplete validation series: {directory}')
    costs = []
    for path in files:
        episode = int(path.stem)
        arr = read_npz(path)
        n = protocol['validation_paths']
        np.testing.assert_array_equal(arr['partners'], np.repeat(COMBINATIONS, n))
        np.testing.assert_array_equal(arr['path_id'], np.tile(np.arange(n), len(COMBINATIONS)))
        np.testing.assert_allclose(arr['stage_cost'].sum(axis=1), arr['cost'], atol=1e-10)
        expected_updates = episode * protocol['horizon'] - protocol['warmup'] + 1
        if int(arr['updates']) != expected_updates or int(arr['interactions']) != episode * protocol['horizon']:
            raise ValueError(f'Wrong update budget: {directory}/{path.name}')
        costs.append((float(arr['cost'].mean()), episode, arr))
    best_cost, best_episode, _ = min(costs, key=lambda item: (item[0], item[1]))
    if best_cost != summary['validation_cost'] or best_episode != summary['best_episode']:
        raise ValueError(f'Wrong validation checkpoint: {directory}')
    if summary['updates'] != int(costs[-1][2]['updates']):
        raise ValueError(f'Wrong final update count: {directory}')
    expected_syncs = (summary['updates'] - 1) // protocol['target_interval'] + 1
    if summary['syncs'] != expected_syncs:
        raise ValueError(f'Wrong target synchronization count: {directory}')
    return summary, meta, costs


def evaluate_cases(root, stage, runs):
    split_dir = root / 'splits'
    manifest_hash = file_hash(split_dir / 'manifest.json')
    checked = [(name, *validated(root / stage / name, budget)[:2]) for name, _, _, _, budget in runs]
    for _, _, meta in checked:
        if meta['split_sha256'] != manifest_hash:
            raise ValueError('Final evaluation split differs from the training lock')
    if stage != 'smoke':
        first = checked[0][2]
        schedule = {}
        for name, run, meta in checked:
            if meta['source_sha256'] != first['source_sha256']:
                raise ValueError(f'Incompatible training source: {name}')
            seed = meta['settings']['seed']
            previous = schedule.setdefault(seed, run['schedule_sha256'])
            if previous != run['schedule_sha256']:
                raise ValueError(f'Unpaired exposure schedule: {name}')
        lock = root / 'final_selection.json'
        chosen = {}
        for name, summary, _ in checked:
            best = root / stage / name / summary['best']
            chosen[name] = {'episode': summary['best_episode'], 'summary_sha256': file_hash(
                            root / stage / name / 'summary.json'),
                            'weights_sha256': {p.name: file_hash(p) for p in sorted(best.glob('network.*'))}}
        record = {'split_manifest_sha256': manifest_hash, 'cases': chosen}
        if lock.exists() and json.loads(lock.read_text()) != record:
            raise ValueError('The final checkpoint list has already been locked')
        write_json(lock, record)
    if stage == 'smoke':
        from .data import SMOKE_SEED
        full = np.random.default_rng(SMOKE_SEED).integers(0, 3, size=(4, 100), dtype=np.uint8)
    else:
        full = load_split(split_dir, 'final')
    from argparse import Namespace

    for name, summary, meta in checked:
        directory = root / stage / name
        destination = directory / 'final.npz'
        if destination.exists():
            existing = read_npz(destination)
            if int(existing['checkpoint_episode']) != summary['best_episode']:
                raise ValueError(f'Stale frozen evaluation: {directory}')
            continue
        spec = meta['settings']
        with TemporaryDirectory() as scratch:
            config = Namespace(**{**spec['simulator'], 'model_dir': scratch})
            game = SupplyGame(config)
            brain = game.players[WAREHOUSE].brain
            try:
                best = directory / summary['best'] / 'network'
                brain.saver.restore(brain.session, str(best.resolve()))
                demand = full[:4 if stage == 'smoke' else len(full), :config.Ttest]
                result = evaluate(brain, demand, capture=True)
                write_npz(destination, **result, checkpoint_episode=summary['best_episode'], method=spec['method'],
                          seed=spec['seed'], split_manifest_sha256=manifest_hash)
                print(f'final {name} cost={result["cost"].mean():.5f}', flush=True)
            finally:
                brain.train_writer.close()
                brain.session.close()


def interval(values):
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    if len(values) < 2:
        return float(mean), '', '', ''
    sd = values.std(ddof=1)
    radius = student_t.ppf(.975, len(values) - 1) * sd / np.sqrt(len(values))
    return float(mean), float(sd), float(mean - radius), float(mean + radius)


def supply_rows(record, context):
    data = record['prediction']
    ref = record['target']
    rows = []
    for j, name in enumerate(('near', 'far')):
        valid = record['mask'][:, j]
        actual = ref[:, valid, j].ravel().astype(float)
        prediction = data[:, valid, j].ravel().astype(float)
        error = prediction - actual
        mse = np.mean(error ** 2)
        mean = record['normalizer_mean'][j].item()
        scale = record['normalizer_scale'][j].item()
        rows.append({**context, 'head': name, 'count': len(error), 'mask_rate': valid.mean(),
                     'rmse': np.sqrt(mse), 'mae': np.mean(np.abs(error)), 'r2': 1 - mse / np.var(actual)
                     if np.var(actual) else '', 'normalized_mse': mse / scale ** 2,
                     'training_mean_rmse': np.sqrt(np.mean((actual - mean) ** 2)),
                     'training_mean': mean, 'training_scale': scale,
                     'target_mean': actual.mean(), 'target_sd': actual.std(),
                     'prediction_mean': prediction.mean(), 'prediction_sd': prediction.std()})
    return rows


def export(root, output, stage):
    from .plots import plots
    status_rows, pilot, curves, budgets, diagnostics = [], [], [], [], []
    seeds, combos, forecast, episodes = [], [], [], []
    from .__main__ import cases
    selection_file = root / 'selection.json'
    weight_lock = json.loads(selection_file.read_text())['lambda'] if selection_file.exists() else None

    def context_for(directory, method, seed):
        return {'method': method, 'seed': seed, 'run': directory.name}

    for phase in (('pilot', 'main') if stage == 'main' else ('smoke',)):
        for name, method, seed, weight, budget in cases(phase, weight_lock):
            directory = root / phase / name
            ctx = context_for(directory, method, seed)
            completed = (directory / 'summary.json').exists()
            progress = directory / 'progress.json'
            progress_values = json.loads(progress.read_text()) if progress.exists() else {}
            status = {'stage': phase, **ctx, 'lambda': weight if weight is not None else '', 'budget': budget,
                      'status': 'completed' if completed else
                      ('failed' if (directory / 'failure.json').exists() else 'pending'),
                      'episode': progress_values.get('episode', 0), 'updates': progress_values.get('updates', 0),
                      'interactions': progress_values.get('interactions', 0), 'seconds': progress_values.get('seconds', 0)}
            status_rows.append(status)
            if not completed:
                continue
            summary, meta, values = validated(directory, budget)
            context = {'method': method, 'seed': seed}
            spec = meta['settings']
            status.update(episode=summary['episode'], updates=summary['updates'],
                          interactions=summary['interactions'], seconds=summary['seconds'])
            if phase == 'pilot':
                pilot.append({**context, 'lambda': weight, 'best_episode': summary['best_episode'],
                              'validation_cost': summary['validation_cost'], 'updates': summary['updates'],
                              'seconds': summary['seconds']})
                continue
            best = np.inf
            for cost, episode, info in values:
                best = min(best, cost)
                item = {**context, 'episode': episode, 'environment_steps': int(info['interactions']),
                        'td_updates': int(info['updates']), 'raw_cost': cost, 'best_so_far': best}
                curves.append(item)
                if episode % 1000 == 0 or stage == 'smoke':
                    budgets.append(item)
            for path in sorted((directory / 'diagnostics').glob('*.json')):
                diag = json.loads(path.read_text())
                n = diag['count']
                b = spec['protocol']['batch']
                diagnostics.append({**context, 'episode': diag['episode'], 'interactions': diag['interactions'],
                                    'updates': diag['updates'], 'td_loss': diag['td'] / n if n else '',
                                    'aux_loss': diag['aux'] / n if n and method in AUXILIARY else '',
                                    'near_valid_ratio': diag['near_valid'] / (n * b) if n and method in AUXILIARY else '',
                                    'far_valid_ratio': diag['far_valid'] / (n * b) if n and method in AUXILIARY else '',
                                    'learning_rate': diag['learning_rate'] / n if n else '',
                                    'syncs': diag['syncs'], 'epsilon': diag['epsilon'], 'seconds': diag['seconds']})
            path = directory / 'final.npz'
            if not path.exists():
                continue
            arr = read_npz(path)
            np.testing.assert_allclose(arr['stage_cost'].sum(axis=1), arr['cost'], atol=1e-10)
            stages = dict(zip(STAGES, arr['stage_cost'].mean(axis=0), strict=True))
            ops = dict(zip(OP_NAMES, arr['operations'].mean(axis=0), strict=True))
            ops['order_variance'] = ops['mean_squared_order'] - ops['mean_order'] ** 2
            seeds.append({**context, 'cost': arr['cost'].mean(), **stages, **ops,
                          **{key: summary[key] for key in ('best_episode', 'validation_cost', 'episode', 'best',
                             'last', 'interactions', 'updates', 'syncs', 'inference_parameters', 'decoder_parameters',
                             'online_trainable_parameters', 'seconds', 'restarts')},
                          'near_training_labels': summary['normalizer_samples'][0],
                          'far_training_labels': summary['normalizer_samples'][1],
                          'near_minibatch_valid': summary['valid_samples'][0],
                          'far_minibatch_valid': summary['valid_samples'][1]})
            for combination in COMBINATIONS:
                use = arr['partners'] == combination
                combos.append({**context, 'partners': combination, 'cost': arr['cost'][use].mean(),
                               **dict(zip(STAGES, arr['stage_cost'][use].mean(axis=0), strict=True))})
            for i, cost in enumerate(arr['cost']):
                episodes.append({**context, 'checkpoint_episode': summary['best_episode'],
                                 'path_id': arr['path_id'][i], 'partners': arr['partners'][i], 'cost': cost,
                                 **dict(zip(STAGES, arr['stage_cost'][i], strict=True)),
                                 **dict(zip(OP_NAMES, arr['operations'][i], strict=True))})
            if method in AUXILIARY:
                forecast.extend(supply_rows(arr, context))
    models, pairs, pair_seeds, budget_models, forecast_models = [], [], [], [], []
    by_method = {method: {row['seed']: row for row in seeds if row['method'] == method} for method in METHODS}
    for method, rows in by_method.items():
        if rows:
            mean, sd, lo, hi = interval([row['cost'] for row in rows.values()])
            models.append({'method': method, 'n_seeds': len(rows), 'mean': mean, 'sd': sd, 'lo': lo, 'hi': hi,
                           **{s: np.mean([x[s] for x in rows.values()]) for s in STAGES}})
    for a, b in CONTRASTS:
        matching = sorted(by_method[a].keys() & by_method[b].keys())
        if matching:
            difference = [by_method[a][seed]['cost'] - by_method[b][seed]['cost'] for seed in matching]
            mean, sd, lo, hi = interval(difference)
            pairs.append({'method': a, 'reference': b, 'n_seeds': len(matching),
                          'mean_difference': mean, 'sd': sd, 'lo': lo, 'hi': hi})
            pair_seeds.extend({'method': a, 'reference': b, 'seed': seed, 'difference': diff}
                              for seed, diff in zip(matching, difference, strict=True))
    for method in METHODS:
        for episode in sorted({row['episode'] for row in budgets}):
            rows = [row for row in budgets if row['method'] == method and row['episode'] == episode]
            if rows:
                budget_models.append({'method': method, 'episode': episode, 'n_seeds': len(rows),
                                      'environment_steps': rows[0]['environment_steps'],
                                      'td_updates': rows[0]['td_updates'],
                                      'mean_raw_cost': np.mean([r['raw_cost'] for r in rows]),
                                      'mean_best_so_far': np.mean([r['best_so_far'] for r in rows])})
    forecast_stats = ('rmse', 'mae', 'r2', 'normalized_mse', 'training_mean_rmse',
                      'target_mean', 'prediction_mean', 'mask_rate')
    for method in AUXILIARY:
        for head in ('near', 'far'):
            rows = [row for row in forecast if row['method'] == method and row['head'] == head]
            if rows:
                forecast_models.append({'method': method, 'head': head, 'n_seeds': len(rows),
                                        'total_targets': sum(r['count'] for r in rows),
                                        **{key: np.mean([r[key] for r in rows])
                                           if all(r[key] != '' for r in rows) else '' for key in forecast_stats}})
    for name, table in {'runs': status_rows, 'pilot': pilot, 'validation_curve': curves, 'common_budget': budgets,
                        'common_budget_models': budget_models, 'forecast_models': forecast_models,
                        'diagnostics': diagnostics, 'final_seeds': seeds, 'final_models': models,
                        'final_combinations': combos, 'forecast': forecast, 'paired': pairs,
                        'paired_seeds': pair_seeds}.items():
        csv_file(output / f'{name}.csv', table)
    csv_file(root / f'{stage}_final_episodes.csv', episodes)
    if selection_file.exists():
        write_json(output / 'selection.json', json.loads(selection_file.read_text()))
    if (root / 'final_selection.json').exists():
        write_json(output / 'final_selection.json', json.loads((root / 'final_selection.json').read_text()))
    write_json(output / 'splits.json', json.loads((root / 'splits/manifest.json').read_text()))
    plots(output, curves, seeds, pair_seeds, models, forecast, diagnostics)
