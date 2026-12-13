"""Run the RQ1 validation pilot, lock its protocol, and evaluate the long study."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

import matplotlib.pyplot as plt

from beer_game.evaluation.summarize import validation_costs
from beer_game.evaluation.tables import write_rows
from .demand import generate

MODELS = ('mixed', 'matched', 'am')
PILOT_RATES = ('0.00025', '0.0001')
PILOT_SEEDS = (4, 5)
LONG_SEEDS = (4, 5, 6, 7, 8)
PILOT_EPISODES = 1200
LONG_EPISODES = 5000
RUN_ARGS = ('--horizon', '100', '--warmup', '5000', '--target-interval', '1000',
            '--validate-every', '200', '--validation-paths', '32', '--test-paths', '100',
            '--diagnostics-every', '100', '--validation-only')


def command(module, args, logfile):
    environment = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                   'TF_NUM_INTEROP_THREADS': '1', 'TF_CPP_MIN_LOG_LEVEL': '3'}
    with logfile.open('w') as log:
        subprocess.run([sys.executable, "-m", module, *map(str, args)], env=environment,
                       check=True, stdout=log, stderr=subprocess.STDOUT)


def train(root, split_dir, rate, model, seed, episodes, name):
    directory = root / name
    expected = {'model': model, 'seed': seed, 'episodes': episodes, 'learning_rate': float(rate)}
    if not (directory / 'summary.json').is_file():
        if directory.exists():
            raise RuntimeError(f'Incomplete run exists at {directory}')
        command('beer_game.experiments.train', (*RUN_ARGS, '--model', model, '--seed', seed,
                '--episodes', episodes, '--learning-rate', rate,
                '--split-dir', split_dir, '--output', directory), root / f'{name}.log')
    run, summary = check_run(directory, expected, split_dir)
    print(f'{name}: best episode={summary["best_episode"]}, validation={summary["validation_cost"]:.3f}, '
          f'{summary["seconds"]:.0f}s', flush=True)
    return run, summary


def check_run(directory, expected, split_dir):
    saved = json.loads(directory.joinpath('config.json').read_text())
    run = saved['run']
    summary = json.loads(directory.joinpath('summary.json').read_text())
    if any(run[key] != value for key, value in expected.items()):
        raise ValueError(f'Configuration mismatch in {directory}')
    expected_settings = dict(horizon=100, warmup=5000, target_interval=1000, validate_every=200,
                             validation_paths=32, test_paths=100, diagnostics_every=100,
                             validation_only=True)
    if (any(run[key] != value for key, value in expected_settings.items())
            or Path(run['split_dir']).resolve() != split_dir.resolve()
            or saved['provenance']['split'] != json.loads((split_dir / 'manifest.json').read_text())):
        raise ValueError(f'Validation protocol mismatch in {directory}')
    curves = validation_costs(directory, run)
    best = min(curves, key=curves.get)
    interactions = run['episodes'] * run['horizon']
    if (best != summary['best_episode'] or abs(curves[best] - summary['validation_cost']) > 1e-8
            or summary['updates'] != interactions - run['warmup'] + 1
            or summary['interactions'] != interactions):
        raise ValueError(f'Selection or budget mismatch in {directory}')
    return run, summary


def pilot(root, split_dir, pool):
    pilot_dir = root / 'pilot'
    pilot_dir.mkdir(exist_ok=True)
    jobs = [pool.submit(train, pilot_dir, split_dir, rate, model, seed, PILOT_EPISODES,
                        f'{rate}-{model}-{seed}')
            for rate in PILOT_RATES for seed in PILOT_SEEDS for model in MODELS]
    for job in jobs:
        job.result()


def lock(root, split_dir):
    outcomes, mixed = [], {}
    for rate in PILOT_RATES:
        mixed[rate] = []
        for model in MODELS:
            for seed in PILOT_SEEDS:
                expected = {'model': model, 'seed': seed, 'episodes': PILOT_EPISODES,
                            'learning_rate': float(rate)}
                _, summary = check_run(root / 'pilot' / f'{rate}-{model}-{seed}', expected, split_dir)
                cost = summary['validation_cost']
                outcomes.append((rate, model, seed, summary['best_episode'], cost, summary['seconds']))
                if model == 'mixed':
                    mixed[rate].append(cost)
    selected = min(PILOT_RATES, key=lambda rate: statistics.mean(mixed[rate]))
    protocol = {
        'selection_rule': 'Mean of validation-best costs for Mixed across seeds 4 and 5; ties retain 0.00025.',
        'pilot_rate_candidates': PILOT_RATES,
        'mixed_validation_means': {rate: statistics.mean(costs) for rate, costs in mixed.items()},
        'selected_rate': selected, 'models': MODELS, 'seeds': LONG_SEEDS,
        'episode_budget': LONG_EPISODES, 'run_args': RUN_ARGS,
        'reference': 'Long Oracle omitted to prioritize five matched core-model seeds on CPU.',
        'split_manifest': json.loads((split_dir / 'manifest.json').read_text()),
        'checkpoint_selection': 'Minimum equal-weight combinations and validation demand cost, first on ties.',
    }
    lockfile = root / 'locked_protocol.json'
    if lockfile.exists():
        if json.loads(lockfile.read_text()) != json.loads(json.dumps(protocol)):
            raise ValueError('Protocol differs from the locked selection')
    else:
        with lockfile.open('x') as file:
            json.dump(protocol, file, indent=2)
            file.write('\n')
    write_rows(root / 'pilot_results.csv', ('lr', 'model', 'seed', 'best_episode', 'validation_cost',
                                           'seconds'), outcomes)
    print(f'Locked learning rate {selected} for the long study.', flush=True)
    return selected


def learning_curves(root, directories):
    fig, axes = plt.subplots(len(MODELS), 2, figsize=(12, 9), sharex=True, layout='constrained')
    rows, verification = [], []
    reconstruction = defaultdict(list)
    diagnostics, diagnostic_fields = [], ()
    diagnostic_metrics = ('mean_td_loss', 'mean_reconstruction_loss', 'epsilon', 'mean_learning_rate')
    diagnostic_fig, diagnostic_axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True,
                                                   layout='constrained')
    for directory in directories:
        run = json.loads((directory / 'config.json').read_text())['run']
        summary = json.loads((directory / 'summary.json').read_text())
        verification.append((run['model'], run['seed'], summary['best_episode'], summary['validation_cost'],
                             summary['interactions'], summary['updates'], summary['seconds']))
        index = MODELS.index(run['model'])
        with (directory / 'diagnostics.csv').open(newline='') as file:
            reader = csv.DictReader(file)
            diagnostic_fields = reader.fieldnames
            records = list(reader)
        diagnostics.extend((run['model'], run['seed'], *row.values()) for row in records)
        for metric, ax in zip(diagnostic_metrics, diagnostic_axes.flat, strict=True):
            series = [(int(row['episode']), float(row[metric])) for row in records if row[metric]]
            if series:
                episodes, values = zip(*series)
                ax.plot(episodes, values, color=f'C{index}', alpha=.5,
                        label=run['model'] if run['seed'] == LONG_SEEDS[0] else None)
        path = directory / 'validation_reconstruction.csv'
        if path.exists():
            with path.open(newline='') as file:
                for row in csv.DictReader(file):
                    key = (run['seed'], int(row['checkpoint_episode']), row['neighbor'])
                    reconstruction[key].append(row)
        costs = validation_costs(directory, run)
        best = float('inf')
        for episode, raw in costs.items():
            best = min(best, raw)
            rows.append((run['model'], run['seed'], episode, raw, best))
        axes[index, 0].plot(costs.keys(), costs.values(), label=run['seed'])
        axes[index, 1].plot(costs.keys(), [row[-1] for row in rows[-len(costs):]])
    for index, model in enumerate(MODELS):
        axes[index, 0].set_ylabel(f'{model}\nCost / period')
        axes[index, 0].legend(title='Seed', fontsize=8, ncol=5)
    axes[0, 0].set_title('Raw validation cost')
    axes[0, 1].set_title('Best validation cost so far')
    for ax in axes[-1]:
        ax.set_xlabel('Training episodes')
    fig.savefig(root / 'long_validation.png', dpi=160)
    plt.close(fig)
    write_rows(root / 'long_validation.csv', ('model', 'seed', 'episode', 'cost', 'best_so_far'), rows)
    write_rows(root / 'long_runs.csv', ('model', 'seed', 'best_episode', 'validation_cost',
                                      'interactions', 'updates', 'seconds'), verification)
    write_rows(root / 'long_diagnostics.csv', ('model', 'seed', *diagnostic_fields), diagnostics)
    for title, ax in zip(('TD loss', 'Reconstruction loss', 'Epsilon', 'Mean learning rate'),
                          diagnostic_axes.flat, strict=True):
        ax.set_title(title)
        ax.legend(fontsize=8)
    for ax in diagnostic_axes[-1]:
        ax.set_xlabel('Training episodes')
    diagnostic_fig.savefig(root / 'long_diagnostics.png', dpi=160)
    plt.close(diagnostic_fig)
    validation_prediction = []
    for key, entries in reconstruction.items():
        for target in ('il', 'oo', 'order'):
            mae = statistics.mean(float(row[f'mae_{target}']) for row in entries)
            rmse = math.sqrt(statistics.mean(float(row[f'mse_{target}']) for row in entries))
            validation_prediction.append((*key, target, mae, rmse))
    write_rows(root / 'long_validation_prediction.csv',
               ('seed', 'episode', 'neighbor', 'target', 'mae', 'rmse'), validation_prediction)


def long(root, split_dir, pool):
    rate = lock(root, split_dir)
    train_dir = root / 'long'
    train_dir.mkdir(exist_ok=True)
    names = [(model, seed, f'{model}-mixed-{seed}') for seed in LONG_SEEDS for model in MODELS]
    jobs = [pool.submit(train, train_dir, split_dir, rate, model, seed, LONG_EPISODES, name)
            for model, seed, name in names]
    for job in jobs:
        job.result()
    learning_curves(root, [train_dir / name for _, _, name in names])

    rollout_dir = root / 'final-rollouts'
    rollout_dir.mkdir(exist_ok=True)
    jobs = []
    for model, _, name in names:
        splits = ('final', 'prediction_train', 'validation') if model == 'am' else ('final',)
        for split in splits:
            output = rollout_dir / f'{name}-{split}.npz'
            if not output.exists():
                jobs.append(pool.submit(command, 'beer_game.evaluation.trajectory',
                                       (train_dir / name, split, output, '--split-dir', split_dir),
                                       rollout_dir / f'{name}-{split}.log'))
    for job in jobs:
        job.result()
    from beer_game.evaluation.analysis import analyze
    analyze(rollout_dir, root / 'final-analysis', 'final', LONG_SEEDS, MODELS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('phase', choices=('pilot', 'long', 'all'))
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    split_dir = args.root / 'splits'
    if not split_dir.exists():
        generate(Path('data'), split_dir, 100)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        if args.phase in ('pilot', 'all'):
            pilot(args.root, split_dir, pool)
        if args.phase in ('long', 'all'):
            long(args.root, split_dir, pool)
