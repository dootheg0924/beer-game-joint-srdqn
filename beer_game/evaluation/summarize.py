"""Summarize completed Warehouse runs on matched seeds and held-out demand paths."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from beer_game.simulator.layout import COMBINATIONS, STAGES

MODELS = ('mixed', 'matched', 'am', 'oracle')
SHARED_SETTINGS = (
    'episodes', 'horizon', 'warmup', 'batch_size', 'replay_size', 'target_interval',
    'validate_every', 'validation_paths', 'test_paths', 'data_dir',
)


def comparable_simulator_settings(saved):
    run = saved['run']
    simulator = saved['simulator'].copy()
    if simulator.pop('seed') != run['seed'] or simulator.pop('warehouse_model') != run['model']:
        raise ValueError('Run metadata disagrees with the simulator configuration')
    simulator.pop('model_dir')

    # The Oracle appends four privileged state channels to each observation.
    feature_count = simulator['stateDim']
    history_length = simulator['multPerdInpt']
    if simulator['nodes'][0] != feature_count * history_length:
        raise ValueError('Q-network input width disagrees with the observation history')
    local_features = feature_count - (4 if run['model'] == 'oracle' else 0)
    simulator['stateDim'] = local_features
    simulator['nodes'] = [local_features * history_length, *simulator['nodes'][1:]]
    return simulator


def load_run(directory):
    config = json.loads((directory / 'config.json').read_text())['run']
    with (directory / 'test.csv').open(newline='') as file:
        rows = list(csv.DictReader(file))
    test = {(row['partners'], int(row['path_id'])): row for row in rows}
    expected_partners = COMBINATIONS if config['partners'] == 'mixed' else (config['partners'],)
    expected_paths = {
        (partners, index)
        for partners in expected_partners
        for index in range(config['test_paths'])
    }
    if len(test) != len(rows) or test.keys() != expected_paths:
        raise ValueError(f'Incomplete or duplicate test paths in {directory}')
    summary = json.loads((directory / 'summary.json').read_text())
    if {int(row['checkpoint_episode']) for row in rows} != {summary['best_episode']}:
        raise ValueError(f'Test rows do not match the selected checkpoint in {directory}')
    expected_updates = config['episodes'] * config['horizon'] - config['warmup'] + 1
    if summary['updates'] != expected_updates:
        raise ValueError(f'Incorrect number of optimizer updates in {directory}')
    episode_costs = validation_costs(directory, config)
    selected = episode_costs[summary['best_episode']]
    if not math.isclose(selected, min(episode_costs.values())) or not math.isclose(
        selected, summary['validation_cost']
    ):
        raise ValueError(f'Checkpoint was not selected by validation cost in {directory}')
    return config, test


def validation_costs(directory, config):
    expected_partners = COMBINATIONS if config['partners'] == 'mixed' else (config['partners'],)
    with (directory / 'validation.csv').open(newline='') as file:
        by_episode = {}
        for row in csv.DictReader(file):
            episode = int(row['checkpoint_episode'])
            key = (row['partners'], int(row['path_id']))
            costs = by_episode.setdefault(episode, {})
            if key in costs:
                raise ValueError(f'Duplicate validation path in {directory}')
            costs[key] = float(row['cost'])
    expected_episodes = set(range(config['validate_every'], config['episodes'], config['validate_every']))
    expected_episodes.add(config['episodes'])
    expected_episodes = {episode for episode in expected_episodes if episode * config['horizon'] >= config['warmup']}
    first_cases = next(iter(by_episode.values()), {})
    if by_episode.keys() != expected_episodes or any(
        costs.keys() != first_cases.keys()
        or len(costs) != config['validation_paths'] * len(expected_partners)
        or len({path for _, path in costs}) != config['validation_paths']
        or {partners for partners, _ in costs} != set(expected_partners)
        for costs in by_episode.values()
    ):
        raise ValueError(f'Incomplete validation cases in {directory}')
    return {episode: statistics.mean(costs.values()) for episode, costs in by_episode.items()}


def mean_cost(rows, column='cost'):
    return statistics.mean(float(row[column]) for row in rows)


def summarize(root):
    entries = {}
    fixed = []
    settings = None
    simulator_settings = None
    for cfg_path in sorted(root.glob('*/config.json')):
        directory = cfg_path.parent
        config, test = load_run(directory)
        if config['neighbors'] != 'both':
            continue
        run_settings = {key: config[key] for key in SHARED_SETTINGS}
        if settings is not None and run_settings != settings:
            raise ValueError(f'Run settings differ in {directory}')
        settings = run_settings
        design = comparable_simulator_settings(json.loads(cfg_path.read_text()))
        if simulator_settings is not None and design != simulator_settings:
            differences = sorted(
                key for key in design.keys() | simulator_settings.keys()
                if design.get(key) != simulator_settings.get(key)
            )
            raise ValueError(f'Simulator settings differ in {directory}: {", ".join(differences)}')
        simulator_settings = design
        if config['partners'] != 'mixed':
            fixed.append((config['partners'], config['seed'], mean_cost(test.values())))
            continue
        key = config['model'], config['seed']
        if key in entries:
            raise ValueError(f'Duplicate model and seed in {directory}')
        entries[key] = (test, directory)

    seeds = sorted({seed for _, seed in entries})
    if len(seeds) < 2 or set(entries) != {(model, seed) for model in MODELS for seed in seeds}:
        raise ValueError('Expected all four models with at least two complete, paired training seeds')

    lines = [
        '# Warehouse partner-modeling experiment',
        '',
        'The table reports mean unscaled system cost per period across eight equally weighted '
        'partner combinations and common held-out demand paths. Lower values are better. '
        'Each run used its lowest-validation-cost checkpoint.',
        '',
        f'Each model and seed used {settings["episodes"]:,} training episodes of '
        f'{settings["horizon"]} periods, a {settings["warmup"]:,}-transition replay warmup, '
        f'{settings["validation_paths"]} validation paths and {settings["test_paths"]} test paths per combination.',
        '',
        '| Model | ' + ' | '.join(f'Seed {seed}' for seed in seeds) + ' | Mean | Seed SD |',
        '|---|' + '---:|' * (len(seeds) + 2),
    ]
    for model in MODELS:
        means = [mean_cost(entries[model, seed][0].values()) for seed in seeds]
        values = [*means, statistics.mean(means), statistics.stdev(means)]
        lines.append(f'| {model} | ' + ' | '.join(f'{value:.3f}' for value in values) + ' |')

    lines.extend([
        '', '### Paired cost differences', '',
        'Differences are the first model’s cost minus the second model’s cost. Paths and combinations are paired '
        'within each seed. The standard deviation is across independently trained seeds.',
        '',
        '| Comparison | ' + ' | '.join(f'Seed {seed}' for seed in seeds) + ' | Mean | Seed SD |',
        '|---|' + '---:|' * (len(seeds) + 2),
    ])
    for treatment, control_model in (('am', 'mixed'), ('am', 'matched'), ('oracle', 'mixed')):
        paired = []
        for seed in seeds:
            outcomes = entries[treatment, seed][0]
            control = entries[control_model, seed][0]
            paired.append(statistics.mean(
                float(outcomes[key]['cost']) - float(control[key]['cost']) for key in outcomes
            ))
        values = [*paired, statistics.mean(paired), statistics.stdev(paired)]
        lines.append(f'| {treatment} − {control_model} | ' + ' | '.join(f'{value:.3f}' for value in values) + ' |')

    lines.extend([
        '', '### Costs by combination and stage', '',
        '| Partners | ' + ' | '.join(MODELS) + ' | AM gain vs. mixed |',
        '|---|' + '---:|' * (len(MODELS) + 1),
    ])
    for combination in COMBINATIONS:
        costs = [mean_cost(
            row for seed in seeds for row in entries[model, seed][0].values()
            if row['partners'] == combination
        ) for model in MODELS]
        mixed, _, am, _ = costs
        gain = f'{(mixed - am) / mixed:.1%}' if mixed else 'n/a'
        lines.append(f'| {combination} | ' + ' | '.join(f'{cost:.3f}' for cost in costs) + f' | {gain} |')
    lines.extend([
        '',
        '| Stage | ' + ' | '.join(MODELS) + ' |',
        '|---|' + '---:|' * len(MODELS),
    ])
    for stage in STAGES:
        costs = [mean_cost(
            (row for seed in seeds for row in entries[model, seed][0].values()), stage
        ) for model in MODELS]
        lines.append(f'| {stage} | ' + ' | '.join(f'{cost:.3f}' for cost in costs) + ' |')

    backlog_by_model = []
    for model in MODELS:
        backlog = []
        for seed in seeds:
            test, directory = entries[model, seed]
            with (directory / 'backlog.csv').open(newline='') as file:
                rows = list(csv.DictReader(file))
            keys = {(row['partners'], int(row['path_id'])) for row in rows}
            if len(rows) != len(keys) or keys != test.keys():
                raise ValueError(f'Incomplete or duplicate backlog paths in {directory}')
            backlog.extend(rows)
        backlog_by_model.append(mean_cost(backlog, 'mean_warehouse_backlog'))
    lines.append('| Warehouse backlog (units per period) | '
                 + ' | '.join(f'{value:.3f}' for value in backlog_by_model) + ' |')

    lines.extend([
        '', '### Reconstruction on held-out paths', '',
        '| Partner | Quantity | MAE | RMSE |',
        '|---|---|---:|---:|',
    ])
    reconstruction = []
    for seed in seeds:
        test, directory = entries['am', seed]
        with (directory / 'reconstruction.csv').open(newline='') as file:
            rows = list(csv.DictReader(file))
        keys = {(row['partners'], int(row['path_id']), row['neighbor']) for row in rows}
        if len(rows) != len(keys) or keys != {
            (partners, path, neighbor)
            for partners, path in test for neighbor in ('retailer', 'distributor')
        }:
            raise ValueError(f'Incomplete or duplicate reconstructions in {directory}')
        reconstruction.extend(rows)
    for neighbor in ('retailer', 'distributor'):
        rows = [row for row in reconstruction if row['neighbor'] == neighbor]
        for quantity in ('il', 'oo', 'order'):
            mae = mean_cost(rows, f'mae_{quantity}')
            rmse = mean_cost(rows, f'mse_{quantity}') ** 0.5
            lines.append(f'| {neighbor} | {quantity} | {mae:.3f} | {rmse:.3f} |')

    if fixed:
        lines.extend([
            '', '### Fixed-partner checks', '',
            '| Partners | Seed | System cost |',
            '|---|---:|---:|',
        ])
        for combination, seed, cost in fixed:
            lines.append(f'| {combination} | {seed} | {cost:.3f} |')
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = summarize(args.runs)
    if args.output:
        args.output.write_text(report)
    else:
        print(report, end='')
