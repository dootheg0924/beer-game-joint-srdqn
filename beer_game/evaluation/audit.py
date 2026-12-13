"""Audit the original RQ1 validation curves and fixed-policy simulator."""
import argparse
from copy import deepcopy
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from beer_game.simulator.game import clBeerGame
from beer_game.simulator.layout import STAGES

from .summarize import MODELS, validation_costs
from .tables import write_rows

STAGE_METRICS = ('cost', 'holding', 'backlog', 'order_mean', 'order_variance')


def fixed_policy_metrics(config, policies, paths, warehouse_target=None, sterman_mean=None, order_frequencies=None):
    config = deepcopy(config)
    config.agentTypes = list(policies)
    game = clBeerGame(config)
    if warehouse_target is not None:
        game.players[1].bsBaseStock = warehouse_target
    if sterman_mean is not None:
        for stage, player in enumerate(game.players):
            player.a_b = sterman_mean
            player.b_b = sterman_mean * (
                (config.leadRecItemLow[stage] + config.leadRecItemUp[stage]) / 2
                + (config.leadRecOrderLow[stage] + config.leadRecOrderUp[stage]) / 2
            )
    costs, inventories, orders = [], [], []
    for demand in paths:
        game.playGame(demand, 'test')
        costs.append(game.episode_cost / game.T)
        inventories.extend(zip(*(
            [row[1] for row in player.hist2[1:]] + [player.IL] for player in game.players
        )))
        orders.extend(zip(*([row[5] for row in player.hist2] for player in game.players)))
    inventory = np.asarray(inventories)
    order_array = np.asarray(orders)
    if order_frequencies is not None:
        for stage, quantities in zip(STAGES, order_array.T, strict=True):
            values, counts = np.unique(quantities, return_counts=True)
            order_frequencies.extend((stage, value, count, count / len(quantities))
                                     for value, count in zip(values, counts, strict=True))
    metrics = (np.mean(costs, axis=0), np.maximum(inventory, 0).mean(axis=0),
               np.maximum(-inventory, 0).mean(axis=0), order_array.mean(axis=0),
               order_array.var(axis=0))
    return {stage: dict(zip(STAGE_METRICS, values)) for stage, values in zip(STAGES, zip(*metrics))}


def audit(root, output):
    output.mkdir(parents=True, exist_ok=True)
    figure, (individual, average) = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    curve_rows, checkpoints = [], []
    settings = []
    for index, model in enumerate(MODELS):
        curves = []
        for directory in sorted(root.glob(f'{model}-mixed-*/')):
            saved = json.loads((directory / 'config.json').read_text())
            run = saved['run']
            settings.append(saved)
            costs = validation_costs(directory, run)
            summary = json.loads((directory / 'summary.json').read_text())
            best = summary['best_episode']
            logged_run = Path(summary.get('recovered_from', directory))
            console_log = logged_run.with_suffix('.log')
            logged_times = {}
            if console_log.is_file():
                logged_times = {int(episode): float(seconds) for episode, seconds in re.findall(
                    r'episode=(\d+) updates=\d+ val_cost=[\d.]+ seconds=([\d.]+)',
                    console_log.read_text(),
                )}
            checkpoints.append((model, run['seed'], best, costs[best], costs[max(costs)],
                                best * run['horizon'] - run['warmup'] + 1,
                                summary.get('seconds'), summary.get('reevaluation_seconds'),
                                logged_times.get(best), logged_times.get(max(costs))))
            curves.append(list(costs.values()))
            curve_rows.extend((model, run['seed'], episode, cost, logged_times.get(episode))
                              for episode, cost in costs.items())
            individual.plot(costs.keys(), costs.values(), color=f'C{index}',
                            linestyle=('-', '--', ':')[run['seed'] % 3],
                            label=f'{model} / {run["seed"]}')
        episodes = list(costs)
        means, stds = np.mean(curves, axis=0), np.std(curves, axis=0, ddof=1)
        average.plot(episodes, means, label=model)
        average.fill_between(episodes, means - stds, means + stds, alpha=.15)
    for axes, title in [(individual, 'Individual training seeds'), (average, 'Mean ± seed SD')]:
        axes.set(title=title, xlabel='Training episodes', ylabel='Validation cost per period')
        axes.legend(fontsize=7)
    figure.savefig(output / 'legacy_validation.png', dpi=160)
    plt.close(figure)
    write_rows(output / 'legacy_learning.csv', ('model', 'seed', 'episode', 'validation_cost', 'elapsed_seconds'), curve_rows)
    write_rows(output / 'legacy_checkpoints.csv', ('model', 'seed', 'best_episode', 'best_cost',
               'last_cost', 'updates_at_best', 'run_seconds', 'recovery_seconds',
               'validation_seconds_at_best', 'validation_seconds_at_last'), checkpoints)

    saved = settings[0]
    simulator = argparse.Namespace(**saved['simulator'])
    size = saved['run']['validation_paths']
    data = Path(saved['run']['data_dir'])
    validation = np.load(data / 'demandTr0-3.npy')[-size:]
    testing = np.load(data / 'demandTs0-3.npy')[:saved['run']['test_paths']]
    mixed_policies = ('Strm', 'bs', 'Strm', 'Strm')
    search = []
    for target in range(21):
        metrics = fixed_policy_metrics(simulator, mixed_policies, validation, target)
        search.append((sum(stage['cost'] for stage in metrics.values()), target))
    selected_cost, target = min(search)
    write_rows(output / 'sanity_bs_validation.csv', ('target', 'validation_cost'),
               [(level, cost) for cost, level in search])
    revised = deepcopy(simulator)
    revised.leadRecItemLow = revised.leadRecItemUp = [2] * 4
    revised.leadRecOrderLow = revised.leadRecOrderUp = [2] * 4
    cases = {}
    distributions = []
    for name, config, policies, level, mean in (
        ('all_bs', simulator, ('bs',) * 4, None, None),
        ('all_sterman', simulator, ('Strm',) * 4, None, None),
        ('all_sterman_mean_1_sensitivity', simulator, ('Strm',) * 4, None, 1),
        ('sterman_partners_warehouse_bs', simulator, mixed_policies, target, None),
        ('all_bs_manufacturer_lead_2_sensitivity', revised, ('bs',) * 4, None, None),
        ('all_sterman_manufacturer_lead_2_mean_1_sensitivity', revised, ('Strm',) * 4, None, 1),
    ):
        frequencies = []
        cases[name] = fixed_policy_metrics(config, policies, testing, level, mean, frequencies)
        distributions.extend((name, *row) for row in frequencies)
    write_rows(output / 'sanity_order_distribution.csv', ('case', 'stage', 'quantity', 'count', 'share'),
               distributions)
    output.joinpath('sanity.json').write_text(json.dumps({
        'warehouse_bs_target': target, 'warehouse_bs_validation_cost': selected_cost,
        'fixed_policies': cases,
    }, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('legacy', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    audit(args.legacy, args.output)
