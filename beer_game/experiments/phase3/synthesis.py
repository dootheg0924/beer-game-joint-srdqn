"""Join predictive, gradient and decision diagnostics at the run level."""
from argparse import ArgumentParser
from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from beer_game.experiments.partner_diagnostics.data import write_csv, write_json

from .frozen import read
from .report import curve_figure


PREDICTION_STEPS = {f's{i}' for i in range(1, 9)}
TARGETS = ('total', 'nearfar', 'step8')


def read_rows(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def optional_float(row, key):
    value = row.get(key)
    return float(value) if value not in (None, '') else None


def correlation(rows, left, right):
    valid = [(r[left], r[right]) for r in rows if r[left] is not None and r[right] is not None]
    if len(valid) < 3 or min(np.asarray(valid).std(axis=0)) == 0.:
        return {'n': len(valid), 'spearman': None}
    return {'n': len(valid), 'spearman': float(spearmanr(*np.asarray(valid).T).statistic)}


def performance_figure(folder, rows):
    select = [r for r in rows if r['seed'] == 4 and r['episodes'] == 5000 and r['target'] in TARGETS]
    fig, axes = plt.subplots(1, 3, figsize=(12.7, 4.3), layout='constrained')
    palette = {'total': '#7254AD', 'nearfar': '#1D7172', 'step8': '#BB5927'}
    for target in TARGETS:
        group = sorted((r for r in select if r['target'] == target), key=lambda r: r['latent'])
        if not group:
            continue
        x = [r['latent'] for r in group]
        axes[0].plot(x, [r['shared_step_nrmse'] for r in group], marker='o',
                     color=palette[target], label=target)
        axes[1].plot(x, [r['tail_iqr'] for r in group], marker='o', color=palette[target])
        axes[2].plot([r['inference_parameters'] / 1000 for r in group],
                     [r['policy_best'] for r in group], marker='o', color=palette[target])
    axes[0].set_ylabel('Shared step probe NRMSE')
    axes[1].set_ylabel('Last-five cost IQR')
    axes[2].set_ylabel('Validation-best physical cost')
    axes[2].set_xlabel('Inference parameters, thousands')
    for ax in axes[:2]:
        ax.set_xlabel('Latent dimension')
        ax.set_xticks([4, 8, 16, 32])
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.25, axis='y')
    handles, names = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, names, loc='outside upper center', ncol=3, frameon=False)
    fig.savefig(folder / 'capacity_diagnostics.png', dpi=155)
    plt.close(fig)


def synthesize(folder):
    probes = read_rows(folder / 'linear_probes.csv')
    gradient_file = folder / 'gradient_summary.csv'
    gradients = read_rows(gradient_file) if gradient_file.exists() else []
    utilization = read(folder / 'utilization.json')
    runs = [r for r in read_rows(folder / 'runs.csv') if r['case'] == 'basic']
    outcomes = []
    for original in runs:
        name, seed = original['model'], int(original['seed'])
        if int(original['latent']) == 0:
            continue
        key = name, seed
        data = {}
        for distribution in ('shared', 'on_policy'):
            steps = [float(r['nrmse']) for r in probes if (
                r['model'] == name and r['seed'] and int(r['seed']) == seed and r['distribution'] == distribution
                and r['target'] in PREDICTION_STEPS
            )]
            data[f'{distribution}_step_nrmse'] = float(np.mean(steps)) if steps else None
        dimensions = next((r for r in utilization if (r['model'], r['seed']) == key), {})
        grad = next((r for r in gradients if (r['model'], int(r['seed'])) == key and r['layer'] == 'encoder'), {})
        outcomes.append({
            'model': name, 'seed': seed, 'latent': int(original['latent']),
            'target': original['target'], 'episodes': int(original['episodes']),
            'policy_best': float(original['best']), 'curve_auc': float(original['curve_mean_auc']),
            'tail_iqr': float(original['tail_iqr']), 'inference_parameters': int(original['inference_parameters']),
            **data, 'effective_rank': dimensions.get('effective_rank'),
            'cosine': optional_float(grad, 'cosine'),
            'fraction_conflict': optional_float(grad, 'fraction_conflict'),
            'weighted_to_td': optional_float(grad, 'weighted_to_td'),
        })
    if not outcomes:
        raise ValueError('No latent-model probe records to combine with policy validation')
    write_csv(folder / 'representation_links.csv', outcomes)
    entire = [r for r in outcomes if r['episodes'] == 5000]
    comparisons = {
        f'{left}__{right}': correlation(entire, left, right) for left, right in (
            ('shared_step_nrmse', 'policy_best'), ('shared_step_nrmse', 'curve_auc'),
            ('on_policy_step_nrmse', 'policy_best'), ('effective_rank', 'policy_best'),
            ('fraction_conflict', 'tail_iqr'), ('weighted_to_td', 'tail_iqr'),
        )
    }
    write_json(folder / 'relationships.json', {
        'scope': 'Completed Basic runs, exploratory associations across model × seed; no causal interpretation',
        'correlations': comparisons,
    })
    performance_figure(folder, outcomes)
    normal = {}
    for point in read_rows(folder / 'learning_curves.csv'):
        if point['case'] == 'normal':
            name = ('normal', point['model'], int(point['seed']))
            normal.setdefault(name, []).append({
                'episode': int(point['episode']), 'physical_100': float(point['physical_100']),
            })
    if any(seed == 5 for _, _, seed in normal):
        ref = next(float(row['physical_100']) for row in read_rows(folder / 'policy_and_operations.csv')
                   if row['case'] == 'normal' and row['model'] == 'bs_focal' and row['partners'] == 'B/S average')
        curve_figure(folder, normal, {'normal': ref}, case='normal')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/phase3'))
    synthesize(parser.parse_args().output)
